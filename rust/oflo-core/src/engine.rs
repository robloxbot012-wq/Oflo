use crate::config::{resolve_engine_target_mode, write_atomic, OfloConfigStore};
use crate::gguf;
use crate::lan_policy;
use crate::lan_server::is_process_alive;
use crate::models::{
    ActiveModelSelection, EngineTargetMode, GgufHeaderInfo, ModelCapabilityFlags, OfloConfig,
    OfloRole, RoutingMode, SlotAllocationMode, SlotConfig,
};
use crate::cluster::profiler;
use crate::ollama::OllamaCatalogService;
use crate::resilience;
use crate::strata;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::env;
use std::fs::{self, OpenOptions};
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const DEFAULT_ENGINE_HOST: &str = "127.0.0.1";
pub const DEFAULT_ENGINE_PORT: u16 = 11436;
pub const DEFAULT_ROUTER_HOST: &str = "0.0.0.0";
pub const DEFAULT_ROUTER_PORT: u16 = 11434;
/// Default preference for native Oflo v8 (`oflo-engine[.exe]`) when staged.
pub const DEFAULT_PREFER_V8_ENGINE: bool = true;

/// Optional overrides for `build_engine_plan_with_options` (dry-run, custom directories, VRAM override).
#[derive(Debug, Clone, Default)]
pub struct EnginePlanOptions {
    pub engine_dir_override: Option<PathBuf>,
    pub models_dir_override: Option<PathBuf>,
    pub repo_root_override: Option<PathBuf>,
    pub vram_mb_override: Option<i64>,
    pub kv_cache_type_override: Option<String>,
    pub context_mode_override: Option<crate::models::ContextWindowMode>,
    pub manual_context_tokens_override: Option<i32>,
    pub slot_mode_override: Option<SlotAllocationMode>,
    pub strata_mode_override: Option<crate::strata::StrataMode>,
    /// Override for native v8 `oflo-engine` preference (`None` defaults to `DEFAULT_PREFER_V8_ENGINE = true`).
    pub prefer_v8: Option<bool>,
    pub dry_run: bool,
}

/// Pure-Rust runtime plan replacing `local-aide/engine/switch-engine.mjs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineRuntimePlan {
    pub model_tag: String,
    pub digest: String,
    pub family: String,
    pub param_size: String,
    pub quant: String,
    pub size_bytes: i64,
    pub native_context_length: i32,
    pub gguf_paths: Vec<String>,
    pub primary_model_path: String,
    pub gguf_header: Option<GgufHeaderInfo>,
    pub capabilities: ModelCapabilityFlags,
    pub slot_plan: SlotConfig,
    pub engine_mode: String,
    pub engine_host: String,
    pub engine_port: u16,
    pub router_host: String,
    pub router_port: u16,
    pub engine_dir: PathBuf,
    pub engine_config_path: PathBuf,
    pub engine_config_backup_path: PathBuf,
    pub engine_exe: PathBuf,
    pub router_exe: Option<PathBuf>,
    pub llama_server_args: Vec<String>,
    pub engine_config: Value,
    pub wrote_config: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strata_plan: Option<crate::strata::StrataTopologyPlan>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStackStartResult {
    pub ok: bool,
    pub engine_pid: u32,
    pub router_pid: Option<u32>,
    pub engine_port: u16,
    pub router_port: u16,
    pub staged_model_path: String,
    pub engine_healthy: bool,
    pub router_healthy: bool,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineStopResult {
    pub ok: bool,
    pub stopped_images: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SwitchEngineOutcome {
    pub ok: bool,
    pub rolled_back: bool,
    pub message: String,
    pub plan: EngineRuntimePlan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack: Option<EngineStackStartResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_detail: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DoctorStatus {
    Ok,
    Warn,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DoctorCheck {
    pub id: String,
    pub label: String,
    pub status: DoctorStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DoctorReport {
    pub ok: bool,
    pub summary: String,
    pub role: OfloRole,
    pub routing_mode: RoutingMode,
    pub checked_utc: DateTime<Utc>,
    pub checks: Vec<DoctorCheck>,
}

// ============================================================================
// Engine Plan Builder & Atomic engine-config.json Backup / Restore
// ============================================================================

/// Resolves the Ollama GGUF blob (or direct `.gguf` path), parses its GGUF header,
/// calculates optimal slots/ctx via `slots::calculate_slots`, builds `EngineRuntimePlan`,
/// and writes `engine-config.json` with an atomic `.bak` backup.
pub fn build_engine_plan(
    config: &OfloConfig,
    model_tag: &str,
    slots_override: Option<i32>,
    catalog: &OllamaCatalogService,
) -> Result<EngineRuntimePlan, String> {
    build_engine_plan_with_options(
        config,
        model_tag,
        slots_override,
        catalog,
        &EnginePlanOptions::default(),
    )
}

/// Configurable version of `build_engine_plan` supporting `dry_run`, custom directories, and
/// deterministic VRAM overrides for testing & CLI dry-runs.
pub fn build_engine_plan_with_options(
    config: &OfloConfig,
    model_tag: &str,
    slots_override: Option<i32>,
    catalog: &OllamaCatalogService,
    opts: &EnginePlanOptions,
) -> Result<EngineRuntimePlan, String> {
    let needle = model_tag.trim();
    if needle.is_empty() {
        return Err("Model tag or GGUF path must not be empty.".to_string());
    }

    let gpu_vram_mb = opts
        .vram_mb_override
        .unwrap_or_else(profiler::probe_local_gpu_total_vram_mb);
    let free_ram_mb = profiler::probe_free_system_ram_mb();
    let engine_dir = opts
        .engine_dir_override
        .clone()
        .unwrap_or_else(|| resolve_default_engine_dir(opts.repo_root_override.as_deref()));
    let models_dir = opts
        .models_dir_override
        .clone()
        .unwrap_or_else(|| resolve_models_dir_from_config(config));
    let engine_config_path = engine_dir.join("engine-config.json");
    let engine_config_backup_path = backup_path_for(&engine_config_path);

    let (
        resolved_tag,
        digest,
        family,
        param_size,
        quant,
        size_bytes,
        gguf_paths,
        gguf_header,
        capabilities,
    ) = if let Some(desc) = catalog.find_by_tag(needle, gpu_vram_mb, Some(&models_dir)) {
        let first_shard = desc.shard_paths.first().map(Path::new);
        let parsed_gguf = first_shard
            .and_then(gguf::read_gguf_header_from_path)
            .or(desc.gguf);
        let all_present = !desc.shard_paths.is_empty()
            && desc.shard_paths.iter().all(|p| Path::new(p).is_file());
        let caps = gguf::classify_model(&desc.tag, parsed_gguf.as_ref(), all_present);
        (
            desc.tag,
            desc.digest,
            desc.family,
            desc.param_size,
            desc.quant,
            desc.size_bytes,
            desc.shard_paths,
            parsed_gguf,
            caps,
        )
    } else if Path::new(needle).is_file() {
        let p = Path::new(needle);
        // Discover all sibling shards for direct multi-shard GGUFs (e.g. *-00001-of-00005.gguf)
        // so total model sizing reflects the full model instead of only shard 1!
        let mut shard_paths_pb: Vec<PathBuf> = vec![p.to_path_buf()];
        if let (Some(parent), Some(fname)) = (p.parent(), p.file_name().and_then(|s| s.to_str())) {
            let lower = fname.to_ascii_lowercase();
            if let Some(of_pos) = lower.rfind("-of-") {
                if of_pos >= 6 && lower.ends_with(".gguf") {
                    let prefix_end = of_pos - 5;
                    if lower.as_bytes().get(prefix_end.saturating_sub(1)) == Some(&b'-') {
                        let base_prefix = &lower[..prefix_end];
                        let suffix = &lower[of_pos..];
                        if let Ok(entries) = fs::read_dir(parent) {
                            let mut siblings: Vec<PathBuf> = entries
                                .flatten()
                                .map(|e| e.path())
                                .filter(|cand| {
                                    cand.is_file()
                                        && cand
                                            .file_name()
                                            .and_then(|n| n.to_str())
                                            .map(|n| {
                                                let nl = n.to_ascii_lowercase();
                                                nl.starts_with(base_prefix) && nl.ends_with(suffix)
                                            })
                                            .unwrap_or(false)
                                })
                                .collect();
                            siblings.sort();
                            if siblings.len() > 1 {
                                shard_paths_pb = siblings;
                            }
                        }
                    }
                }
            }
        }
        let sz: i64 = shard_paths_pb
            .iter()
            .map(|sp| fs::metadata(sp).map(|m| m.len() as i64).unwrap_or(0))
            .sum();
        let first_shard = shard_paths_pb.first().map(PathBuf::as_path).unwrap_or(p);
        let parsed_gguf = gguf::read_gguf_header_from_path(first_shard);
        let tag_name = first_shard
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-gguf")
            .to_string();
        let caps = gguf::classify_model(&tag_name, parsed_gguf.as_ref(), true);
        let fam = parsed_gguf
            .as_ref()
            .map(|g| g.architecture.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "gguf".to_string());
        let q = parsed_gguf
            .as_ref()
            .map(|g| g.quantization.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "GGUF".to_string());
        let pb = gguf::parse_param_billions_from_tag(&tag_name, sz, &q);
        let psize = if pb > 0.0 {
            format!("{pb:.1}B").replace(".0B", "B")
        } else {
            "unknown".to_string()
        };
        (
            tag_name,
            String::new(),
            fam,
            psize,
            q,
            sz,
            shard_paths_pb
                .into_iter()
                .map(|sp| sp.to_string_lossy().into_owned())
                .collect(),
            parsed_gguf,
            caps,
        )
    } else {
        return Err(format!(
            "Model '{needle}' not found in Ollama store ({}) and is not an existing GGUF file.",
            models_dir.display()
        ));
    };

    if gguf_paths.is_empty() {
        return Err(format!(
            "No GGUF shard blobs located for model '{resolved_tag}'."
        ));
    }

    let (slot_mode, manual_count) = match (opts.slot_mode_override, slots_override) {
        (Some(SlotAllocationMode::Auto), _) => (
            SlotAllocationMode::Auto,
            config.slots.manual_count.clamp(1, 8),
        ),
        (_, Some(n)) => (SlotAllocationMode::Manual, n.clamp(1, 8)),
        (Some(mode), None) => (mode, config.slots.manual_count.clamp(1, 8)),
        (None, None) => (config.slots.mode, config.slots.manual_count.clamp(1, 8)),
    };
    let kv_type = opts
        .kv_cache_type_override
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            let c = config.slots.kv_cache_type.trim();
            (!c.is_empty()).then_some(c)
        })
        .unwrap_or("auto");

    let context_mode = opts
        .context_mode_override
        .unwrap_or(config.slots.context_mode);
    let manual_context_tokens = if context_mode == crate::models::ContextWindowMode::Manual {
        opts.manual_context_tokens_override
            .or(config.slots.manual_context_tokens)
            .or(Some(config.slots.kv_per_slot_tokens))
    } else {
        None
    };

    let strata_mode = opts.strata_mode_override.unwrap_or(config.strata_mode);
    let legacy_slot_plan = strata::calculate_slots_with_context(
        size_bytes,
        gguf_header.as_ref(),
        gpu_vram_mb,
        0,
        free_ram_mb,
        slot_mode,
        manual_count,
        kv_type,
        context_mode,
        manual_context_tokens,
    );
    let native_context_length = gguf_header
        .as_ref()
        .map(|g| g.context_length)
        .unwrap_or(32768);

    // Preserve any existing machine-tuned fields in engine-config.json
    let mut eng_obj: Map<String, Value> = fs::read_to_string(&engine_config_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(s.trim_start_matches('\u{feff}')).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    let serve_lan_peers = matches!(config.role, OfloRole::Host)
        || config.cluster.enabled
        || crate::config::is_cluster_server(config);
    let engine_port = eng_obj
        .get("enginePort")
        .and_then(Value::as_u64)
        .filter(|&p| p > 0 && p <= u16::MAX as u64)
        .unwrap_or(DEFAULT_ENGINE_PORT as u64) as u16;
    let raw_engine_host = eng_obj
        .get("engineHost")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_ENGINE_HOST);
    // Never bind :11434 to 127.0.0.1-only when serving LAN peers in Host/Cluster Server modes.
    let engine_host = if serve_lan_peers
        && engine_port == DEFAULT_ROUTER_PORT
        && matches!(raw_engine_host, "127.0.0.1" | "localhost" | "::1")
    {
        DEFAULT_ROUTER_HOST.to_string()
    } else {
        raw_engine_host.to_string()
    };
    let router_host = effective_router_bind_host(
        config,
        eng_obj.get("routerHost").and_then(Value::as_str),
    );
    let router_port = eng_obj
        .get("routerPort")
        .and_then(Value::as_u64)
        .filter(|&p| p > 0 && p <= u16::MAX as u64)
        .unwrap_or(DEFAULT_ROUTER_PORT as u64) as u16;

    // Default to native Oflo v8 (`oflo-engine[.exe]`) when staged (`prefer_v8` defaults to `true`),
    // falling back cleanly to `<engine_dir>/strata/llama-server.exe` or stock `llama-server.exe`.
    let prefer_v8 = opts.prefer_v8.unwrap_or(DEFAULT_PREFER_V8_ENGINE);
    let (engine_exe, using_v8_engine) = if prefer_v8 {
        if let Some(v8_exe) = resolve_oflo_engine_exe(&engine_dir) {
            (v8_exe, true)
        } else {
            let resolved_strata_or_stock = crate::strata::resolve_strata_or_standard_exe(&engine_dir);
            let fallback = if resolved_strata_or_stock.is_file() {
                resolved_strata_or_stock
            } else {
                eng_obj
                    .get("engineExe")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .filter(|p| p.is_file())
                    .unwrap_or_else(|| resolve_llama_server_exe(&engine_dir))
            };
            (fallback, false)
        }
    } else {
        let resolved_strata_or_stock = crate::strata::resolve_strata_or_standard_exe(&engine_dir);
        let fallback = if resolved_strata_or_stock.is_file() {
            resolved_strata_or_stock
        } else {
            eng_obj
                .get("engineExe")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from)
                .filter(|p| p.is_file())
                .unwrap_or_else(|| resolve_llama_server_exe(&engine_dir))
        };
        (fallback, false)
    };
    let state_dir_guess = engine_dir
        .parent()
        .map(|p| p.join("state"))
        .unwrap_or_else(OfloConfigStore::default_state_dir);
    let router_exe = resolve_binary(
        "jstack-router",
        &state_dir_guess,
        &engine_dir,
        opts.repo_root_override.as_deref(),
    );

    let engine_mode = if !capabilities.can_stage_for_llama_server {
        "ollama".to_string()
    } else if using_v8_engine {
        ENGINE_MODE_OFLO_ENGINE.to_string()
    } else {
        "llama-server".to_string()
    };

    // Solve native generalized Strata 3-tier MoE / dense-FFN plan for any GGUF.
    let strata_plan = if gpu_vram_mb > 0 && size_bytes > 0 {
        let geom = crate::strata::from_gguf_paths(&resolved_tag, &digest, &gguf_paths)
            .or_else(|| {
                gguf_header.as_ref().map(|h| {
                    crate::strata::from_gguf_header_and_bytes(
                        &resolved_tag,
                        &digest,
                        h,
                        Some(size_bytes.max(0) as u64),
                    )
                })
            })
            .unwrap_or_else(|| {
                let mut g = crate::strata::StrataModelGeometry::default();
                g.model_id = resolved_tag.clone();
                g.model_digest = digest.clone();
                g.total_layers = 32;
                g.kv_layer_count = 32;
                g.native_context_length = native_context_length.max(4096) as u32;
                g.total_model_bytes = size_bytes.max(0) as u64;
                g.dense_ffn_bytes = ((size_bytes.max(0) as f64) * 0.66).round() as u64;
                g.dense_attn_shared_bytes = g.total_model_bytes.saturating_sub(g.dense_ffn_bytes);
                g
            });
        let logical_cores = std::thread::available_parallelism()
            .map(|p| p.get() as u32)
            .unwrap_or(8);
        let (ram_total_mb, ram_free_cur) = profiler::probe_total_and_free_ram_mb();
        let ram_total = ram_total_mb.max(free_ram_mb.max(0) as u64).max(16_384);
        let ram_free = if ram_free_cur > 0 {
            ram_free_cur
        } else {
            free_ram_mb.max(0) as u64
        };
        let is_headless_server = config.role == OfloRole::Host
            || config.cluster.is_coordinator
            || config.cluster.node_mode.is_server();
        let local_node = crate::strata::TopologyNode {
            node_id: "local".to_string(),
            host_name: config.machine_name.clone(),
            lan_ip: "127.0.0.1".to_string(),
            role: if is_headless_server {
                crate::cluster::models::ClusterMachineRole::Server
            } else {
                crate::cluster::models::ClusterMachineRole::Host
            },
            is_local: true,
            is_online: true,
            is_headless_server,
            contribute_hardware: true,
            gpus: vec![crate::cluster::models::GpuDeviceSpec {
                index: 0,
                name: "Local GPU".to_string(),
                vram_total_mb: gpu_vram_mb as u64,
                vram_free_mb: gpu_vram_mb as u64,
                mem_bw_gbps: 768.0,
                ..Default::default()
            }],
            total_ram_mb: ram_total,
            free_ram_mb: ram_free,
            ram_peak_gbps: 76.0,
            ram_gemv_gbps: 50.0,
            pcie_eff_gbps: 46.0,
            physical_cores: (logical_cores / 2).max(4),
            logical_cores,
            drives: profiler::probe_fixed_storage_drives(true),
            ..Default::default()
        };
        let topology = crate::strata::ClusterTopology::solo(local_node);
        let policy = crate::strata::StrataSolvePolicy {
            strata_mode,
            slot_mode,
            manual_slots: manual_count,
            kv_cache_type: kv_type.to_string(),
            context_mode,
            manual_context_tokens,
            allow_wifi_backbone_override: config.cluster.allow_wifi_backbone_override,
            os_is_windows: cfg!(windows),
        };
        let caps = crate::strata::probe_binary_caps(&engine_exe);
        let cal_store = crate::strata::StrataCalibrationStore::load(&state_dir_guess);
        let model_hash = crate::strata::calibration::fnv1a_hash_str(if !digest.is_empty() {
            &digest
        } else {
            &resolved_tag
        });
        let model_prefix = format!("{model_hash:016x}:");
        let cal_entry = eng_obj
            .get("topologyFingerprint")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .and_then(|fp| {
                cal_store.get(model_hash, crate::strata::calibration::fnv1a_hash_str(fp))
            })
            .or_else(|| {
                cal_store
                    .entries
                    .values()
                    .filter(|e| e.key.starts_with(&model_prefix))
                    .max_by_key(|e| (e.oom_backoff_step > 0, e.last_updated_unix_sec, e.sample_count))
            });
        Some(crate::strata::solve_topology_plan(
            &geom,
            &topology,
            &policy,
            &caps,
            cal_entry,
        ))
    } else {
        None
    };

    let slot_plan = if let Some(ref sp) = strata_plan {
        if strata_mode == crate::strata::StrataMode::Auto
            && sp.fit_tier != crate::strata::StrataFitTier::VramOnly
        {
            sp.slot_plan.clone()
        } else {
            let mut merged = legacy_slot_plan;
            merged.strata_summary = Some(sp.summary());
            merged
        }
    } else {
        legacy_slot_plan
    };

    let prior_tag = eng_obj
        .get("modelTag")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("");
    if !prior_tag.is_empty() && !prior_tag.eq_ignore_ascii_case(&resolved_tag) {
        eng_obj.remove("loraPath");
        eng_obj.remove("loraScale");
        eng_obj.remove("modelDraft");
        eng_obj.remove("tensorOverrides");
        eng_obj.remove("allCpuMoe");
        eng_obj.remove("nCpuMoe");
        eng_obj.remove("nCpuFfn");
        eng_obj.remove("moeCacheMiB");
        eng_obj.remove("perDeviceMoeCacheMiB");
        eng_obj.remove("moeCacheCpuShare");
        eng_obj.remove("useCudaMailbox");
        eng_obj.remove("lazyMode");
        eng_obj.remove("loadMode");
        eng_obj.remove("fitEnabled");
        eng_obj.remove("resolvedLlamaServerArgs");
        eng_obj.remove("threads");
        eng_obj.remove("threadsBatch");
        eng_obj.remove("batchSize");
        eng_obj.remove("ubatchSize");
    }

    eng_obj.insert("mode".into(), json!(engine_mode));
    eng_obj.insert("routerImpl".into(), json!("rust"));
    eng_obj.insert("modelTag".into(), json!(resolved_tag));
    eng_obj.insert("modelFamily".into(), json!(family));
    eng_obj.insert("modelParamSize".into(), json!(param_size));
    eng_obj.insert("modelQuant".into(), json!(quant));
    eng_obj.insert(
        "modelDigest".into(),
        json!(digest.trim_start_matches("sha256:")),
    );
    eng_obj.insert("modelShardPaths".into(), json!(gguf_paths));
    eng_obj.insert("engineHost".into(), json!(engine_host));
    eng_obj.insert("enginePort".into(), json!(engine_port));
    eng_obj.insert("routerHost".into(), json!(router_host));
    eng_obj.insert("routerPort".into(), json!(router_port));
    eng_obj.insert("engineExe".into(), json!(engine_exe.to_string_lossy()));
    eng_obj.insert("nParallel".into(), json!(slot_plan.resolved_count));
    eng_obj.insert("ctxTotal".into(), json!(slot_plan.ctx_total_tokens));
    eng_obj.insert("kvUnified".into(), json!(capabilities.supports_unified_kv));
    eng_obj.insert(
        "kvUnifiedPerSlot".into(),
        json!(slot_plan.kv_per_slot_tokens),
    );
    eng_obj.insert("kvType".into(), json!(slot_plan.effective_kv_cache_type()));
    eng_obj.insert(
        "flashAttn".into(),
        json!(capabilities.supports_flash_attn),
    );
    eng_obj.insert(
        "specType".into(),
        json!(crate::gguf::resolve_optimal_spec_type(
            capabilities.supports_draft_mtp
        )),
    );
    if capabilities.supports_draft_mtp && !eng_obj.contains_key("specDraftNMax") {
        eng_obj.insert(
            "specDraftNMax".into(),
            json!(crate::gguf::DEFAULT_MTP_DRAFT_N_MAX),
        );
    }
    eng_obj.insert(
        "ollamaModelsDir".into(),
        json!(models_dir.to_string_lossy()),
    );
    eng_obj.insert(
        "ollamaBlobsDir".into(),
        json!(models_dir.join("blobs").to_string_lossy()),
    );

    let mut engine_config = Value::Object(eng_obj);
    let primary_model_path = if gguf_paths.len() == 1 {
        gguf_paths[0].clone()
    } else {
        engine_dir
            .join("active-shards")
            .join(format!("model-00001-of-{:05}.gguf", gguf_paths.len()))
            .to_string_lossy()
            .into_owned()
    };
    if let Some(ref sp) = strata_plan {
        if strata_mode == crate::strata::StrataMode::Auto {
            crate::strata::apply_plan_to_engine_config(sp, &primary_model_path, &mut engine_config);
        } else if let Some(obj) = engine_config.as_object_mut() {
            obj.insert("strataSummary".into(), json!(sp.summary()));
        }
    }
    let llama_server_args =
        build_llama_server_args(&engine_config, &engine_host, engine_port, &primary_model_path);

    let mut wrote_config = false;
    if !opts.dry_run {
        write_engine_config_with_backup(&engine_config_path, &engine_config)
            .map_err(|e| format!("Failed writing {}: {e}", engine_config_path.display()))?;
        wrote_config = true;
    }

    Ok(EngineRuntimePlan {
        model_tag: resolved_tag,
        digest,
        family,
        param_size,
        quant,
        size_bytes,
        native_context_length,
        gguf_paths,
        primary_model_path,
        gguf_header,
        capabilities,
        slot_plan,
        engine_mode,
        engine_host,
        engine_port,
        router_host,
        router_port,
        engine_dir,
        engine_config_path,
        engine_config_backup_path,
        engine_exe,
        router_exe,
        llama_server_args,
        engine_config,
        wrote_config,
        strata_plan,
    })
}

/// Computes the `.bak` path adjacent to `engine-config.json` (`engine-config.json.bak`).
pub fn backup_path_for(config_path: &Path) -> PathBuf {
    resilience::backup_path_for(config_path)
}

/// Atomically backs up an existing valid `engine-config.json` to `engine-config.json.bak` and writes
/// the new JSON atomically. Returns `Ok(Some(backup_path))` when a backup was created.
pub fn write_engine_config_with_backup(
    config_path: &Path,
    engine_config: &Value,
) -> io::Result<Option<PathBuf>> {
    resilience::write_json_atomic_with_backup(config_path, engine_config)
}

/// Restores `engine-config.json` atomically from `engine-config.json.bak` if present and valid JSON.
pub fn restore_engine_config_backup(config_path: &Path) -> io::Result<bool> {
    resilience::restore_backup_if_valid(config_path, resilience::is_valid_json_bytes)
}

/// Builds `llama-server.exe` CLI arguments matching `engine-config.json`.
pub fn build_llama_server_args(
    cfg: &Value,
    host: &str,
    port: u16,
    model_path: &str,
) -> Vec<String> {
    let log_verbosity = cfg.get("logVerbosity").and_then(Value::as_i64).unwrap_or(1);
    let load_mode = cfg.get("loadMode").and_then(Value::as_str).unwrap_or("mmap");
    let n_parallel = cfg.get("nParallel").and_then(Value::as_i64).unwrap_or(4);
    let ctx_total = cfg
        .get("ctxTotal")
        .and_then(Value::as_i64)
        .unwrap_or(131072);
    let batch_size = cfg.get("batchSize").and_then(Value::as_i64).unwrap_or(2048);
    let ubatch_size = cfg.get("ubatchSize").and_then(Value::as_i64).unwrap_or(1024);
    let flash_attn = cfg
        .get("flashAttn")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let raw_kv_type = cfg.get("kvType").and_then(Value::as_str).unwrap_or("q8_0");
    let kv_type = strata::resolve_concrete_kv_fallback(Some(raw_kv_type), None);
    let slot_sim = cfg
        .get("slotPromptSimilarity")
        .and_then(Value::as_f64)
        .unwrap_or(0.10);
    let keep_tokens = cfg
        .get("keepTokens")
        .and_then(Value::as_i64)
        .unwrap_or(512);

    let n_gpu_layers = cfg
        .get("nGpuLayers")
        .or_else(|| cfg.get("gpuLayers"))
        .and_then(Value::as_i64)
        .unwrap_or(999);
    let mut a = vec![
        "--host".into(),
        host.to_string(),
        "--port".into(),
        port.to_string(),
        "--model".into(),
        model_path.to_string(),
        "--no-webui".into(),
        "--offline".into(),
        "--load-mode".into(),
        load_mode.to_string(),
        "--log-verbosity".into(),
        log_verbosity.to_string(),
        "-ngl".into(),
        n_gpu_layers.to_string(),
        "-np".into(),
        n_parallel.to_string(),
        "-c".into(),
        ctx_total.to_string(),
        "-b".into(),
        batch_size.to_string(),
        "-ub".into(),
        ubatch_size.to_string(),
        "--flash-attn".into(),
        if flash_attn { "on".into() } else { "off".into() },
        "--cache-type-k".into(),
        kv_type.to_string(),
        "--cache-type-v".into(),
        if flash_attn { kv_type.to_string() } else { "f16".into() },
        "--context-shift".into(),
        "--keep".into(),
        keep_tokens.to_string(),
        "--slot-prompt-similarity".into(),
        slot_sim.to_string(),
        "--slots".into(),
        "--metrics".into(),
    ];

    if cfg
        .get("contBatching")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        a.push("-cb".into());
    }
    if cfg
        .get("kvUnified")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        a.push("-kvu".into());
        let per_slot = cfg
            .get("kvUnifiedPerSlot")
            .and_then(Value::as_i64)
            .unwrap_or(32768);
        if per_slot > 0 {
            a.push("--kv-unified-per-slot".into());
            a.push(per_slot.to_string());
        }
    }
    if let Some(t) = cfg.get("threads").and_then(Value::as_i64).filter(|&n| n > 0) {
        a.push("-t".into());
        a.push(t.to_string());
    }
    if let Some(tb) = cfg
        .get("threadsBatch")
        .and_then(Value::as_i64)
        .filter(|&n| n > 0)
    {
        a.push("-tb".into());
        a.push(tb.to_string());
    }
    let has_cpu_offload = cfg.get("allCpuMoe").and_then(Value::as_bool).unwrap_or(false)
        || cfg.get("nCpuMoe").and_then(Value::as_u64).unwrap_or(0) > 0
        || cfg.get("nCpuFfn").and_then(Value::as_u64).unwrap_or(0) > 0;
    let default_prio = if has_cpu_offload { 1 } else { 0 };
    let prio = cfg.get("prio").and_then(Value::as_i64).unwrap_or(default_prio);
    a.push("--prio".into());
    a.push(prio.to_string());
    let prio_batch = cfg.get("prioBatch").and_then(Value::as_i64).unwrap_or(0);
    a.push("--prio-batch".into());
    a.push(prio_batch.to_string());
    let default_poll = if has_cpu_offload { 50 } else { 0 };
    let poll = cfg.get("poll").and_then(Value::as_i64).unwrap_or(default_poll);
    if poll >= 0 {
        a.push("--poll".into());
        a.push(poll.to_string());
    }
    a.push("--poll-batch".into());
    a.push("0".into());
    let cache_reuse = cfg
        .get("cacheReuse")
        .and_then(Value::as_i64)
        .unwrap_or(256);
    if cache_reuse > 0 {
        a.push("--cache-reuse".into());
        a.push(cache_reuse.to_string());
    }
    if let Some(spec) = cfg.get("specType").and_then(Value::as_str) {
        if !spec.is_empty() && spec != "none" {
            a.push("--spec-type".into());
            a.push(spec.to_string());
            let dmax = cfg
                .get("specDraftNMax")
                .or_else(|| cfg.get("specDraftMax"))
                .and_then(Value::as_i64)
                .filter(|&n| n > 0)
                .or_else(|| {
                    if spec.contains("draft-mtp") {
                        Some(crate::gguf::DEFAULT_MTP_DRAFT_N_MAX as i64)
                    } else {
                        None
                    }
                });
            if let Some(n) = dmax {
                a.push("--spec-draft-n-max".into());
                a.push(n.to_string());
            }
        }
    }
    let cache_ram = cfg
        .get("cacheRamMiB")
        .and_then(Value::as_i64)
        .unwrap_or(0)
        .max(0);
    a.push("-cram".into());
    a.push(cache_ram.to_string());
    let cache_idle = cfg
        .get("cacheIdleSlots")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !(cache_idle && cache_ram > 0) {
        a.push("--no-cache-idle-slots".into());
    }
    if let Some(lora) = cfg
        .get("loraPath")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty() && Path::new(s).is_file())
    {
        let scale = cfg.get("loraScale").and_then(Value::as_f64).unwrap_or(1.0);
        if (scale - 1.0).abs() < 1e-6 {
            a.push("--lora".into());
            a.push(lora.to_string());
        } else {
            a.push("--lora-scaled".into());
            a.push(format!("{lora}:{scale}"));
        }
    }

    // LAN Cluster pooling & speculative draft extensions (--rpc MUST precede --device so
    // llama.cpp registers RPC0..RPCn backends before validating --device names!)
    let mut active_rpc_endpoints: Vec<String> = Vec::new();
    if let Some(rpc_val) = cfg.get("rpcEndpoints") {
        active_rpc_endpoints = match rpc_val {
            Value::String(s) => s
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
            _ => Vec::new(),
        };
        if !active_rpc_endpoints.is_empty() {
            a.push("--rpc".into());
            a.push(active_rpc_endpoints.join(","));
            // Disable llama.cpp's multi-pass --fit dry-run loop when Oflo supplies an explicit
            // physics-calculated --device / --tensor-split topology (avoids 160s repeated RPC retries).
            a.push("--fit".into());
            a.push("off".into());
        }
    }
    if let Some(dev_val) = cfg.get("deviceOrder") {
        let joined = match dev_val {
            Value::String(s) => s.trim().to_string(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(","),
            _ => String::new(),
        };
        if !joined.is_empty() {
            a.push("--device".into());
            a.push(joined);
        }
    }
    if let Some(split_mode) = cfg
        .get("splitMode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        a.push("--split-mode".into());
        a.push(split_mode.to_string());
    }
    if let Some(ts_val) = cfg.get("tensorSplit") {
        let joined = match ts_val {
            Value::String(s) => s.trim().to_string(),
            Value::Array(arr) => arr
                .iter()
                .filter_map(|v| {
                    v.as_f64()
                        .map(|f| {
                            let mut s = format!("{f:.4}");
                            while s.ends_with('0')
                                && s.split('.').nth(1).is_some_and(|d| d.len() > 2)
                            {
                                s.pop();
                            }
                            s
                        })
                        .or_else(|| v.as_str().map(str::to_string))
                })
                .collect::<Vec<_>>()
                .join(","),
            _ => String::new(),
        };
        if !joined.is_empty() {
            a.push("--tensor-split".into());
            a.push(joined);
        }
    }
    if let Some(overrides) = cfg.get("tensorOverrides").and_then(Value::as_array) {
        for item in overrides {
            let raw_rule = if let Some(rule) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                Some(rule.to_string())
            } else if let (Some(pat), Some(dev)) = (
                item.get("pattern").and_then(Value::as_str),
                item.get("device").and_then(Value::as_str),
            ) {
                if !pat.trim().is_empty() && !dev.trim().is_empty() {
                    Some(format!("{}={}", pat.trim(), dev.trim()))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(raw) = raw_rule {
                if let Some(norm) =
                    crate::strata::args::normalize_tensor_override_for_rpc(&raw, &active_rpc_endpoints)
                {
                    a.push("-ot".into());
                    a.push(norm);
                }
            }
        }
    }
    if let Some(draft_model) = cfg
        .get("modelDraft")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        a.push("--model-draft".into());
        a.push(draft_model.to_string());
    }
    // Strata 3-tier MoE / dense-FFN offload flags (verified against b13642+)
    let mut strata_offload_active = false;
    if let Some(lazy) = cfg
        .get("lazyMode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "auto")
    {
        if !(lazy == "on" && !matches!(load_mode, "mmap" | "mmap+mlock" | "auto")) {
            a.push("--lazy-mode".into());
            a.push(lazy.to_string());
        }
    }
    if cfg.get("allCpuMoe").and_then(Value::as_bool).unwrap_or(false) {
        a.push("-cmoe".into());
        strata_offload_active = true;
    } else if let Some(nc) = cfg.get("nCpuMoe").and_then(Value::as_u64).filter(|&n| n > 0) {
        a.push("-ncmoe".into());
        a.push(nc.to_string());
        strata_offload_active = true;
    } else if let Some(nf) = cfg.get("nCpuFfn").and_then(Value::as_u64).filter(|&n| n > 0) {
        a.push("-ncffn".into());
        a.push(nf.to_string());
        strata_offload_active = true;
    }
    let mut has_moe_cache = false;
    if let Some(per_dev) = cfg
        .get("perDeviceMoeCacheMiB")
        .or_else(|| cfg.get("moeCachePerDeviceMiB"))
        .and_then(Value::as_array)
    {
        let joined: Vec<String> = per_dev
            .iter()
            .filter_map(Value::as_u64)
            .map(|n| n.to_string())
            .collect();
        if !joined.is_empty() {
            a.push("--moe-cache-mib".into());
            a.push(joined.join(","));
            strata_offload_active = true;
            has_moe_cache = per_dev.iter().filter_map(Value::as_u64).any(|n| n > 0);
        }
    } else if let Some(mib) = cfg.get("moeCacheMiB").and_then(Value::as_u64).filter(|&n| n > 0) {
        a.push("--moe-cache-mib".into());
        a.push(mib.to_string());
        strata_offload_active = true;
        has_moe_cache = true;
    }
    if has_moe_cache {
        if let Some(share) = cfg
            .get("moeCacheCpuShare")
            .and_then(Value::as_f64)
            .filter(|&f| f > 0.0 && f <= 1.0)
        {
            a.push("--moe-cache-cpu-share".into());
            a.push(format!("{share:.2}"));
        }
    }
    if cfg
        .get("useCudaMailbox")
        .or_else(|| cfg.get("strataMailbox"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        a.push("--strata-mailbox".into());
    }
    let explicit_fit = cfg.get("fitEnabled").and_then(Value::as_bool);
    if (explicit_fit == Some(false) || (explicit_fit.is_none() && strata_offload_active))
        && !a.iter().any(|x| x == "--fit")
    {
        a.push("--fit".into());
        a.push("off".into());
    }
    if let Some(api_key) = cfg
        .get("apiKey")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        a.push("--api-key".into());
        a.push(api_key.to_string());
    }
    a
}

/// Returns true when every shard already resides in the same directory with contiguous canonical
/// `*-00001-of-0000N.gguf` .. `*-0000N-of-0000N.gguf` filenames so the engine can open shard 1
/// in place with zero copying and zero cross-drive disk usage.
fn shards_already_canonical_in_place(shard_paths: &[String]) -> bool {
    if shard_paths.len() < 2 {
        return false;
    }
    let total = shard_paths.len();
    let first = Path::new(&shard_paths[0]);
    let Some(parent0) = first.parent() else {
        return false;
    };
    let Some(name0) = first.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let suffix0 = format!("-00001-of-{total:05}.gguf");
    let lower0 = name0.to_ascii_lowercase();
    if !lower0.ends_with(&suffix0) || name0.len() <= suffix0.len() {
        return false;
    }
    let prefix = &name0[..name0.len() - suffix0.len()];
    for (idx, p_str) in shard_paths.iter().enumerate() {
        let p = Path::new(p_str);
        if p.parent() != Some(parent0) {
            return false;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            return false;
        };
        let expected_suffix = format!("-{:05}-of-{total:05}.gguf", idx + 1);
        if name.len() != prefix.len() + expected_suffix.len() {
            return false;
        }
        if !name[..prefix.len()].eq_ignore_ascii_case(prefix)
            || !name[prefix.len()..].eq_ignore_ascii_case(&expected_suffix)
        {
            return false;
        }
    }
    true
}

/// Returns true when two paths appear to live on different Windows drive letters (e.g. `D:` vs `C:`).
fn is_different_windows_drive(a: &Path, b: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::path::Component;
        let drive_of = |p: &Path| -> Option<String> {
            match p.components().next()? {
                Component::Prefix(pref) => Some(pref.as_os_str().to_string_lossy().to_ascii_uppercase()),
                _ => None,
            }
        };
        match (drive_of(a), drive_of(b)) {
            (Some(da), Some(db)) => da != db,
            _ => false,
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (a, b);
        false
    }
}

/// Atomically stages a multi-shard GGUF directory (`active-shards.tmp-<pid>-<seq>` ->
/// atomic swap with `active-shards` preserving rollback on failure) and returns
/// `(first_shard_path, total_bytes, staged_entries_json)`.
fn stage_shards_dir_atomic(
    engine_dir: &Path,
    shard_paths: &[String],
) -> Result<(String, u64, Vec<Value>), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

    if shard_paths.is_empty() {
        return Err("No shard paths provided for atomic staging.".to_string());
    }

    // Zero-copy fast path: if shards already live in one directory with canonical
    // `*-00001-of-0000N.gguf` names (e.g. multi-hundred-GB models on D:\models), open them
    // directly in place instead of copying across drives onto C: (prevents os error 112).
    if shards_already_canonical_in_place(shard_paths) {
        let mut staged = Vec::with_capacity(shard_paths.len());
        let mut total_bytes = 0u64;
        for src in shard_paths {
            let src_path = Path::new(src);
            let sz = fs::metadata(src_path)
                .map_err(|e| format!("Missing GGUF shard '{src}': {e}"))?
                .len();
            let name = src_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf")
                .to_string();
            total_bytes = total_bytes.saturating_add(sz);
            staged.push(json!({ "name": name, "size": sz }));
        }
        return Ok((shard_paths[0].clone(), total_bytes, staged));
    }

    // For non-canonical blobs (e.g. Ollama sha256-*), keep staging on the SAME volume as shard 0
    // when engine_dir is on another drive so hard_link succeeds in O(1) with 0 extra disk bytes.
    let effective_stage_root = if is_different_windows_drive(Path::new(&shard_paths[0]), engine_dir) {
        Path::new(&shard_paths[0])
            .parent()
            .map(|p| p.join(".oflo-stage"))
            .unwrap_or_else(|| engine_dir.to_path_buf())
    } else {
        engine_dir.to_path_buf()
    };

    fs::create_dir_all(&effective_stage_root).map_err(|e| e.to_string())?;
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = effective_stage_root.join(format!("active-shards.tmp-{}-{seq}", std::process::id()));
    let cur_dir = effective_stage_root.join("active-shards");
    let prev_dir = effective_stage_root.join("active-shards.prev");
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;

    let mut staged = Vec::with_capacity(shard_paths.len());
    let mut total_bytes = 0u64;
    let total_count = shard_paths.len();
    for (idx, src) in shard_paths.iter().enumerate() {
        let src_path = Path::new(src);
        let sz = match fs::metadata(src_path) {
            Ok(m) => m.len(),
            Err(e) => {
                let _ = fs::remove_dir_all(&tmp_dir);
                return Err(format!("Missing GGUF shard '{src}': {e}"));
            }
        };
        let name = format!("model-{:05}-of-{:05}.gguf", idx + 1, total_count);
        let dst = tmp_dir.join(&name);
        if fs::hard_link(src_path, &dst).is_err() {
            if let Err(e) = fs::copy(src_path, &dst) {
                let _ = fs::remove_dir_all(&tmp_dir);
                return Err(format!("Failed staging shard '{src}': {e}"));
            }
        }
        total_bytes = total_bytes.saturating_add(sz);
        staged.push(json!({ "name": name, "size": sz }));
    }

    let _ = fs::remove_dir_all(&prev_dir);
    if cur_dir.exists() {
        if let Err(e) = fs::rename(&cur_dir, &prev_dir) {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("Failed rotating prior active-shards directory: {e}"));
        }
    }
    if let Err(e) = fs::rename(&tmp_dir, &cur_dir) {
        if prev_dir.exists() && !cur_dir.exists() {
            let _ = fs::rename(&prev_dir, &cur_dir);
        }
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!("Failed swapping active-shards directory: {e}"));
    }
    let _ = fs::remove_dir_all(&prev_dir);

    let first_shard = cur_dir
        .join(format!("model-00001-of-{total_count:05}.gguf"))
        .to_string_lossy()
        .into_owned();
    Ok((first_shard, total_bytes, staged))
}

/// Stages single or multi-shard GGUF blobs atomically and writes `active-shards.manifest.json`.
pub fn stage_model_shards_atomic(
    engine_dir: &Path,
    plan: &EngineRuntimePlan,
) -> Result<String, String> {
    fs::create_dir_all(engine_dir).map_err(|e| e.to_string())?;
    let manifest_path = engine_dir.join("active-shards.manifest.json");
    let clean_digest = plan.digest.trim_start_matches("sha256:").to_string();

    if plan.gguf_paths.is_empty() {
        return Err(format!("No GGUF paths in plan for '{}'.", plan.model_tag));
    }

    if plan.gguf_paths.len() == 1 {
        let p0 = &plan.gguf_paths[0];
        let sz = fs::metadata(p0)
            .map_err(|e| format!("Missing GGUF blob '{p0}': {e}"))?
            .len();
        let bn = Path::new(p0)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf");
        let manifest = json!({
            "model": plan.model_tag,
            "version": "active",
            "digest": clean_digest,
            "modelPath": p0,
            "shardCount": 1,
            "totalBytes": sz,
            "shards": [{ "name": bn, "size": sz, "digest": plan.digest }],
            "updatedUtc": Utc::now().to_rfc3339(),
        });
        write_atomic(
            &manifest_path,
            &(serde_json::to_string_pretty(&manifest).unwrap_or_default() + "\n"),
        )
        .map_err(|e| e.to_string())?;
        return Ok(p0.clone());
    }

    let total_count = plan.gguf_paths.len();
    let (first_shard, total_bytes, staged) = stage_shards_dir_atomic(engine_dir, &plan.gguf_paths)?;
    let manifest = json!({
        "model": plan.model_tag,
        "version": "active",
        "digest": clean_digest,
        "modelPath": first_shard,
        "shardCount": total_count,
        "totalBytes": total_bytes,
        "shards": staged,
        "updatedUtc": Utc::now().to_rfc3339(),
    });
    write_atomic(
        &manifest_path,
        &(serde_json::to_string_pretty(&manifest).unwrap_or_default() + "\n"),
    )
    .map_err(|e| e.to_string())?;
    Ok(first_shard)
}

// ============================================================================
// Native Rust Engine Stack Lifecycle (Start / Stop / Health Probe / Atomic Switch)
// ============================================================================

fn shared_health_http_client() -> &'static reqwest::Client {
    crate::http_clients::loopback_health_client()
}

/// Fires a non-blocking 4-token warmup request immediately after `llama-server` passes `/health`
/// so prefill + 1-tok decode CUDA graphs, scratch buffers, and Slot 0 KV cache pages are
/// pre-allocated BEFORE the user's first interactive prompt arrives (shaving 1-3s off cold TTFT).
fn spawn_post_health_warmup(
    probe_host: &str,
    engine_port: u16,
    model_tag: &str,
    api_key: Option<&str>,
) {
    if cfg!(test) || env::var("OFLO_SKIP_WARMUP").ok().as_deref() == Some("1") {
        return;
    }
    let url = format!("http://{probe_host}:{engine_port}/v1/chat/completions");
    let model = if model_tag.trim().is_empty() {
        "default".to_string()
    } else {
        model_tag.trim().to_string()
    };
    let auth_header = api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|k| format!("Bearer {k}"));
    tokio::spawn(async move {
        let payload = json!({
            "model": model,
            "messages": [
                { "role": "system", "content": "You are a concise, accurate coding and analysis assistant." },
                { "role": "user", "content": "Reply ok." }
            ],
            "max_tokens": 1,
            "temperature": 0,
            "stream": false,
            "cache_prompt": true,
            "id_slot": 0,
            "chat_template_kwargs": { "enable_thinking": false }
        });
        let mut req = crate::http_clients::inference_client()
            .post(&url)
            .timeout(Duration::from_secs(45))
            .json(&payload);
        if let Some(auth) = auth_header {
            req = req.header("Authorization", auth);
        }
        if let Ok(resp) = req.send().await {
            let _ = resp.bytes().await;
        }
    });
}

/// Probes an HTTP health endpoint once (`2xx` => `true`).
pub async fn probe_http_health(url: &str, timeout: Duration) -> bool {
    match shared_health_http_client()
        .get(url)
        .timeout(timeout)
        .send()
        .await
    {
        Ok(resp) => {
            let ok = resp.status().is_success();
            let _ = resp.bytes().await;
            ok
        }
        Err(_) => false,
    }
}

/// Polls an HTTP health endpoint until healthy, process exits, or `max_wait` expires.
pub async fn wait_for_health_or_exit(
    url: &str,
    pid: Option<u32>,
    max_wait: Duration,
) -> Result<bool, String> {
    let client = shared_health_http_client();
    let started = Instant::now();
    let deadline = started + max_wait;
    while Instant::now() < deadline {
        if let Some(p) = pid {
            if !is_process_alive(p) {
                return Err(format!("Process PID {p} exited before {url} became healthy."));
            }
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        let req_timeout = remaining.min(Duration::from_millis(800));
        if let Ok(resp) = client.get(url).timeout(req_timeout).send().await {
            let ok = resp.status().is_success();
            let _ = resp.bytes().await;
            if ok {
                if let Some(p) = pid {
                    if !is_process_alive(p) {
                        return Err(format!("Process PID {p} exited (port likely held by another process) before {url} became healthy."));
                    }
                }
                return Ok(true);
            }
        }
        if let Some(p) = pid {
            if !is_process_alive(p) {
                return Err(format!("Process PID {p} exited before {url} became healthy."));
            }
        }
        let elapsed = started.elapsed();
        let step = if elapsed < Duration::from_secs(1) {
            Duration::from_millis(25)
        } else if elapsed < Duration::from_secs(5) {
            Duration::from_millis(50)
        } else {
            Duration::from_millis(100)
        };
        let sleep_for = step.min(deadline.saturating_duration_since(Instant::now()));
        if sleep_for.is_zero() {
            break;
        }
        tokio::time::sleep(sleep_for).await;
    }
    Ok(false)
}

/// Stops ONLY the tracked `llama-server` process from `state_dir/llama-server.pid`
/// (with a port-scoped fallback for `DEFAULT_ENGINE_PORT` when the PID file is absent or stale),
/// preserving `jstack-router` (`:11434`), `oflo-verifyd`, and any co-resident draft/slot servers.
pub fn stop_llama_server_only(state_dir: &Path) -> EngineStopResult {
    stop_llama_server_only_on_port(state_dir, DEFAULT_ENGINE_PORT)
}

#[cfg(windows)]
fn find_listening_llama_server_pids_on_port(port: u16) -> Vec<u32> {
    let mut cmd = Command::new("netstat");
    cmd.args(["-ano", "-p", "TCP"]);
    hide_window(&mut cmd);
    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let port_suffix = format!(":{port}");
    let mut candidate_pids = Vec::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 5
            && cols[0].eq_ignore_ascii_case("TCP")
            && cols[1].ends_with(&port_suffix)
            && cols[3].eq_ignore_ascii_case("LISTENING")
        {
            if let Ok(pid) = cols[4].parse::<u32>() {
                if pid > 0 && !candidate_pids.contains(&pid) {
                    candidate_pids.push(pid);
                }
            }
        }
    }
    let mut llama_pids = Vec::new();
    for pid in candidate_pids {
        let mut tl = Command::new("tasklist");
        tl.args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"]);
        hide_window(&mut tl);
        if let Ok(tl_out) = tl.output() {
            let line = String::from_utf8_lossy(&tl_out.stdout).to_ascii_lowercase();
            if line.contains("oflo-engine") || line.contains("llama-server") {
                llama_pids.push(pid);
            }
        }
    }
    llama_pids
}

fn kill_single_llama_pid(pid: u32, stopped: &mut Vec<String>, warnings: &mut Vec<String>) {
    if pid == 0 {
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{
            OpenProcess, TerminateProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE,
            PROCESS_TERMINATE,
        };
        // Fast native Win32 terminate (<5 ms) instead of spawning 2x taskkill + 1200ms poll loop.
        let handle = unsafe { OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, 0, pid) };
        if !handle.is_null() {
            let term_ok = unsafe { TerminateProcess(handle, 1) } != 0;
            if term_ok {
                let wait_rc = unsafe { WaitForSingleObject(handle, 1500) };
                unsafe { CloseHandle(handle) };
                if wait_rc == WAIT_OBJECT_0 || !is_process_alive(pid) {
                    stopped.push(format!("llama-server(pid={pid})"));
                    return;
                }
            } else {
                unsafe { CloseHandle(handle) };
            }
        }
        // Fallback for process trees if direct handle open failed (e.g. elevated/child tree).
        let mut forced = Command::new("taskkill");
        forced
            .args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        hide_window(&mut forced);
        match forced.status() {
            Ok(st) if st.success() => stopped.push(format!("llama-server(pid={pid})")),
            Ok(_) => {}
            Err(e) => warnings.push(format!("taskkill pid {pid}: {e}")),
        }
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status();
        stopped.push(format!("llama-server(pid={pid})"));
    }
}

pub fn stop_llama_server_only_on_port(state_dir: &Path, engine_port: u16) -> EngineStopResult {
    let mut stopped = Vec::new();
    let mut warnings = Vec::new();
    let mut seen_pids = Vec::new();
    let pid_path = state_dir.join("llama-server.pid");
    let cleanup = resilience::cleanup_stale_pid_file(&pid_path);
    if let Some(pid) = cleanup.live_pid {
        // Verify the live PID still belongs to an Oflo/llama engine before terminating so a
        // recycled OS PID belonging to an unrelated application is never killed.
        let image_matches = resilience::query_process_image_name(pid)
            .map(|img| {
                let low = img.to_ascii_lowercase();
                low.contains("oflo-engine") || low.contains("llama-server")
            })
            .unwrap_or(true);
        if image_matches {
            seen_pids.push(pid);
            kill_single_llama_pid(pid, &mut stopped, &mut warnings);
        }
        let _ = fs::remove_file(&pid_path);
    }
    let _ = resilience::cleanup_stale_pid_file(&state_dir.join("oflo-engine.pid"));

    #[cfg(windows)]
    {
        // Fast <0.1ms port-free gate: skip slow netstat/tasklist spawns when port is already free.
        if std::net::TcpListener::bind(("127.0.0.1", engine_port)).is_err() {
            for pid in find_listening_llama_server_pids_on_port(engine_port) {
                if !seen_pids.contains(&pid) {
                    seen_pids.push(pid);
                    kill_single_llama_pid(pid, &mut stopped, &mut warnings);
                }
            }
            let deadline = std::time::Instant::now() + Duration::from_millis(1800);
            while std::time::Instant::now() < deadline {
                if std::net::TcpListener::bind(("127.0.0.1", engine_port)).is_ok() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }

    EngineStopResult {
        ok: true,
        stopped_images: stopped,
        warnings,
    }
}

/// Locates the `oflo-verifyd` executable next to the running binary, in `local-aide/bin`,
/// or in the repository `rust/bin` staging folder.
pub fn resolve_oflo_verifyd_exe(state_dir: &Path, engine_dir: &Path) -> Option<PathBuf> {
    let bin_name = if cfg!(windows) {
        "oflo-verifyd.exe"
    } else {
        "oflo-verifyd"
    };
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(bin_name));
        }
    }
    if let Some(root) = state_dir.parent() {
        candidates.push(root.join("bin").join(bin_name));
    }
    if let Some(root) = engine_dir.parent() {
        candidates.push(root.join("bin").join(bin_name));
    }
    candidates.push(engine_dir.join(bin_name));
    if let Ok(profile) = std::env::var("USERPROFILE") {
        let p = PathBuf::from(profile);
        candidates.push(p.join("local-aide").join("bin").join(bin_name));
        candidates.push(p.join("Offload").join("rust").join("bin").join(bin_name));
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(windows)]
fn find_listening_pids_matching_image_on_port(port: u16, image_substr: &str) -> Vec<u32> {
    let mut cmd = Command::new("netstat");
    cmd.args(["-ano", "-p", "TCP"]);
    hide_window(&mut cmd);
    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let port_suffix = format!(":{port}");
    let needle = image_substr.to_ascii_lowercase();
    let mut candidate_pids = Vec::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 5
            && cols[0].eq_ignore_ascii_case("TCP")
            && cols[1].ends_with(&port_suffix)
            && cols[3].eq_ignore_ascii_case("LISTENING")
        {
            if let Ok(pid) = cols[4].parse::<u32>() {
                if pid > 0 && !candidate_pids.contains(&pid) {
                    candidate_pids.push(pid);
                }
            }
        }
    }
    let mut matched = Vec::new();
    for pid in candidate_pids {
        let mut tl = Command::new("tasklist");
        tl.args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"]);
        hide_window(&mut tl);
        if let Ok(tl_out) = tl.output() {
            let line = String::from_utf8_lossy(&tl_out.stdout).to_ascii_lowercase();
            if line.contains(&needle) {
                matched.push(pid);
            }
        }
    }
    matched
}

/// Stops any running `oflo-verifyd` sidecar (by PID file + port listener) to release GPU VRAM
/// cleanly before switching back to `llama-server` or starting cluster training.
pub fn stop_verifyd_if_running(state_dir: &Path, verifyd_port: u16) -> EngineStopResult {
    let mut stopped = Vec::new();
    let mut warnings = Vec::new();
    let mut seen_pids = Vec::new();
    let pid_path = state_dir.join("oflo-verifyd.pid");
    if let Ok(raw) = fs::read_to_string(&pid_path) {
        if let Ok(pid) = raw.trim().parse::<u32>() {
            if pid > 0 {
                seen_pids.push(pid);
                kill_single_llama_pid(pid, &mut stopped, &mut warnings);
            }
        }
        let _ = fs::remove_file(&pid_path);
    }
    #[cfg(windows)]
    {
        if std::net::TcpListener::bind(("127.0.0.1", verifyd_port)).is_err() {
            for pid in find_listening_pids_matching_image_on_port(verifyd_port, "oflo-verifyd") {
                if !seen_pids.contains(&pid) {
                    seen_pids.push(pid);
                    kill_single_llama_pid(pid, &mut stopped, &mut warnings);
                }
            }
            let deadline = std::time::Instant::now() + Duration::from_millis(1500);
            while std::time::Instant::now() < deadline {
                if std::net::TcpListener::bind(("127.0.0.1", verifyd_port)).is_ok() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }
    EngineStopResult {
        ok: true,
        stopped_images: stopped,
        warnings,
    }
}

/// Swaps ServerPC from `llama-server` (`:11436`) to `oflo-verifyd` (`127.0.0.1:<verifyd_port>`)
/// for full-vocabulary 1-pass batched speculative verification while keeping `jstack-router`
/// alive on `:11434`. Automatically restores `llama-server` on any startup failure.
pub async fn start_verifyd_for_speculative(
    state_dir: &Path,
    engine_dir: &Path,
    verifyd_port: u16,
    load_timeout: Duration,
) -> Result<(), String> {
    let config_path = resolve_reconfigure_engine_config_path(state_dir, engine_dir);
    let raw_cfg = fs::read_to_string(&config_path)
        .map_err(|e| format!("failed reading {}: {e}", config_path.display()))?;
    let cfg_val: Value = serde_json::from_str(&raw_cfg)
        .map_err(|e| format!("invalid {}: {e}", config_path.display()))?;
    let model_path = resolve_reconfigure_model_path(engine_dir, &cfg_val)?;
    let verifyd_exe = resolve_oflo_verifyd_exe(state_dir, engine_dir)
        .ok_or_else(|| "oflo-verifyd binary not found in local-aide/bin or Offload/rust/bin".to_string())?;
    let engine_port = cfg_val
        .get("enginePort")
        .and_then(Value::as_u64)
        .map(|p| p as u16)
        .unwrap_or(DEFAULT_ENGINE_PORT);
    let router_port = cfg_val
        .get("routerPort")
        .and_then(Value::as_u64)
        .map(|p| p as u16)
        .unwrap_or(DEFAULT_ROUTER_PORT);
    let ctx_size = cfg_val
        .get("ctxTotal")
        .or_else(|| cfg_val.get("ctxSize"))
        .and_then(Value::as_u64)
        .map(|c| (c as u32).clamp(4096, 32768))
        .unwrap_or(32768);
    let n_gpu_layers = cfg_val
        .get("nGpuLayers")
        .or_else(|| cfg_val.get("gpuLayers"))
        .and_then(Value::as_i64)
        .unwrap_or(999);

    // Ensure b13642 llama.dll / ggml-cuda.dll runtime is present in engine_dir.
    let llama_lib_dir = resolve_llama_server_exe(engine_dir)
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| engine_dir.to_path_buf());
    if !llama_lib_dir.join(if cfg!(windows) { "llama.dll" } else { "libllama.so" }).is_file() {
        return Err(format!("llama.dll missing under {}", llama_lib_dir.display()));
    }

    // Free ServerPC VRAM cleanly: stop llama-server (:11436) and any stale oflo-verifyd (:11441).
    if !is_jstack_router_healthy(router_port).await {
        stop_ollama_if_squatting_router_port();
    }
    let _ = stop_verifyd_if_running(state_dir, verifyd_port);
    let _ = stop_llama_server_only_on_port(state_dir, engine_port);
    tokio::time::sleep(Duration::from_millis(150)).await;

    fs::create_dir_all(state_dir).map_err(|e| e.to_string())?;
    let log_path = state_dir.join("oflo-verifyd.log");
    let log_start_offset = fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
    let out_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| format!("open {}: {e}", log_path.display()))?;
    let err_file = out_file.try_clone().map_err(|e| e.to_string())?;

    let mut verifyd_args = vec![
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        verifyd_port.to_string(),
        "--llama-lib-dir".to_string(),
        llama_lib_dir.to_string_lossy().into_owned(),
        "--model".to_string(),
        model_path.clone(),
        "--n-gpu-layers".to_string(),
        n_gpu_layers.to_string(),
        "--n-ctx".to_string(),
        ctx_size.to_string(),
        "--n-batch".to_string(),
        "2048".to_string(),
        "--n-seq-max".to_string(),
        "2".to_string(),
    ];
    if let Some(lm) = cfg_val
        .get("loadMode")
        .or_else(|| cfg_val.get("strataLoadMode"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        verifyd_args.push("--load-mode".to_string());
        verifyd_args.push(lm.to_string());
    }
    let mut verifyd_rpc_eps: Vec<String> = Vec::new();
    if let Some(arr) = cfg_val.get("rpcEndpoints").and_then(Value::as_array) {
        verifyd_rpc_eps = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !verifyd_rpc_eps.is_empty() {
            verifyd_args.push("--rpc".to_string());
            verifyd_args.push(verifyd_rpc_eps.join(","));
            if let Some(devs) = cfg_val.get("deviceOrder").and_then(Value::as_array) {
                let ds: Vec<&str> = devs.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()).collect();
                if !ds.is_empty() {
                    verifyd_args.push("--device".to_string());
                    verifyd_args.push(ds.join(","));
                }
            }
            if let Some(sm) = cfg_val.get("splitMode").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                verifyd_args.push("--split-mode".to_string());
                verifyd_args.push(sm.to_string());
            }
            if let Some(ts) = cfg_val.get("tensorSplit").and_then(Value::as_array) {
                let parts: Vec<String> = ts.iter().filter_map(Value::as_f64).map(|v| format!("{v:.4}")).collect();
                if !parts.is_empty() {
                    verifyd_args.push("--tensor-split".to_string());
                    verifyd_args.push(parts.join(","));
                }
            }
        }
    }
    if let Some(ots) = cfg_val
        .get("tensorOverrides")
        .or_else(|| cfg_val.get("strataTensorOverrides"))
        .and_then(Value::as_array)
    {
        for ot in ots.iter().filter_map(Value::as_str).filter(|s| !s.is_empty()) {
            if let Some(norm) =
                crate::strata::args::normalize_tensor_override_for_rpc(ot, &verifyd_rpc_eps)
            {
                verifyd_args.push("-ot".to_string());
                verifyd_args.push(norm);
            }
        }
    }

    let mut cmd = Command::new(&verifyd_exe);
    cmd.args(&verifyd_args)
    .current_dir(&llama_lib_dir)
    .env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0")
    .stdin(Stdio::null())
    .stdout(Stdio::from(out_file))
    .stderr(Stdio::from(err_file));
    hide_window(&mut cmd);

    let child = cmd
        .spawn()
        .map_err(|e| format!("failed spawning {}: {e}", verifyd_exe.display()))?;
    let pid = child.id();
    let _ = fs::write(state_dir.join("oflo-verifyd.pid"), pid.to_string());

    ensure_jstack_router_running_after_rpc_reload(state_dir, engine_dir, &config_path, router_port)
        .await;

    let health_url = format!("http://127.0.0.1:{verifyd_port}/health");
    let wait_res = wait_for_health_or_exit(
        &health_url,
        Some(pid),
        load_timeout.clamp(Duration::from_secs(20), Duration::from_secs(120)),
    )
    .await;

    match wait_res {
        Ok(true) => {
            // Confirm `available: true` in JSON response.
            let avail = shared_health_http_client()
                .get(&health_url)
                .timeout(Duration::from_secs(2))
                .send()
                .await
                .ok()
                .filter(|r| r.status().is_success());
            let ok_avail = match avail {
                Some(r) => r
                    .json::<Value>()
                    .await
                    .ok()
                    .and_then(|v| v.get("available").and_then(Value::as_bool))
                    .unwrap_or(false),
                None => false,
            };
            if ok_avail {
                return Ok(());
            }
            let _ = stop_verifyd_if_running(state_dir, verifyd_port);
            Err("oflo-verifyd responded healthy but available=false".to_string())
        }
        Ok(false) => {
            let _ = stop_verifyd_if_running(state_dir, verifyd_port);
            let tail = read_new_log_tail_since(&log_path, log_start_offset, 10);
            Err(format!("oflo-verifyd (PID {pid}) timed out waiting for /health [log: {tail}]"))
        }
        Err(e) => {
            let _ = stop_verifyd_if_running(state_dir, verifyd_port);
            let tail = read_new_log_tail_since(&log_path, log_start_offset, 10);
            Err(format!("oflo-verifyd exited during load: {e} [log: {tail}]"))
        }
    }
}

/// Physics-based RPC model load timeout clamped into `90s..=240s` so multi-GB remote layer
/// streaming over 1GbE, 2.5GbE, or Wi-Fi plus CUDA 12.8 Blackwell graph init is never killed mid-load.
pub fn compute_rpc_load_timeout(remote_bytes: u64, link_bytes_per_sec: u64) -> Duration {
    if remote_bytes == 0 {
        return Duration::from_secs(60);
    }
    let bps = link_bytes_per_sec.max(5 * 1024 * 1024) as f64;
    let est_secs = 75.0 + ((remote_bytes as f64) / bps) * 2.5;
    Duration::from_secs(est_secs.round().clamp(90.0, 240.0) as u64)
}

/// Returns true when `exe` points to the clean-slate native `oflo-engine[.exe]` binary.
pub fn is_oflo_engine_exe(exe: &Path) -> bool {
    exe.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| {
            n.eq_ignore_ascii_case("oflo-engine.exe") || n.eq_ignore_ascii_case("oflo-engine")
        })
}

/// Builds clean native CLI arguments for `oflo-engine[.exe]` without any legacy `llama-server`
/// flags (such as `--device CUDA0` which crashes on CPU-only nodes; `oflo-engine` auto-probes
/// GPU SM capabilities and falls back to AVX-512/AVX2 automatically).
pub fn build_oflo_engine_args(
    cfg: &Value,
    engine_host: &str,
    engine_port: u16,
    model_path: &str,
) -> Vec<String> {
    let ctx_size = cfg
        .get("ctxSize")
        .and_then(Value::as_u64)
        .unwrap_or(65536);
    let ubatch = cfg
        .get("ubatchSize")
        .and_then(Value::as_u64)
        .unwrap_or(2048);
    let mut a = vec![
        "--model".to_string(),
        model_path.to_string(),
        "--host".to_string(),
        engine_host.to_string(),
        "--port".to_string(),
        engine_port.to_string(),
        "--ctx-size".to_string(),
        ctx_size.to_string(),
        "--ubatch-size".to_string(),
        ubatch.to_string(),
    ];
    if let Some(rpc_eps) = cfg.get("rpcEndpoints").and_then(Value::as_array) {
        let joined: Vec<String> = rpc_eps
            .iter()
            .filter_map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()))
            .map(ToString::to_string)
            .collect();
        if !joined.is_empty() {
            a.push("--rpc".to_string());
            a.push(joined.join(","));
        }
    }
    a
}

/// Spawns `oflo-engine` (preferred v8 native engine) or legacy `llama-server` with consistent
/// logging (`llama-server-prod.log`) and PID tracking (`state_dir/llama-server.pid`).
pub fn spawn_llama_server_configured(
    state_dir: &Path,
    engine_exe: &Path,
    engine_cfg: &Value,
    engine_host: &str,
    engine_port: u16,
    model_path: &str,
) -> Result<u32, String> {
    fs::create_dir_all(state_dir).map_err(|e| e.to_string())?;
    let engine_label = if is_oflo_engine_exe(engine_exe) {
        "oflo-engine"
    } else {
        "llama-server"
    };
    // Self-healing pre-flight: reap stale PID files and remediate Oflo port squatters before spawn.
    let _ = resilience::cleanup_stale_pid_file(&state_dir.join("llama-server.pid"));
    let _ = resilience::cleanup_stale_pid_file(&state_dir.join("oflo-engine.pid"));
    if let resilience::PortRemediationOutcome::BlockedByExternal { port, blockers } =
        resilience::remediate_port_squatter(
            engine_port,
            &["oflo-engine", "llama-server", "oflo-verifyd"],
            Duration::from_millis(2000),
        )
    {
        let desc = blockers
            .iter()
            .map(|b| format!("{} (PID {})", b.image_name, b.pid))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "[OFLO_ERR_PORT_SQUATTER] Cannot spawn {engine_label}: port {port} is occupied by external process(es) [{desc}]. Hint: stop the conflicting process or change enginePort in engine-config.json."
        ));
    }
    let ls_args = if is_oflo_engine_exe(engine_exe) {
        build_oflo_engine_args(engine_cfg, engine_host, engine_port, model_path)
    } else {
        build_llama_server_args(engine_cfg, engine_host, engine_port, model_path)
    };
    let ls_log_path = state_dir.join("llama-server-prod.log");
    let ls_stdout = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&ls_log_path)
        .map_err(|e| format!("Failed opening {}: {e}", ls_log_path.display()))?;
    let ls_stderr = ls_stdout
        .try_clone()
        .map_err(|e| format!("Failed cloning log handle: {e}"))?;

    let mut ls_cmd = Command::new(engine_exe);
    ls_cmd
        .args(&ls_args)
        .env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::from(ls_stdout))
        .stderr(Stdio::from(ls_stderr));
    let uses_mmap_strata = engine_cfg
        .get("loadMode")
        .and_then(Value::as_str)
        .is_some_and(|m| m.eq_ignore_ascii_case("mmap"))
        && (engine_cfg.get("allCpuMoe").and_then(Value::as_bool).unwrap_or(false)
            || engine_cfg.get("nCpuMoe").and_then(Value::as_u64).unwrap_or(0) > 0);
    if uses_mmap_strata {
        ls_cmd.env("LLAMA_MOE_CACHE_DIRECT_IO", "1");
    }
    if let Some(qd) = engine_cfg
        .get("dioQueueDepth")
        .and_then(Value::as_u64)
        .filter(|&q| (4..=32).contains(&q))
    {
        ls_cmd.env("LLAMA_STRATA_DIO_QD", qd.to_string());
    }

    if let Some(lib_dir) = engine_exe.parent() {
        let cuda13 = lib_dir.join("cuda_v13");
        let cuda12 = lib_dir.join("cuda_v12");
        let use_dir = if cuda13.is_dir() {
            cuda13
        } else if cuda12.is_dir() {
            cuda12
        } else {
            lib_dir.to_path_buf()
        };
        if let Ok(cur_path) = env::var("PATH") {
            let sep = if cfg!(windows) { ";" } else { ":" };
            let parent_fallback = lib_dir
                .parent()
                .filter(|p| p.is_dir())
                .map(|p| format!("{}{sep}", p.display()))
                .unwrap_or_default();
            ls_cmd.env(
                "PATH",
                format!(
                    "{}{sep}{}{sep}{parent_fallback}{cur_path}",
                    use_dir.display(),
                    lib_dir.display()
                ),
            );
        }
        if use_dir.is_dir() {
            ls_cmd.current_dir(&use_dir);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW (0x08000000) | ABOVE_NORMAL_PRIORITY_CLASS (0x00008000)
        // Keeps llama-server above normal apps without priority-15 starving CUDA/RPC/router I/O.
        ls_cmd.creation_flags(0x0800_0000 | 0x0000_8000);
    }
    #[cfg(not(windows))]
    hide_window(&mut ls_cmd);

    let ls_child = ls_cmd
        .spawn()
        .map_err(|e| {
            format!(
                "[OFLO_ERR_ENGINE_SPAWN_FAILED] Failed spawning {}: {e}. Hint: verify binary permissions and CUDA/runtime DLLs.",
                engine_exe.display()
            )
        })?;
    let pid = ls_child.id();
    let _ = resilience::write_pid_file(&state_dir.join("llama-server.pid"), pid);
    if is_oflo_engine_exe(engine_exe) {
        let _ = resilience::write_pid_file(&state_dir.join("oflo-engine.pid"), pid);
    }
    Ok(pid)
}

/// Stops running `jstack-router`, `oflo-engine`, `oflo-rpc`, `llama-server`, `rpc-server`,
/// `oflo-verifyd`, and `ollama` processes cleanly.
pub fn stop_engine_stack() -> EngineStopResult {
    let mut stopped = Vec::new();
    let mut warnings = Vec::new();

    #[cfg(windows)]
    {
        for img in [
            "jstack-router.exe",
            "oflo-engine.exe",
            "oflo-rpc.exe",
            "llama-server.exe",
            "ggml-rpc-server.exe",
            "rpc-server.exe",
            "oflo-verifyd.exe",
            "ollama.exe",
        ] {
            let mut cmd = Command::new("taskkill");
            cmd.args(["/F", "/T", "/IM", img])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            hide_window(&mut cmd);
            match cmd.status() {
                Ok(st) if st.success() => stopped.push(img.to_string()),
                Ok(_) => {} // Not running — expected
                Err(e) => warnings.push(format!("taskkill {img}: {e}")),
            }
        }
    }

    #[cfg(not(windows))]
    {
        for img in [
            "jstack-router",
            "oflo-engine",
            "oflo-rpc",
            "llama-server",
            "ggml-rpc-server",
            "rpc-server",
            "oflo-verifyd",
            "ollama",
        ] {
            let status = Command::new("pkill")
                .args(["-f", img])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            match status {
                Ok(st) if st.success() => stopped.push(img.to_string()),
                Ok(_) => {}
                Err(e) => warnings.push(format!("pkill {img}: {e}")),
            }
        }
    }

    EngineStopResult {
        ok: true,
        stopped_images: stopped,
        warnings,
    }
}

/// Starts `llama-server.exe` on `plan.engine_port` (default `:11436`) and `jstack-router.exe` on
/// `plan.router_port` (default `:11434`), verifying BOTH `:11436/health` AND `:11434/router/health`!
pub async fn start_engine_stack(
    state_dir: &Path,
    engine_dir: &Path,
    plan: &EngineRuntimePlan,
) -> Result<EngineStackStartResult, String> {
    fs::create_dir_all(state_dir).map_err(|e| e.to_string())?;
    let staged_model_path = stage_model_shards_atomic(engine_dir, plan)?;

    let engine_label = if is_oflo_engine_exe(&plan.engine_exe) {
        "oflo-engine"
    } else {
        "llama-server"
    };
    if !plan.engine_exe.is_file() {
        return Err(format!(
            "[OFLO_ERR_ENGINE_SPAWN_FAILED] {engine_label} executable not found at '{}'. Hint: verify local-aide/engine or rust/bin staging.",
            plan.engine_exe.display()
        ));
    }

    let engine_pid = spawn_llama_server_configured(
        state_dir,
        &plan.engine_exe,
        &plan.engine_config,
        &plan.engine_host,
        plan.engine_port,
        &staged_model_path,
    )?;

    let engine_health_url = format!("http://127.0.0.1:{}/health", plan.engine_port);
    let engine_healthy =
        match wait_for_health_or_exit(&engine_health_url, Some(engine_pid), Duration::from_secs(90))
            .await
        {
            Ok(true) => {
                let api_key = plan.engine_config.get("apiKey").and_then(Value::as_str);
                spawn_post_health_warmup("127.0.0.1", plan.engine_port, &plan.model_tag, api_key);
                true
            }
            Ok(false) => {
                kill_pid_best_effort(engine_pid);
                return Err(format!(
                    "[OFLO_ERR_ENGINE_UNAVAILABLE] {engine_label} (PID {engine_pid}) failed health probe at {engine_health_url} within 90s. Hint: check llama-server-prod.log for VRAM/model load errors."
                ));
            }
            Err(e) => {
                kill_pid_best_effort(engine_pid);
                return Err(e);
            }
        };

    // Self-healing pre-flight for jstack-router: clean stale PID file and reclaim router port.
    let router_pid_path = state_dir.join("jstack-router.pid");
    let _ = resilience::cleanup_stale_pid_file(&router_pid_path);
    if let resilience::PortRemediationOutcome::BlockedByExternal { port, blockers } =
        resilience::remediate_port_squatter(
            plan.router_port,
            &["jstack-router", "ollama"],
            Duration::from_millis(2000),
        )
    {
        kill_pid_best_effort(engine_pid);
        let desc = blockers
            .iter()
            .map(|b| format!("{} (PID {})", b.image_name, b.pid))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "[OFLO_ERR_PORT_SQUATTER] Cannot spawn jstack-router: port {port} is occupied by external process(es) [{desc}]. Hint: stop the conflicting process or change routerPort in engine-config.json."
        ));
    }

    let router_bin = plan
        .router_exe
        .clone()
        .filter(|p| p.is_file())
        .or_else(|| resolve_binary("jstack-router", state_dir, engine_dir, None))
        .ok_or_else(|| {
            kill_pid_best_effort(engine_pid);
            "[OFLO_ERR_ENGINE_SPAWN_FAILED] jstack-router executable not found in bin/, engine/, or rust/bin/.".to_string()
        })?;

    let router_log_path = state_dir.join("llama-router.log");
    let r_stdout = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&router_log_path)
        .map_err(|e| format!("Failed opening {}: {e}", router_log_path.display()))?;
    let r_stderr = r_stdout
        .try_clone()
        .map_err(|e| format!("Failed cloning router log handle: {e}"))?;

    let mut r_cmd = Command::new(&router_bin);
    r_cmd
        .env("LOCAL_AIDE_ENGINE_CONFIG", &plan.engine_config_path)
        .env("LOCAL_AIDE_ROUTER_HOST", &plan.router_host)
        .stdin(Stdio::null())
        .stdout(Stdio::from(r_stdout))
        .stderr(Stdio::from(r_stderr));
    hide_window(&mut r_cmd);

    let r_child = match r_cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            kill_pid_best_effort(engine_pid);
            return Err(format!(
                "[OFLO_ERR_ENGINE_SPAWN_FAILED] Failed spawning {}: {e}",
                router_bin.display()
            ));
        }
    };
    let router_pid = r_child.id();
    let _ = resilience::write_pid_file(&router_pid_path, router_pid);

    let router_health_url = format!("http://127.0.0.1:{}/router/health", plan.router_port);
    let router_healthy =
        match wait_for_health_or_exit(&router_health_url, Some(router_pid), Duration::from_secs(20))
            .await
        {
            Ok(true) => true,
            Ok(false) => {
                kill_pid_best_effort(router_pid);
                kill_pid_best_effort(engine_pid);
                let _ = fs::remove_file(&router_pid_path);
                return Err(format!(
                    "[OFLO_ERR_ENGINE_UNAVAILABLE] jstack-router (PID {router_pid}) failed health probe at {router_health_url} within 20s."
                ));
            }
            Err(e) => {
                kill_pid_best_effort(router_pid);
                kill_pid_best_effort(engine_pid);
                let _ = fs::remove_file(&router_pid_path);
                return Err(e);
            }
        };

    Ok(EngineStackStartResult {
        ok: engine_healthy && router_healthy,
        engine_pid,
        router_pid: Some(router_pid),
        engine_port: plan.engine_port,
        router_port: plan.router_port,
        staged_model_path,
        engine_healthy,
        router_healthy,
        message: format!(
            "Started {engine_label} (PID {engine_pid}, :{}) + jstack-router (PID {router_pid}, :{}).",
            plan.engine_port, plan.router_port
        ),
    })
}

/// Atomically switches the active model/slot configuration:
/// 1. Builds the plan & writes `engine-config.json` with automatic `.bak` backup.
/// 2. Stops existing engine processes and starts the new stack with `:11436/health` + `:11434/router/health` verification.
/// 3. On success: persists `OfloConfig` (`active_model` + `slots`).
/// 4. On failure: automatically restores `engine-config.json` from `.bak` and preserves prior `OfloConfig`!
pub async fn switch_engine_atomic(
    config_store: &OfloConfigStore,
    model_tag: &str,
    slots_override: Option<i32>,
    catalog: &OllamaCatalogService,
    engine_dir_override: Option<&Path>,
) -> Result<SwitchEngineOutcome, String> {
    let opts = EnginePlanOptions {
        engine_dir_override: engine_dir_override.map(PathBuf::from),
        repo_root_override: Some(config_store.resolve_repo_root()),
        ..EnginePlanOptions::default()
    };
    let state_dir = config_store.state_dir().to_path_buf();
    let recovery_state_dir = state_dir.clone();
    switch_engine_atomic_with_recovery(
        config_store,
        model_tag,
        slots_override,
        catalog,
        &opts,
        move |plan| {
            let sd = state_dir.clone();
            async move {
                stop_engine_stack();
                tokio::time::sleep(Duration::from_millis(800)).await;
                start_engine_stack(&sd, &plan.engine_dir, &plan).await
            }
        },
        Some(move |prior_plan: EngineRuntimePlan| {
            let sd = recovery_state_dir.clone();
            async move {
                stop_engine_stack();
                tokio::time::sleep(Duration::from_millis(400)).await;
                start_engine_stack(&sd, &prior_plan.engine_dir, &prior_plan).await
            }
        }),
    )
    .await
}

/// Builds a non-destructive (`dry_run = true`) plan for restarting the previously active stack
/// after `engine-config.json` has been restored from `.bak`.
fn build_prior_recovery_plan(
    prev_cfg: &OfloConfig,
    restored_config_path: &Path,
    catalog: &OllamaCatalogService,
    opts: &EnginePlanOptions,
) -> Option<EngineRuntimePlan> {
    let restored_val: Option<Value> = fs::read_to_string(restored_config_path)
        .ok()
        .and_then(|raw| serde_json::from_str(resilience::strip_utf8_bom(&raw)).ok());
    let restored_tag = restored_val
        .as_ref()
        .and_then(|v| v.get("modelTag").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| {
            let t = prev_cfg.active_model.tag.trim();
            (!t.is_empty()).then(|| t.to_string())
        })?;

    let mut dry_opts = opts.clone();
    dry_opts.dry_run = true;
    let slots_hint = restored_val
        .as_ref()
        .and_then(|v| v.get("nParallel").and_then(Value::as_i64))
        .map(|n| n as i32)
        .or_else(|| {
            (prev_cfg.slots.resolved_count > 0).then_some(prev_cfg.slots.resolved_count)
        });
    let mut prior_plan =
        build_engine_plan_with_options(prev_cfg, &restored_tag, slots_hint, catalog, &dry_opts)
            .ok()?;
    if let Some(val) = restored_val {
        prior_plan.engine_config = val;
    }
    Some(prior_plan)
}

/// Testable core of `switch_engine_atomic` accepting an injected async stack starter closure
/// so rollback & backup recovery can be verified deterministically without touching live GPU processes.
pub async fn switch_engine_atomic_with_starter<F, Fut>(
    config_store: &OfloConfigStore,
    model_tag: &str,
    slots_override: Option<i32>,
    catalog: &OllamaCatalogService,
    opts: &EnginePlanOptions,
    starter: F,
) -> Result<SwitchEngineOutcome, String>
where
    F: FnOnce(EngineRuntimePlan) -> Fut,
    Fut: Future<Output = Result<EngineStackStartResult, String>>,
{
    switch_engine_atomic_with_recovery(
        config_store,
        model_tag,
        slots_override,
        catalog,
        opts,
        starter,
        None::<fn(EngineRuntimePlan) -> std::future::Ready<Result<EngineStackStartResult, String>>>,
    )
    .await
}

/// Core atomic switch supporting an optional rollback recovery starter that restarts the prior
/// engine stack after restoring `engine-config.json` from `.bak`.
pub async fn switch_engine_atomic_with_recovery<F, Fut, R, RFut>(
    config_store: &OfloConfigStore,
    model_tag: &str,
    slots_override: Option<i32>,
    catalog: &OllamaCatalogService,
    opts: &EnginePlanOptions,
    starter: F,
    recover_prior: Option<R>,
) -> Result<SwitchEngineOutcome, String>
where
    F: FnOnce(EngineRuntimePlan) -> Fut,
    Fut: Future<Output = Result<EngineStackStartResult, String>>,
    R: FnOnce(EngineRuntimePlan) -> RFut,
    RFut: Future<Output = Result<EngineStackStartResult, String>>,
{
    let prev_cfg = config_store.load();
    let mut live_opts = opts.clone();
    live_opts.dry_run = false;

    let plan = build_engine_plan_with_options(
        &prev_cfg,
        model_tag,
        slots_override,
        catalog,
        &live_opts,
    )?;

    match starter(plan.clone()).await {
        Ok(stack) => {
            let mut next_cfg = prev_cfg;
            next_cfg.active_model = ActiveModelSelection {
                tag: plan.model_tag.clone(),
                digest: plan.digest.clone(),
                family: plan.family.clone(),
                param_size: plan.param_size.clone(),
                quant: plan.quant.clone(),
                size_bytes: plan.size_bytes,
                native_context_length: plan.native_context_length,
                gguf_paths: plan.gguf_paths.clone(),
                capabilities: plan.capabilities.clone(),
                engine_mode: plan.engine_mode.clone(),
                gguf: plan.gguf_header.clone(),
            };
            next_cfg.slots = plan.slot_plan.clone();
            if !plan.model_tag.trim().is_empty() {
                next_cfg.training.base_model_tag = plan.model_tag.clone();
                next_cfg.training.base_model_digest = plan.digest.clone();
            }
            let _ = config_store.save(next_cfg, true);

            Ok(SwitchEngineOutcome {
                ok: true,
                rolled_back: false,
                message: format!(
                    "Switched engine to {} ({} slots @ {}k).",
                    plan.model_tag,
                    plan.slot_plan.resolved_count,
                    plan.slot_plan.kv_per_slot_tokens / 1024
                ),
                plan,
                stack: Some(stack),
                error_detail: None,
            })
        }
        Err(err) => {
            let restored = restore_engine_config_backup(&plan.engine_config_path).unwrap_or(false);
            let mut recovered_stack: Option<EngineStackStartResult> = None;
            let mut recovery_note = String::new();

            if restored {
                if let Some(recover_fn) = recover_prior {
                    if let Some(prior_plan) = build_prior_recovery_plan(
                        &prev_cfg,
                        &plan.engine_config_path,
                        catalog,
                        opts,
                    ) {
                        match recover_fn(prior_plan).await {
                            Ok(stack) => {
                                recovery_note = format!(
                                    " and restarted prior stack ({}).",
                                    stack.message
                                );
                                recovered_stack = Some(stack);
                            }
                            Err(rec_err) => {
                                recovery_note = format!(
                                    "; prior stack restart failed ({rec_err})."
                                );
                            }
                        }
                    }
                }
            }

            let message = if restored {
                if recovery_note.is_empty() {
                    format!("Engine switch failed ({err}); restored engine-config.json from .bak.")
                } else {
                    format!(
                        "Engine switch failed ({err}); restored engine-config.json from .bak{recovery_note}"
                    )
                }
            } else {
                format!("Engine switch failed ({err}); no prior .bak backup existed.")
            };

            Ok(SwitchEngineOutcome {
                ok: false,
                rolled_back: restored,
                message,
                plan,
                stack: recovered_stack,
                error_detail: Some(err),
            })
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RpcPoolReconfigureOutcome {
    pub ok: bool,
    pub rolled_back: bool,
    pub rpc_endpoints: Vec<String>,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_detail: Option<String>,
}

/// Options for atomic `llama-server`-only RPC pool reconfiguration.
#[derive(Debug, Clone)]
pub struct RpcPoolReconfigureOptions {
    pub device_order: Vec<String>,
    pub rpc_endpoints: Vec<String>,
    pub tensor_split: Option<Vec<f64>>,
    pub strata_plan: Option<crate::strata::StrataTopologyPlan>,
    pub load_timeout: Duration,
    pub hold_timeout_ms: u64,
    pub router_reconfiguring_url: Option<String>,
}

impl Default for RpcPoolReconfigureOptions {
    fn default() -> Self {
        Self {
            device_order: Vec::new(),
            rpc_endpoints: Vec::new(),
            tensor_split: None,
            strata_plan: None,
            load_timeout: Duration::from_secs(60),
            hold_timeout_ms: 45_000,
            router_reconfiguring_url: None,
        }
    }
}

fn resolve_reconfiguring_endpoint(raw_url: &str) -> String {
    let trimmed = raw_url.trim().trim_end_matches('/');
    if let Some(prefix) = trimmed.strip_suffix("/internal/cluster/backends") {
        format!("{prefix}/internal/cluster/reconfiguring")
    } else if trimmed.ends_with("/internal/cluster/reconfiguring") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/internal/cluster/reconfiguring")
    }
}

/// Atomically reconfigures ServerPC `llama-server` between Solo and `--rpc` pipeline pooling
/// WITHOUT killing `jstack-router` (`:11434`):
/// 1. Arms `jstack-router` hold queue via `POST /internal/cluster/reconfiguring` (validating HTTP 2xx).
/// 2. Updates `engine-config.json` with `.bak` backup (`deviceOrder`, `rpcEndpoints`, `splitMode`, `tensorSplit`).
/// 3. Restarts ONLY `llama-server` via PID-targeted `stop_llama_server_only` + `spawn_llama_server_configured`.
/// 4. Waits for `/health` up to `load_timeout` (fast-failing `<1s` if PID exits).
/// 5. On failure, restores `.bak` AND restarts `llama-server` on the restored config, always clearing `rpcReconfiguring = false`.
fn resolve_reconfigure_engine_config_path(state_dir: &Path, engine_dir: &Path) -> PathBuf {
    let in_engine = engine_dir.join("engine-config.json");
    if in_engine.is_file() {
        return in_engine;
    }
    state_dir.join("engine-config.json")
}

fn resolve_reconfigure_model_path(engine_dir: &Path, cfg_val: &Value) -> Result<String, String> {
    let desired_digest = cfg_val
        .get("modelDigest")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .trim_start_matches("sha256:")
        .to_ascii_lowercase();

    // 1. Prefer staged active-shards.manifest.json ONLY when its digest matches modelDigest
    // (or when modelDigest is empty), so switching models never reloads stale prior-model shards.
    let manifest_path = engine_dir.join("active-shards.manifest.json");
    if let Ok(raw) = fs::read_to_string(&manifest_path) {
        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
            let manifest_digest = v
                .get("digest")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .trim_start_matches("sha256:")
                .to_ascii_lowercase();
            let digest_ok = desired_digest.is_empty()
                || (!manifest_digest.is_empty() && manifest_digest == desired_digest);
            if digest_ok {
                if let Some(p) = v
                    .get("modelPath")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && Path::new(s).is_file())
                {
                    return Ok(p.to_string());
                }
            }
        }
    }
    // 2. Stage/resolve cfg_val.modelShardPaths cleanly (handles both single-shard and multi-shard switches).
    if let Some(arr) = cfg_val.get("modelShardPaths").and_then(Value::as_array) {
        let shards: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if !shards.is_empty() {
            let missing: Vec<&str> = shards
                .iter()
                .map(String::as_str)
                .filter(|s| !Path::new(s).is_file())
                .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "engine-config.json modelShardPaths has {} missing shard(s): {}",
                    missing.len(),
                    missing.join(", ")
                ));
            }
        }
        if shards.len() >= 2 {
            let total_count = shards.len();
            let (first_shard, total_bytes, staged) = stage_shards_dir_atomic(engine_dir, &shards)?;
            if !desired_digest.is_empty() {
                let manifest = json!({
                    "digest": desired_digest,
                    "modelPath": first_shard,
                    "totalBytes": total_bytes,
                    "shardCount": total_count,
                    "shards": staged,
                    "version": cfg_val.get("modelTag").and_then(Value::as_str).unwrap_or("active"),
                    "updatedUtc": Utc::now().to_rfc3339(),
                });
                let _ = write_atomic(
                    &manifest_path,
                    &(serde_json::to_string_pretty(&manifest).unwrap_or_default() + "\n"),
                );
            }
            return Ok(first_shard);
        } else if let Some(first) = shards.first() {
            // Update active-shards.manifest.json so jstack-router immediately serves the switched model's digest/size.
            if !desired_digest.is_empty() {
                let total_bytes = fs::metadata(first).map(|m| m.len()).unwrap_or(0);
                let manifest = json!({
                    "digest": desired_digest,
                    "modelPath": first,
                    "totalBytes": total_bytes,
                    "shardCount": 1,
                    "version": cfg_val.get("modelTag").and_then(Value::as_str).unwrap_or("active"),
                    "updatedUtc": Utc::now().to_rfc3339(),
                });
                let _ = write_atomic(
                    &manifest_path,
                    &(serde_json::to_string_pretty(&manifest).unwrap_or_default() + "\n"),
                );
            }
            return Ok(first.clone());
        }
    }
    if let Some(p) = cfg_val
        .get("modelPath")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && Path::new(s).is_file())
    {
        return Ok(p.to_string());
    }
    if let Some(fb) = cfg_val
        .get("fallbackModelPath")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty() && Path::new(s).is_file())
    {
        return Ok(fb.to_string());
    }
    Err("engine-config.json missing valid modelPath / active-shards.manifest.json / fallbackModelPath".to_string())
}

/// Checks whether `engine_dir` already contains a complete, ABI-matched `b13642` CUDA+RPC
/// `llama.cpp` runtime (`llama-server.exe`, `ggml-rpc.dll`, `ggml-cpu*.dll`, `libomp.dll`,
/// and the `b13642` `ggml-cuda.dll`).
#[cfg(windows)]
fn is_complete_rpc_engine_dir(dir: &Path, require_libomp: bool) -> bool {
    let has_core = dir.join("llama-server.exe").is_file()
        && dir.join("ggml-rpc.dll").is_file()
        && dir.join("ggml-cuda.dll").is_file()
        && (!require_libomp || dir.join("libomp.dll").is_file());
    if !has_core {
        return false;
    }
    let has_cpu_dll = fs::read_dir(dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| {
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            name.starts_with("ggml-cpu") && name.ends_with(".dll")
        });
    if !has_cpu_dll {
        return false;
    }
    let cuda_len = fs::metadata(dir.join("ggml-cuda.dll"))
        .map(|m| m.len())
        .unwrap_or(0);
    cuda_len >= 10 * 1024 * 1024
}

#[cfg(windows)]
fn is_matched_b13642_rpc_engine_present(engine_dir: &Path) -> bool {
    is_complete_rpc_engine_dir(&engine_dir.join("strata"), false)
        || is_complete_rpc_engine_dir(&engine_dir.join("strata").join("bin"), false)
        || is_complete_rpc_engine_dir(engine_dir, true)
}

#[cfg(windows)]
async fn download_and_verify_zip(
    client: &reqwest::Client,
    url: &str,
    expected_sha256: &str,
    dst_path: &Path,
) -> Result<(), String> {
    use futures_util::StreamExt;
    use sha2::{Digest, Sha256};
    use std::io::Write;

    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("Failed downloading {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Download {url} returned HTTP {}", resp.status()));
    }
    let mut file = fs::File::create(dst_path)
        .map_err(|e| format!("Failed creating {}: {e}", dst_path.display()))?;
    let mut hasher = Sha256::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.map_err(|e| format!("Stream read error on {url}: {e}"))?;
        hasher.update(&chunk);
        file.write_all(&chunk)
            .map_err(|e| format!("Write error on {}: {e}", dst_path.display()))?;
    }
    file.flush().map_err(|e| e.to_string())?;
    let got_sha = hex::encode(hasher.finalize());
    if !got_sha.eq_ignore_ascii_case(expected_sha256.trim()) {
        let _ = fs::remove_file(dst_path);
        return Err(format!(
            "SHA-256 mismatch for {url}: expected {expected_sha256}, got {got_sha}"
        ));
    }
    Ok(())
}

#[cfg(windows)]
fn extract_zip_into_dir(zip_path: &Path, dst_dir: &Path) -> Result<(), String> {
    fs::create_dir_all(dst_dir).map_err(|e| e.to_string())?;
    let mut tar_cmd = Command::new("tar");
    tar_cmd
        .args([
            "-xf",
            &zip_path.to_string_lossy(),
            "-C",
            &dst_dir.to_string_lossy(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    hide_window(&mut tar_cmd);
    if let Ok(out) = tar_cmd.output() {
        if out.status.success() {
            return Ok(());
        }
    }
    let mut ps_cmd = Command::new("powershell");
    ps_cmd
        .args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            &format!(
                "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                zip_path.to_string_lossy().replace('\'', "''"),
                dst_dir.to_string_lossy().replace('\'', "''")
            ),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    hide_window(&mut ps_cmd);
    let out = ps_cmd
        .output()
        .map_err(|e| format!("Failed extracting {}: {e}", zip_path.display()))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "Failed extracting {}: {}",
            zip_path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ))
    }
}

/// Automatically installs the official SHA-256-verified `ggml-org/llama.cpp` `b13642` Win-CUDA-12.4
/// and `cudart` bundles into `engine_dir` whenever an RPC pool reload detects missing or mismatched
/// DLLs (e.g. Ollama's `ggml-cuda.dll` or missing `libomp.dll` / `ggml-cpu*.dll`).
async fn ensure_matched_b13642_rpc_engine_if_needed(
    state_dir: &Path,
    engine_dir: &Path,
    has_rpc: bool,
) -> Result<(), String> {
    if !has_rpc || cfg!(test) || env::var("OFLO_SKIP_ENGINE_AUTO_DOWNLOAD").is_ok() {
        return Ok(());
    }
    #[cfg(windows)]
    {
        if is_matched_b13642_rpc_engine_present(engine_dir) {
            let stamp = engine_dir.join("llama-b13642-matched.stamp");
            if !stamp.is_file() {
                let _ = fs::write(&stamp, "b13642\n");
            }
            return Ok(());
        }

        let tmp_dir = state_dir.join(format!("b13642-stage-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;
        let llama_zip = tmp_dir.join(crate::cluster::staging::PINNED_LLAMA_WIN_CUDA12_ASSET);
        let cudart_zip = tmp_dir.join(crate::cluster::staging::PINNED_CUDART_WIN_CUDA12_ASSET);

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(|e| format!("HTTP client init failed: {e}"))?;

        let dl_res = async {
            download_and_verify_zip(
                &client,
                crate::cluster::staging::PINNED_LLAMA_WIN_CUDA12_URL,
                crate::cluster::staging::PINNED_LLAMA_WIN_CUDA12_SHA256,
                &llama_zip,
            )
            .await?;
            download_and_verify_zip(
                &client,
                crate::cluster::staging::PINNED_CUDART_WIN_CUDA12_URL,
                crate::cluster::staging::PINNED_CUDART_WIN_CUDA12_SHA256,
                &cudart_zip,
            )
            .await?;
            let _ = stop_llama_server_only(state_dir);
            tokio::time::sleep(Duration::from_millis(500)).await;
            extract_zip_into_dir(&llama_zip, engine_dir)?;
            extract_zip_into_dir(&cudart_zip, engine_dir)?;
            let _ = fs::write(engine_dir.join("llama-b13642-matched.stamp"), "b13642\n");
            Ok::<(), String>(())
        }
        .await;
        let _ = fs::remove_dir_all(&tmp_dir);
        dl_res
    }
    #[cfg(not(windows))]
    {
        let _ = (state_dir, engine_dir);
        Ok(())
    }
}

/// Preflight check ensuring `llama-server` has its companion RPC, CPU, and OpenMP backend DLLs
/// co-located before attempting an RPC pool reload (preventing silent crashes or Windows DLL popups).
fn verify_rpc_engine_completeness(llama_exe: &Path, has_rpc: bool) -> Result<(), String> {
    if !has_rpc || is_oflo_engine_exe(llama_exe) {
        return Ok(());
    }
    #[cfg(windows)]
    {
        let Some(dir) = llama_exe.parent() else {
            return Ok(());
        };
        let mut missing = Vec::new();
        if !dir.join("ggml-rpc.dll").is_file() {
            missing.push("ggml-rpc.dll");
        }
        let has_cpu_dll = fs::read_dir(dir)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| {
                let name = e.file_name().to_string_lossy().to_ascii_lowercase();
                name.starts_with("ggml-cpu") && name.ends_with(".dll")
            });
        if !has_cpu_dll {
            missing.push("ggml-cpu-*.dll");
        }
        if !missing.is_empty() {
            return Err(format!(
                "Incomplete llama.cpp RPC engine in '{}' (missing {}). Re-install or sync matching llama.cpp CUDA+RPC build.",
                dir.display(),
                missing.join(", ")
            ));
        }
    }
    Ok(())
}

fn read_new_log_tail_since(log_path: &Path, start_offset: u64, max_lines: usize) -> String {
    let Ok(bytes) = fs::read(log_path) else {
        return String::new();
    };
    let slice = if (start_offset as usize) < bytes.len() {
        &bytes[start_offset as usize..]
    } else {
        &bytes[..]
    };
    let text = String::from_utf8_lossy(slice);
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join(" | ")
}

pub async fn is_jstack_router_alive(router_port: u16) -> bool {
    let url = format!("http://127.0.0.1:{router_port}/internal/cluster/pool-stats");
    match shared_health_http_client()
        .get(&url)
        .timeout(Duration::from_millis(300))
        .send()
        .await
    {
        Ok(r) => {
            let ok = r.status().is_success();
            let _ = r.bytes().await;
            ok
        }
        Err(_) => false,
    }
}

async fn is_jstack_router_healthy(router_port: u16) -> bool {
    is_jstack_router_alive(router_port).await
}

fn stop_ollama_if_squatting_router_port() {
    #[cfg(windows)]
    {
        for img in ["ollama.exe", "ollama app.exe"] {
            let mut cmd = Command::new("taskkill");
            cmd.args(["/F", "/T", "/IM", img])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            hide_window(&mut cmd);
            let _ = cmd.status();
        }
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("pkill").args(["-f", "ollama"]).status();
    }
}

pub async fn ensure_jstack_router_running_after_rpc_reload(
    state_dir: &Path,
    engine_dir: &Path,
    config_path: &Path,
    router_port: u16,
) {
    ensure_jstack_router_running_with_hold(state_dir, engine_dir, config_path, router_port, false, 0)
        .await;
}

async fn ensure_jstack_router_running_with_hold(
    state_dir: &Path,
    engine_dir: &Path,
    config_path: &Path,
    router_port: u16,
    start_reconfiguring: bool,
    hold_timeout_ms: u64,
) {
    if is_jstack_router_alive(router_port).await {
        return;
    }
    stop_ollama_if_squatting_router_port();
    let Some(router_bin) = resolve_binary("jstack-router", state_dir, engine_dir, None) else {
        return;
    };
    let router_log_path = state_dir.join("llama-router.log");
    let Ok(r_stdout) = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&router_log_path)
    else {
        return;
    };
    let Ok(r_stderr) = r_stdout.try_clone() else {
        return;
    };
    let mut r_cmd = Command::new(&router_bin);
    r_cmd
        .env("LOCAL_AIDE_ENGINE_CONFIG", config_path)
        .env("LOCAL_AIDE_ROUTER_HOST", DEFAULT_ROUTER_HOST)
        .stdin(Stdio::null())
        .stdout(Stdio::from(r_stdout))
        .stderr(Stdio::from(r_stderr));
    if start_reconfiguring {
        r_cmd.env("LOCAL_AIDE_START_RECONFIGURING", "1");
        if hold_timeout_ms > 0 {
            r_cmd.env("LOCAL_AIDE_RECONFIG_HOLD_TIMEOUT_MS", hold_timeout_ms.to_string());
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        r_cmd.creation_flags(0x0800_0000 | 0x0000_8000);
    }
    #[cfg(not(windows))]
    hide_window(&mut r_cmd);
    if let Ok(child) = r_cmd.spawn() {
        let _ = wait_for_health_or_exit(
            &format!("http://127.0.0.1:{router_port}/internal/cluster/pool-stats"),
            Some(child.id()),
            Duration::from_secs(5),
        )
        .await;
    }
}

pub async fn reconfigure_rpc_pool_atomic_with_options(
    state_dir: &Path,
    engine_dir: &Path,
    opts: &RpcPoolReconfigureOptions,
) -> Result<RpcPoolReconfigureOutcome, String> {
    let config_path = resolve_reconfigure_engine_config_path(state_dir, engine_dir);
    let config_path_for_restart = config_path.clone();
    let sd = state_dir.to_path_buf();
    let ed = engine_dir.to_path_buf();
    let router_url = opts
        .router_reconfiguring_url
        .as_deref()
        .map(resolve_reconfiguring_endpoint);
    let hold_timeout_ms = opts.hold_timeout_ms.clamp(5_000, 240_000);
    let load_timeout = opts.load_timeout.clamp(Duration::from_secs(15), Duration::from_secs(240));
    let strata_plan_for_apply = opts.strata_plan.clone();
    let ed_for_strata = engine_dir.to_path_buf();

    reconfigure_rpc_pool_atomic_with_hooks_v3(
        &config_path,
        &opts.device_order,
        &opts.rpc_endpoints,
        opts.tensor_split.as_deref(),
        strata_plan_for_apply.as_ref().map(|sp| (sp, ed_for_strata.as_path())),
        move |reconfiguring| {
            let url = router_url.clone();
            async move {
                if let Some(u) = url {
                    let _ = shared_health_http_client()
                        .post(&u)
                        .timeout(Duration::from_secs(2))
                        .json(&json!({
                            "rpcReconfiguring": reconfiguring,
                            "holdTimeoutMs": hold_timeout_ms
                        }))
                        .send()
                        .await;
                }
            }
        },
        move |cfg_val| {
            let sd = sd.clone();
            let ed = ed.clone();
            let cfg_file = config_path_for_restart.clone();
            async move {
                let model_path = resolve_reconfigure_model_path(&ed, &cfg_val)?;
                let engine_host = cfg_val
                    .get("engineHost")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(DEFAULT_ENGINE_HOST)
                    .to_string();
                let engine_port = cfg_val
                    .get("enginePort")
                    .and_then(Value::as_u64)
                    .map(|p| p as u16)
                    .unwrap_or(DEFAULT_ENGINE_PORT);
                let router_port = cfg_val
                    .get("routerPort")
                    .and_then(Value::as_u64)
                    .map(|p| p as u16)
                    .unwrap_or(DEFAULT_ROUTER_PORT);
                let has_rpc = cfg_val
                    .get("rpcEndpoints")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty());
                let (mut llama_exe, mut effective_cfg, stock_exe, engine_label) =
                    if let Some(v8_exe) = resolve_oflo_engine_exe(&ed) {
                        // Native v8 oflo-engine is self-contained (zero llama.cpp / ggml-rpc.dll
                        // dependencies) and auto-falls back to CPU AVX-512/AVX2 when no CUDA GPU exists.
                        (v8_exe.clone(), cfg_val.clone(), v8_exe, "oflo-engine")
                    } else {
                        ensure_matched_b13642_rpc_engine_if_needed(&sd, &ed, has_rpc).await?;
                        let preferred_exe = crate::strata::resolve_strata_or_standard_exe(&ed);
                        let stock = resolve_llama_server_exe(&ed);
                        if preferred_exe.is_file()
                            && verify_rpc_engine_completeness(&preferred_exe, has_rpc).is_ok()
                        {
                            (preferred_exe, cfg_val.clone(), stock, "llama-server")
                        } else if stock.is_file() {
                            (
                                stock.clone(),
                                sanitize_cfg_for_stock_b13642(&cfg_val),
                                stock,
                                "llama-server",
                            )
                        } else {
                            return Err(format!(
                                "oflo-engine not found (and no legacy fallback at {})",
                                preferred_exe.display()
                            ));
                        }
                    };
                verify_rpc_engine_completeness(&llama_exe, has_rpc)?;
                if !is_jstack_router_healthy(router_port).await {
                    // Release VRAM and :11434 if Ollama grabbed the port after an earlier solo fallback.
                    stop_ollama_if_squatting_router_port();
                }
                let _ = stop_verifyd_if_running(&sd, crate::cluster::models::DEFAULT_VERIFYD_PORT);
                let _ = stop_llama_server_only_on_port(&sd, engine_port);
                let log_path = sd.join("llama-server-prod.log");
                let probe_host = if engine_host == "0.0.0.0" || engine_host == "::" {
                    "127.0.0.1"
                } else {
                    engine_host.as_str()
                };

                // Allow 1 automatic stock b13642 fallback if engine/strata/ fails on startup (DLL/ABI).
                for attempt in 0..2u8 {
                    let log_start_offset = fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
                    let spawn_res = spawn_llama_server_configured(
                        &sd,
                        &llama_exe,
                        &effective_cfg,
                        &engine_host,
                        engine_port,
                        &model_path,
                    );
                    let pid = match spawn_res {
                        Ok(p) => p,
                        Err(e) => {
                            let can_fallback = attempt == 0
                                && llama_exe != stock_exe
                                && stock_exe.is_file()
                                && verify_rpc_engine_completeness(&stock_exe, has_rpc).is_ok();
                            if can_fallback {
                                llama_exe = stock_exe.clone();
                                effective_cfg = sanitize_cfg_for_stock_b13642(&cfg_val);
                                continue;
                            }
                            return Err(e);
                        }
                    };
                    ensure_jstack_router_running_with_hold(
                        &sd,
                        &ed,
                        &cfg_file,
                        router_port,
                        true,
                        hold_timeout_ms,
                    )
                    .await;
                    match wait_for_health_or_exit(
                        &format!("http://{probe_host}:{engine_port}/health"),
                        Some(pid),
                        load_timeout,
                    )
                    .await
                    {
                        Ok(true) => {
                            let warmup_model = effective_cfg
                                .get("modelTag")
                                .and_then(Value::as_str)
                                .unwrap_or("default");
                            let api_key = effective_cfg.get("apiKey").and_then(Value::as_str);
                            spawn_post_health_warmup(probe_host, engine_port, warmup_model, api_key);
                            return Ok(());
                        }
                        Ok(false) => {
                            kill_pid_best_effort(pid);
                            let tail = read_new_log_tail_since(&log_path, log_start_offset, 20);
                            if is_cuda_oom_log_tail(&tail) {
                                let step = persist_oom_backoff_from_cfg(&sd, &effective_cfg);
                                return Err(format!(
                                    "[OOM_BACKOFF_STEP={step}] llama-server (PID {pid}) hit CUDA OOM / timeout after {}s [log: {tail}]",
                                    load_timeout.as_secs()
                                ));
                            }
                            if tail.is_empty() {
                                return Err(format!(
                                    "llama-server (PID {pid}) timed out waiting for /health after {}s during RPC pool reconfigure",
                                    load_timeout.as_secs()
                                ));
                            }
                            return Err(format!(
                                "llama-server (PID {pid}) timed out after {}s during RPC pool reconfigure [log: {tail}]",
                                load_timeout.as_secs()
                            ));
                        }
                        Err(e) => {
                            kill_pid_best_effort(pid);
                            let tail = read_new_log_tail_since(&log_path, log_start_offset, 20);
                            if is_cuda_oom_log_tail(&tail) {
                                let step = persist_oom_backoff_from_cfg(&sd, &effective_cfg);
                                return Err(format!(
                                    "[OOM_BACKOFF_STEP={step}] llama-server hit CUDA OOM during RPC pool reconfigure: {e} [log: {tail}]"
                                ));
                            }
                            let can_fallback = attempt == 0
                                && llama_exe != stock_exe
                                && stock_exe.is_file()
                                && verify_rpc_engine_completeness(&stock_exe, has_rpc).is_ok();
                            if can_fallback {
                                llama_exe = stock_exe.clone();
                                effective_cfg = sanitize_cfg_for_stock_b13642(&cfg_val);
                                continue;
                            }
                            if tail.is_empty() {
                                return Err(format!(
                                    "{engine_label} failed during RPC pool reconfigure (no new log output): {e}"
                                ));
                            }
                            return Err(format!(
                                "{engine_label} failed during RPC pool reconfigure: {e} [log: {tail}]"
                            ));
                        }
                    }
                }
                Err("llama-server failed to start after stock fallback".to_string())
            }
        },
    )
    .await
}

/// Backward-compatible wrapper calling `reconfigure_rpc_pool_atomic_with_options`.
pub async fn reconfigure_rpc_pool_atomic(
    state_dir: &Path,
    engine_dir: &Path,
    rpc_endpoints: &[String],
    tensor_split: Option<&[f64]>,
    router_backends_url: Option<&str>,
) -> Result<RpcPoolReconfigureOutcome, String> {
    let mut device_order = Vec::new();
    if !rpc_endpoints.is_empty() {
        device_order.push("CUDA0".to_string());
        for i in 0..rpc_endpoints.len() {
            device_order.push(format!("RPC{i}"));
        }
    }
    let opts = RpcPoolReconfigureOptions {
        device_order,
        rpc_endpoints: rpc_endpoints.to_vec(),
        tensor_split: tensor_split.map(|s| s.to_vec()),
        strata_plan: None,
        load_timeout: Duration::from_secs(60),
        hold_timeout_ms: 45_000,
        router_reconfiguring_url: router_backends_url.map(str::to_string),
    };
    reconfigure_rpc_pool_atomic_with_options(state_dir, engine_dir, &opts).await
}

/// Testable core of `reconfigure_rpc_pool_atomic` with injectable router notification & engine restart hooks.
pub async fn reconfigure_rpc_pool_atomic_with_hooks<N, NFut, S, SFut>(
    engine_config_path: &Path,
    rpc_endpoints: &[String],
    tensor_split: Option<&[f64]>,
    notify_router: N,
    restart_engine: S,
) -> Result<RpcPoolReconfigureOutcome, String>
where
    N: FnMut(bool) -> NFut,
    NFut: Future<Output = ()>,
    S: FnMut(Value) -> SFut,
    SFut: Future<Output = Result<(), String>>,
{
    let mut device_order = Vec::new();
    if !rpc_endpoints.is_empty() {
        device_order.push("CUDA0".to_string());
        for i in 0..rpc_endpoints.len() {
            device_order.push(format!("RPC{i}"));
        }
    }
    reconfigure_rpc_pool_atomic_with_hooks_v2(
        engine_config_path,
        &device_order,
        rpc_endpoints,
        tensor_split,
        notify_router,
        restart_engine,
    )
    .await
}

/// Extended testable core supporting explicit `--device` ordering and `.bak` restart-on-rollback.
pub async fn reconfigure_rpc_pool_atomic_with_hooks_v2<N, NFut, S, SFut>(
    engine_config_path: &Path,
    device_order: &[String],
    rpc_endpoints: &[String],
    tensor_split: Option<&[f64]>,
    notify_router: N,
    restart_engine: S,
) -> Result<RpcPoolReconfigureOutcome, String>
where
    N: FnMut(bool) -> NFut,
    NFut: Future<Output = ()>,
    S: FnMut(Value) -> SFut,
    SFut: Future<Output = Result<(), String>>,
{
    reconfigure_rpc_pool_atomic_with_hooks_v3(
        engine_config_path,
        device_order,
        rpc_endpoints,
        tensor_split,
        None,
        notify_router,
        restart_engine,
    )
    .await
}

/// Unified 2-stage RPC + Strata atomic reconfiguration core: pools Server + peer GPUs via `--rpc`
/// AND layers `StrataTopologyPlan` MoE/FFN RAM+NVMe offloading on top without dropping Strata flags.
pub async fn reconfigure_rpc_pool_atomic_with_hooks_v3<N, NFut, S, SFut>(
    engine_config_path: &Path,
    device_order: &[String],
    rpc_endpoints: &[String],
    tensor_split: Option<&[f64]>,
    strata_plan_and_engine_dir: Option<(&crate::strata::StrataTopologyPlan, &Path)>,
    mut notify_router: N,
    mut restart_engine: S,
) -> Result<RpcPoolReconfigureOutcome, String>
where
    N: FnMut(bool) -> NFut,
    NFut: Future<Output = ()>,
    S: FnMut(Value) -> SFut,
    SFut: Future<Output = Result<(), String>>,
{
    let raw = fs::read_to_string(engine_config_path)
        .map_err(|e| format!("Failed reading {}: {e}", engine_config_path.display()))?;
    let mut next_cfg: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid engine-config.json: {e}"))?;

    if let Some((plan, ed)) = strata_plan_and_engine_dir {
        if let Ok(resolved_model_path) = resolve_reconfigure_model_path(ed, &next_cfg) {
            crate::strata::apply_plan_to_engine_config(plan, &resolved_model_path, &mut next_cfg);
        }
    }

    let obj = next_cfg
        .as_object_mut()
        .ok_or_else(|| "engine-config.json root must be a JSON object".to_string())?;

    let cleaned: Vec<String> = rpc_endpoints
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.is_empty() {
        obj.remove("deviceOrder");
        obj.remove("rpcEndpoints");
        obj.remove("splitMode");
        obj.remove("tensorSplit");
        if let Some(prev_ngl) = obj.remove("preRpcGpuLayers") {
            obj.insert("gpuLayers".to_string(), prev_ngl);
        }
    } else {
        if !obj.contains_key("preRpcGpuLayers") {
            if let Some(cur_ngl) = obj.get("gpuLayers").cloned() {
                obj.insert("preRpcGpuLayers".to_string(), cur_ngl);
            }
        }
        obj.insert("mode".to_string(), Value::String("llama-server".to_string()));
        if strata_plan_and_engine_dir.is_none() {
            obj.insert("gpuLayers".to_string(), json!(99));
        }
        let dev_cleaned: Vec<String> = device_order
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !dev_cleaned.is_empty() {
            obj.insert(
                "deviceOrder".to_string(),
                Value::Array(dev_cleaned.into_iter().map(Value::String).collect()),
            );
        } else {
            obj.remove("deviceOrder");
        }
        obj.insert(
            "rpcEndpoints".to_string(),
            Value::Array(cleaned.iter().cloned().map(Value::String).collect()),
        );
        obj.insert("splitMode".to_string(), Value::String("layer".to_string()));
        // Preserve Strata's physics-solved MoE/FFN tensorSplit (e.g. [0.90, 0.10] matching -ncmoe)
        // instead of clobbering it with naive proportional VRAM weights that would OOM the RPC worker.
        let keep_strata_split = strata_plan_and_engine_dir
            .map(|(sp, _)| {
                !sp.tensor_split.is_empty()
                    && sp.tensor_split.len() == 1 + cleaned.len()
                    && !matches!(sp.offload, crate::strata::StrataOffloadDirective::FullGpu)
            })
            .unwrap_or(false);
        if keep_strata_split {
            if let Some((sp, _)) = strata_plan_and_engine_dir {
                obj.insert(
                    "tensorSplit".to_string(),
                    Value::Array(sp.tensor_split.iter().copied().map(|v| json!(v)).collect()),
                );
            }
        } else if let Some(ts) = tensor_split.filter(|s| !s.is_empty()) {
            obj.insert(
                "tensorSplit".to_string(),
                Value::Array(ts.iter().copied().map(|v| json!(v)).collect()),
            );
        } else {
            obj.remove("tensorSplit");
        }
    }

    notify_router(true).await;
    if let Err(e) = write_engine_config_with_backup(engine_config_path, &next_cfg) {
        notify_router(false).await;
        return Err(format!("Failed writing engine-config.json backup: {e}"));
    }

    match restart_engine(next_cfg).await {
        Ok(()) => {
            notify_router(false).await;
            Ok(RpcPoolReconfigureOutcome {
                ok: true,
                rolled_back: false,
                rpc_endpoints: cleaned.clone(),
                message: if cleaned.is_empty() {
                    "Reconfigured llama-server atomically to Solo mode.".to_string()
                } else {
                    format!(
                        "Reconfigured llama-server atomically with {} RPC endpoints.",
                        cleaned.len()
                    )
                },
                error_detail: None,
            })
        }
        Err(err) => {
            let restored = restore_engine_config_backup(engine_config_path).unwrap_or(false);
            let mut rollback_restart_note = String::new();
            if restored {
                if let Ok(restored_raw) = fs::read_to_string(engine_config_path) {
                    if let Ok(restored_cfg) = serde_json::from_str::<Value>(&restored_raw) {
                        if let Err(re_err) = restart_engine(restored_cfg).await {
                            rollback_restart_note = format!(" (rollback restart warning: {re_err})");
                        }
                    }
                }
            }
            notify_router(false).await;
            Ok(RpcPoolReconfigureOutcome {
                ok: false,
                rolled_back: restored,
                rpc_endpoints: Vec::new(),
                message: if restored {
                    format!("RPC pool reconfigure failed ({err}); restored prior engine-config.json and restarted fallback.{rollback_restart_note}")
                } else {
                    format!("RPC pool reconfigure failed ({err}); no .bak available.")
                },
                error_detail: Some(err),
            })
        }
    }
}

// ============================================================================
// Structured Rust Doctor Diagnostics
// ============================================================================

/// Runs structured JSON health diagnostics across:
/// `config`, `lan_policy`, `ollama_store`, `llama-server.exe`, `jstack-router.exe`,
/// `oflo-mcp.exe`, `jstack-fast.exe`, and `graphify`.
pub fn run_doctor(state_dir: &Path, config: &OfloConfig) -> DoctorReport {
    run_doctor_with_options(state_dir, config, None, None)
}

/// Configurable version of `run_doctor` supporting isolated `repo_root` and `engine_dir` overrides.
pub fn run_doctor_with_options(
    state_dir: &Path,
    config: &OfloConfig,
    repo_root_override: Option<&Path>,
    engine_dir_override: Option<&Path>,
) -> DoctorReport {
    let store = OfloConfigStore::new(state_dir, repo_root_override.map(PathBuf::from));
    let repo_root = repo_root_override
        .map(PathBuf::from)
        .unwrap_or_else(|| store.resolve_repo_root());
    let engine_dir = engine_dir_override
        .map(PathBuf::from)
        .unwrap_or_else(|| store.resolve_engine_dir());
    let mut checks = Vec::with_capacity(8);

    // 1. Config check
    let cfg_path = state_dir.join("oflo-config.json");
    let cfg_exists = cfg_path.is_file();
    checks.push(DoctorCheck {
        id: "config".to_string(),
        label: "Oflo Configuration".to_string(),
        status: if cfg_exists {
            DoctorStatus::Ok
        } else {
            DoctorStatus::Warn
        },
        path: Some(cfg_path.to_string_lossy().into_owned()),
        detail: if cfg_exists {
            format!(
                "Loaded schema v{} (rev {}, role={:?}, routing={}, model='{}', slots={}).",
                config.schema_version,
                config.config_version,
                config.role,
                config.routing.mode,
                if config.active_model.tag.is_empty() {
                    "unset"
                } else {
                    config.active_model.tag.as_str()
                },
                config.slots.resolved_count
            )
        } else {
            format!(
                "Using in-memory defaults (oflo-config.json not yet written; routing={}).",
                config.routing.mode
            )
        },
    });

    // 2. LAN Policy check
    let target_mode = resolve_engine_target_mode(config);
    let allow_ll = crate::config::allows_wired_link_local(config);
    let lan_ips = if allow_ll {
        lan_policy::get_local_cluster_ips(
            config.cluster.transport_mode,
            config.cluster.preferred_nic_name.as_deref(),
        )
    } else {
        lan_policy::get_local_lan_ips()
    };
    let (lan_status, lan_detail) = match target_mode {
        EngineTargetMode::ClientUnpaired => (
            DoctorStatus::Warn,
            "Client PC is not paired to an RFC1918 GPU Host yet (LAN-only policy active)."
                .to_string(),
        ),
        EngineTargetMode::RemotePaired => {
            if let Some(ref lh) = config.lan_host {
                let allow_ll = crate::config::allows_wired_link_local(config);
                let check = if allow_ll {
                    lan_policy::validate_cluster_peer_ip(&lh.ip, true)
                } else {
                    lan_policy::validate_manual_lan_ip(&lh.ip)
                };
                match check {
                    Ok(ip) => (
                        DoctorStatus::Ok,
                        format!(
                            "Paired to {} {} ({}:{} / :{}).",
                            if allow_ll && ip.starts_with("169.254.") { "Ethernet Direct Host" } else { "RFC1918 LAN Host" },
                            lh.host_name, ip, lh.router_port, lh.monitor_port
                        ),
                    ),
                    Err(e) => (DoctorStatus::Error, format!("Invalid paired LAN host: {e}")),
                }
            } else {
                (
                    DoctorStatus::Warn,
                    "RemotePaired mode without active lan_host binding.".to_string(),
                )
            }
        }
        EngineTargetMode::Local => (
            DoctorStatus::Ok,
            if allow_ll {
                format!(
                    "Strict LAN + Direct-Ethernet policy active (Tailscale 100.64.0.0/10 blocked; {} local LAN/wired link-local IP(s)).",
                    lan_ips.len()
                )
            } else {
                format!(
                    "Strict RFC1918 LAN policy active (Tailscale 100.64.0.0/10 blocked; {} local LAN IP(s)).",
                    lan_ips.len()
                )
            },
        ),
    };
    checks.push(DoctorCheck {
        id: "lan_policy".to_string(),
        label: "LAN Policy".to_string(),
        status: lan_status,
        path: None,
        detail: lan_detail,
    });

    // 3. Ollama store check
    let models_dir = resolve_models_dir_from_config(config);
    let manifests_ok = models_dir.join("manifests").is_dir() || models_dir.join("manifests-v2").is_dir();
    let blobs_ok = models_dir.join("blobs").is_dir();
    let (ollama_status, ollama_detail) = if manifests_ok && blobs_ok {
        (
            DoctorStatus::Ok,
            "Verified Ollama manifests/ and blobs/ store.".to_string(),
        )
    } else if config.role == OfloRole::Client {
        (
            DoctorStatus::Ok,
            "Not required on Client PC (uses paired LAN GPU Host).".to_string(),
        )
    } else if models_dir.is_dir() {
        (
            DoctorStatus::Warn,
            "Ollama directory exists, but manifests/ or blobs/ is empty/missing.".to_string(),
        )
    } else {
        (
            DoctorStatus::Warn,
            "Ollama models directory not found on disk.".to_string(),
        )
    };
    checks.push(DoctorCheck {
        id: "ollama_store".to_string(),
        label: "Ollama Store".to_string(),
        status: ollama_status,
        path: Some(models_dir.to_string_lossy().into_owned()),
        detail: ollama_detail,
    });

    // 4. llama-server.exe check
    let engine_cfg_exe = fs::read_to_string(engine_dir.join("engine-config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(s.trim_start_matches('\u{feff}')).ok())
        .and_then(|v| {
            v.get("engineExe")
                .and_then(Value::as_str)
                .map(PathBuf::from)
        })
        .filter(|p| p.is_file());
    let llama_exe = engine_cfg_exe.or_else(|| {
        let p = crate::strata::resolve_strata_or_standard_exe(&engine_dir);
        p.is_file().then_some(p)
    });
    checks.push(match llama_exe {
        Some(p) => DoctorCheck {
            id: "llama_server".to_string(),
            label: "llama-server.exe".to_string(),
            status: DoctorStatus::Ok,
            path: Some(p.to_string_lossy().into_owned()),
            detail: "Native llama-server binary ready for :11436 inference.".to_string(),
        },
        None => DoctorCheck {
            id: "llama_server".to_string(),
            label: "llama-server.exe".to_string(),
            status: if config.role == OfloRole::Client {
                DoctorStatus::Ok
            } else {
                DoctorStatus::Warn
            },
            path: None,
            detail: if config.role == OfloRole::Client {
                "Not required on Client PC.".to_string()
            } else {
                "llama-server.exe not detected in engine/, Ollama lib, or PATH.".to_string()
            },
        },
    });

    // 5. jstack-router.exe
    checks.push(check_rust_binary_doctor(
        "jstack_router",
        "jstack-router.exe",
        "jstack-router",
        state_dir,
        &engine_dir,
        Some(&repo_root),
        config.role == OfloRole::Client,
        "Native Rust :11434 slot router ready.",
    ));

    // 6. oflo-mcp.exe
    checks.push(check_rust_binary_doctor(
        "oflo_mcp",
        "oflo-mcp.exe",
        "oflo-mcp",
        state_dir,
        &engine_dir,
        Some(&repo_root),
        false,
        "Native Rust MCP server & engine controller ready.",
    ));

    // 7. jstack-fast.exe
    checks.push(check_rust_binary_doctor(
        "jstack_fast",
        "jstack-fast.exe",
        "jstack-fast",
        state_dir,
        &engine_dir,
        Some(&repo_root),
        false,
        "Native Rust zero-LLM hook & macro engine ready.",
    ));

    // 8. Graphify check (in-process Rust engine + optional graph.json / Python AST venv)
    let graph_json = repo_root.join("graphify-out").join("graph.json");
    let graphify_py = find_graphify_python(&repo_root);
    let (gf_status, gf_path, gf_detail) = if graph_json.is_file() {
        (
            DoctorStatus::Ok,
            Some(graph_json.to_string_lossy().into_owned()),
            "Graphify knowledge graph + in-process Rust graph_engine ready.".to_string(),
        )
    } else if let Some(py) = graphify_py {
        (
            DoctorStatus::Ok,
            Some(py.to_string_lossy().into_owned()),
            "Graphify Python AST indexer detected (in-process Rust graph_engine ready).".to_string(),
        )
    } else {
        (
            DoctorStatus::Warn,
            None,
            "In-process Rust graph_engine ready; Graphify Python venv/graph.json not yet built."
                .to_string(),
        )
    };
    checks.push(DoctorCheck {
        id: "graphify".to_string(),
        label: "Graphify".to_string(),
        status: gf_status,
        path: gf_path,
        detail: gf_detail,
    });

    let error_count = checks
        .iter()
        .filter(|c| c.status == DoctorStatus::Error)
        .count();
    let warn_count = checks
        .iter()
        .filter(|c| c.status == DoctorStatus::Warn)
        .count();
    let ok_count = checks
        .iter()
        .filter(|c| c.status == DoctorStatus::Ok)
        .count();

    let ok = error_count == 0;
    let summary = format!(
        "{ok_count}/{} checks healthy ({warn_count} warning(s), {error_count} error(s)).",
        checks.len()
    );

    DoctorReport {
        ok,
        summary,
        role: config.role,
        routing_mode: config.routing.mode,
        checked_utc: Utc::now(),
        checks,
    }
}

// ============================================================================
// Binary & Path Resolution Helpers
// ============================================================================

/// Canonical engine mode identifiers for native Oflo v8 execution.
pub const ENGINE_MODE_OFLO_ENGINE: &str = "oflo-engine";
pub const ENGINE_MODE_IN_PROCESS_V8: &str = "in-process-v8";
pub const ENGINE_MODE_OFLO_V8_BINARY: &str = "oflo-engine-v8";

/// Computes the effective `:11434` router bind host. In Host or Cluster Server modes
/// (`config.role == OfloRole::Host || config.cluster.enabled || is_cluster_server(config)`),
/// loopback-only overrides (`127.0.0.1`, `localhost`, `::1`) are promoted to `0.0.0.0` so LAN
/// and Direct-Ethernet peers can always connect.
pub fn effective_router_bind_host(config: &OfloConfig, configured_host: Option<&str>) -> String {
    let serve_lan_peers = matches!(config.role, OfloRole::Host)
        || config.cluster.enabled
        || crate::config::is_cluster_server(config);
    let raw = configured_host
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_ROUTER_HOST);
    if serve_lan_peers && matches!(raw, "127.0.0.1" | "localhost" | "::1") {
        DEFAULT_ROUTER_HOST.to_string()
    } else {
        raw.to_string()
    }
}

/// Resolves native clean-slate `oflo-engine[.exe]` when staged in `engine_dir`, `v8/`, `bin/`,
/// env override `OFLO_V8_ENGINE_EXE`, or `PATH`. Returns `None` when not yet staged so callers
/// fall back cleanly to `llama-server`.
pub fn resolve_oflo_engine_exe(engine_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_exe) = env::var("OFLO_V8_ENGINE_EXE") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let exe_name = if cfg!(windows) {
        "oflo-engine.exe"
    } else {
        "oflo-engine"
    };
    let mut candidates = Vec::with_capacity(8);
    if let Ok(cur_exe) = env::current_exe() {
        if let Some(exe_dir) = cur_exe.parent() {
            candidates.push(exe_dir.join(exe_name));
        }
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join("local-aide").join("bin").join(exe_name));
    }
    candidates.push(engine_dir.join("v8").join(exe_name));
    candidates.push(engine_dir.join(exe_name));
    candidates.push(engine_dir.join("bin").join(exe_name));
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join("local-aide").join("engine").join("v8").join(exe_name));
        candidates.push(home.join("local-aide").join("engine").join(exe_name));
    }
    for c in &candidates {
        if c.is_file() {
            return Some(c.clone());
        }
    }
    find_in_path(exe_name)
}

/// Default backend resolver (`prefer_v8 = DEFAULT_PREFER_V8_ENGINE = true`): returns
/// `(oflo-engine.exe, true)` when staged, otherwise falls back to `(resolve_llama_server_exe, false)`.
pub fn resolve_default_engine_exe(engine_dir: &Path) -> (PathBuf, bool) {
    resolve_preferred_engine_exe(engine_dir, DEFAULT_PREFER_V8_ENGINE)
}

/// Non-destructive backend resolver: returns `(oflo-engine.exe, true)` when `prefer_v8` is set
/// (default `true` via [`DEFAULT_PREFER_V8_ENGINE`]) and native `oflo-engine` is staged,
/// otherwise falls back to `(resolve_llama_server_exe, false)`.
pub fn resolve_preferred_engine_exe(engine_dir: &Path, prefer_v8: bool) -> (PathBuf, bool) {
    if prefer_v8 {
        if let Some(v8_exe) = resolve_oflo_engine_exe(engine_dir) {
            return (v8_exe, true);
        }
    }
    (resolve_llama_server_exe(engine_dir), false)
}

pub fn resolve_llama_server_exe(engine_dir: &Path) -> PathBuf {
    if let Ok(env_strata) = env::var("OFLO_STRATA_LLAMA_SERVER_EXE") {
        let p = PathBuf::from(env_strata.trim());
        if p.is_file() {
            return p;
        }
    }
    if let Ok(env_exe) = env::var("OFLO_LLAMA_SERVER_EXE") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return p;
        }
    }
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let mut candidates = vec![
        engine_dir.join("strata").join(exe_name),
        engine_dir.join(exe_name),
        engine_dir.join("bin").join(exe_name),
    ];
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join("local-aide").join("engine").join("strata").join(exe_name));
        candidates.push(home.join("local-aide").join("engine").join(exe_name));
        candidates.push(home.join("local-aide").join("llama-cpp").join(exe_name));
    }
    if let Some(local_app) = dirs::data_local_dir() {
        candidates.push(
            local_app
                .join("Programs")
                .join("Ollama")
                .join("lib")
                .join("ollama")
                .join(exe_name),
        );
    }
    for c in &candidates {
        if c.is_file() {
            return c.clone();
        }
    }
    if let Some(in_path) = find_in_path(exe_name) {
        return in_path;
    }
    PathBuf::from(exe_name)
}

/// Detects CUDA/VRAM out-of-memory signatures in `llama-server` startup logs.
pub fn is_cuda_oom_log_tail(log_tail: &str) -> bool {
    let lower = log_tail.to_ascii_lowercase();
    lower.contains("cudamalloc failed")
        || lower.contains("cuda error: out of memory")
        || lower.contains("out of memory")
        || lower.contains("failed to allocate") && lower.contains("cuda")
        || lower.contains("not enough vram")
}

/// Strips Strata-only flags from an `engine-config.json` value so stock `llama-server b13642`
/// launches cleanly during automatic fallback.
pub fn sanitize_cfg_for_stock_b13642(cfg: &Value) -> Value {
    let mut next = cfg.clone();
    if let Some(obj) = next.as_object_mut() {
        obj.insert("useCudaMailbox".to_string(), json!(false));
        obj.insert("isStrataAcceleratedBinary".to_string(), json!(false));
        obj.remove("perDeviceMoeCacheMiB");
        obj.remove("dioQueueDepth");
        if let Some(Value::Array(args)) = obj.get("resolvedLlamaServerArgs").cloned() {
            let mut clean: Vec<Value> = Vec::with_capacity(args.len());
            let mut i = 0usize;
            while i < args.len() {
                let s = args[i].as_str().unwrap_or("");
                if s == "--strata-mailbox" {
                    i += 1;
                    continue;
                }
                if s == "--strata-dio-qd" {
                    i += 2;
                    continue;
                }
                if s == "--moe-cache-mib" && i + 1 < args.len() {
                    let val = args[i + 1].as_str().unwrap_or("");
                    let first = val.split(',').next().unwrap_or(val).trim();
                    clean.push(Value::String("--moe-cache-mib".to_string()));
                    clean.push(Value::String(first.to_string()));
                    i += 2;
                    continue;
                }
                clean.push(args[i].clone());
                i += 1;
            }
            obj.insert("resolvedLlamaServerArgs".to_string(), Value::Array(clean));
        }
    }
    next
}

fn persist_oom_backoff_from_cfg(state_dir: &Path, cfg: &Value) -> u32 {
    let model_key = cfg
        .get("modelDigest")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .or_else(|| cfg.get("modelTag").and_then(Value::as_str))
        .unwrap_or("unknown");
    let topo_key = cfg
        .get("topologyFingerprint")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("default");
    let mh = crate::strata::calibration::fnv1a_hash_str(model_key.trim());
    let th = crate::strata::calibration::fnv1a_hash_str(topo_key.trim());
    let mut store = crate::strata::StrataCalibrationStore::load(state_dir);
    let step = store.record_oom_backoff(mh, th, None, None);
    let _ = store.save(state_dir);
    step
}

/// Resolves RPC worker executable (`oflo-rpc`, `ggml-rpc-server`, or `rpc-server`) for
/// Backbone workers, preferring native `oflo-rpc` when staged before `strata/` and standard bins.
pub fn resolve_rpc_server_exe(engine_dir: &Path) -> PathBuf {
    if let Ok(env_exe) = env::var("OFLO_RPC_SERVER_EXE") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return p;
        }
    }
    let names: [&str; 3] = if cfg!(windows) {
        ["oflo-rpc.exe", "ggml-rpc-server.exe", "rpc-server.exe"]
    } else {
        ["oflo-rpc", "ggml-rpc-server", "rpc-server"]
    };
    let mut search_dirs = vec![
        engine_dir.join("v8"),
        engine_dir.join("strata"),
        engine_dir.join("strata").join("bin"),
        engine_dir.join("bin"),
        engine_dir.to_path_buf(),
    ];
    if let Ok(cur_exe) = env::current_exe() {
        if let Some(exe_dir) = cur_exe.parent() {
            search_dirs.push(exe_dir.to_path_buf());
        }
    }
    if let Some(home) = dirs::home_dir() {
        search_dirs.push(home.join("local-aide").join("bin"));
    }
    for dir in &search_dirs {
        for exe_name in names {
            let c = dir.join(exe_name);
            if c.is_file() {
                return c;
            }
        }
    }
    for exe_name in names {
        if let Some(in_path) = find_in_path(exe_name) {
            return in_path;
        }
    }
    PathBuf::from(names[1])
}

/// Resolves first-class loopback `oflo-verifyd` sidecar executable.
pub fn resolve_verifyd_exe(
    state_dir: &Path,
    engine_dir: &Path,
    repo_root: Option<&Path>,
) -> Option<PathBuf> {
    if let Ok(env_exe) = env::var("OFLO_VERIFYD_BIN") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    resolve_binary("oflo-verifyd", state_dir, engine_dir, repo_root)
}

pub fn resolve_binary(
    base_name: &str,
    state_dir: &Path,
    engine_dir: &Path,
    repo_root: Option<&Path>,
) -> Option<PathBuf> {
    let env_key = match base_name {
        "jstack-router" => Some("JSTACK_ROUTER_BIN"),
        "oflo-mcp" => Some("OFLO_MCP_BIN"),
        "jstack-fast" => Some("JSTACK_FAST_BIN"),
        _ => None,
    };
    if let Some(k) = env_key {
        if let Ok(val) = env::var(k) {
            let p = PathBuf::from(val.trim());
            if p.is_file() {
                return Some(p);
            }
        }
    }

    let bin_name = if cfg!(windows) {
        format!("{base_name}.exe")
    } else {
        base_name.to_string()
    };

    let mut candidates = Vec::new();
    if let Some(parent) = state_dir.parent() {
        candidates.push(parent.join("bin").join(&bin_name));
    }
    candidates.push(engine_dir.join(&bin_name));
    if let Some(root) = repo_root {
        candidates.push(root.join("rust").join("bin").join(&bin_name));
        candidates.push(
            root.join("rust")
                .join("target")
                .join("release")
                .join(&bin_name),
        );
        candidates.push(
            root.join("rust")
                .join("target")
                .join("debug")
                .join(&bin_name),
        );
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(&bin_name));
        }
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push(home.join("local-aide").join("bin").join(&bin_name));
    }

    candidates
        .into_iter()
        .find(|p| p.is_file())
        .or_else(|| find_in_path(&bin_name))
}

#[allow(clippy::too_many_arguments)]
fn check_rust_binary_doctor(
    id: &str,
    label: &str,
    base_name: &str,
    state_dir: &Path,
    engine_dir: &Path,
    repo_root: Option<&Path>,
    optional_for_role: bool,
    ok_detail: &str,
) -> DoctorCheck {
    match resolve_binary(base_name, state_dir, engine_dir, repo_root) {
        Some(p) => DoctorCheck {
            id: id.to_string(),
            label: label.to_string(),
            status: DoctorStatus::Ok,
            path: Some(p.to_string_lossy().into_owned()),
            detail: ok_detail.to_string(),
        },
        None => DoctorCheck {
            id: id.to_string(),
            label: label.to_string(),
            status: if optional_for_role {
                DoctorStatus::Ok
            } else {
                DoctorStatus::Warn
            },
            path: None,
            detail: if optional_for_role {
                format!("{label} not required on Client PC.")
            } else {
                format!("{label} not found in ~/local-aide/bin, rust/bin, or PATH.")
            },
        },
    }
}

fn resolve_default_engine_dir(repo_root_override: Option<&Path>) -> PathBuf {
    if let Ok(env_dir) = env::var("OFLO_ENGINE_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if !env_dir.trim().is_empty() {
            return p;
        }
    }
    let user_engine = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("local-aide")
        .join("engine");
    if user_engine.is_dir() {
        return user_engine;
    }
    if let Some(rr) = repo_root_override {
        return rr.join("local-aide").join("engine");
    }
    user_engine
}

fn resolve_models_dir_from_config(cfg: &OfloConfig) -> PathBuf {
    if !cfg.ollama_models_dir.trim().is_empty() {
        return PathBuf::from(cfg.ollama_models_dir.trim());
    }
    if let Ok(env_dir) = env::var("OLLAMA_MODELS") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".ollama")
        .join("models")
}

fn find_graphify_python(repo_root: &Path) -> Option<PathBuf> {
    crate::python_env::resolve_graphify_python(repo_root, None).map(|(p, _)| p)
}

fn find_in_path(exe_name: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(exe_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn kill_pid_best_effort(pid: u32) {
    if pid == 0 {
        return;
    }
    #[cfg(windows)]
    {
        let mut cmd = Command::new("taskkill");
        cmd.args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        hide_window(&mut cmd);
        let _ = cmd.status();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill")
            .args(["-9", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

#[cfg(windows)]
fn hide_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn hide_window(_cmd: &mut Command) {}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod cluster_engine_tests;
