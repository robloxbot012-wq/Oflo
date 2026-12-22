use crate::zero_llm::{hide_window, write_file_atomic};
use chrono::Utc;
use oflo_core::{
    gguf, slots, ActiveModelSelection, GgufHeaderInfo, ModelCapabilityFlags, OfloConfigStore,
    OllamaCatalogService, SlotAllocationMode, SlotConfig,
};
use serde_json::{json, Map, Value};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct SwitchEngineOptions {
    pub model_tag: String,
    pub slot_mode: SlotAllocationMode,
    pub manual_slots: i32,
    pub kv_cache_type: String,
    pub dry_run: bool,
    pub engine_dir_override: Option<PathBuf>,
    pub models_dir_override: Option<PathBuf>,
    pub vram_mb_override: Option<i64>,
}

#[derive(Debug, Clone)]
pub struct SwitchEnginePlan {
    pub model_tag: String,
    pub digest: String,
    pub family: String,
    pub param_size: String,
    pub quant: String,
    pub size_bytes: i64,
    pub native_context_length: i32,
    pub gguf_paths: Vec<String>,
    pub gguf_header: Option<GgufHeaderInfo>,
    pub capabilities: ModelCapabilityFlags,
    pub slot_plan: SlotConfig,
    pub engine_config: Value,
    pub engine_config_path: PathBuf,
    pub engine_dir: PathBuf,
    pub engine_exe: PathBuf,
    pub router_exe: Option<PathBuf>,
    pub llama_server_args: Vec<String>,
}

pub fn parse_switch_engine_args(args: &[String]) -> Result<SwitchEngineOptions, String> {
    let mut model_tag = String::new();
    let mut slot_mode = SlotAllocationMode::Auto;
    let mut manual_slots = 4i32;
    let mut kv_cache_type = "q8_0".to_string();
    let mut dry_run = false;
    let mut engine_dir_override = None;
    let mut models_dir_override = None;
    let mut vram_mb_override = None;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--model" | "-m" => {
                i += 1;
                if i < args.len() {
                    model_tag = args[i].trim().to_string();
                }
            }
            "--slots" | "-s" => {
                i += 1;
                if i < args.len() {
                    let raw = args[i].trim().to_ascii_lowercase();
                    if raw == "auto" {
                        slot_mode = SlotAllocationMode::Auto;
                    } else if let Ok(n) = raw.parse::<i32>() {
                        if !(1..=8).contains(&n) {
                            return Err(format!("--slots must be 'auto' or 1..8, got '{raw}'"));
                        }
                        slot_mode = SlotAllocationMode::Manual;
                        manual_slots = n;
                    } else {
                        return Err(format!("--slots must be 'auto' or 1..8, got '{raw}'"));
                    }
                }
            }
            "--kv" => {
                i += 1;
                if i < args.len() {
                    kv_cache_type = args[i].trim().to_ascii_lowercase();
                }
            }
            "--dry-run" => {
                dry_run = true;
            }
            "--engine-dir" => {
                i += 1;
                if i < args.len() {
                    engine_dir_override = Some(PathBuf::from(args[i].trim()));
                }
            }
            "--models-dir" => {
                i += 1;
                if i < args.len() {
                    models_dir_override = Some(PathBuf::from(args[i].trim()));
                }
            }
            "--vram-mb" => {
                i += 1;
                if i < args.len() {
                    vram_mb_override = args[i].trim().parse::<i64>().ok();
                }
            }
            other if other.starts_with("--model=") => {
                model_tag = other["--model=".len()..].trim().to_string();
            }
            other if other.starts_with("--slots=") => {
                let raw = other["--slots=".len()..].trim().to_ascii_lowercase();
                if raw == "auto" {
                    slot_mode = SlotAllocationMode::Auto;
                } else if let Ok(n) = raw.parse::<i32>() {
                    if !(1..=8).contains(&n) {
                        return Err(format!("--slots must be 'auto' or 1..8, got '{raw}'"));
                    }
                    slot_mode = SlotAllocationMode::Manual;
                    manual_slots = n;
                } else {
                    return Err(format!("--slots must be 'auto' or 1..8, got '{raw}'"));
                }
            }
            other if !other.starts_with('-') && model_tag.is_empty() => {
                model_tag = other.trim().to_string();
            }
            _ => {}
        }
        i += 1;
    }

    if model_tag.is_empty() {
        return Err("Usage: oflo-mcp switch-engine --model <tag> [--slots <auto|1..8>] [--dry-run]".into());
    }

    Ok(SwitchEngineOptions {
        model_tag,
        slot_mode,
        manual_slots,
        kv_cache_type,
        dry_run,
        engine_dir_override,
        models_dir_override,
        vram_mb_override,
    })
}

pub fn build_switch_plan(
    store: Arc<OfloConfigStore>,
    opts: &SwitchEngineOptions,
) -> Result<SwitchEnginePlan, String> {
    let gpu_vram_mb = opts
        .vram_mb_override
        .unwrap_or_else(slots::probe_local_gpu_total_vram_mb);
    let free_ram_mb = slots::probe_free_system_ram_mb();
    let engine_dir = opts
        .engine_dir_override
        .clone()
        .unwrap_or_else(|| store.resolve_engine_dir());
    let engine_config_path = engine_dir.join("engine-config.json");
    let cfg = store.load();
    let models_dir = opts
        .models_dir_override
        .clone()
        .unwrap_or_else(|| store.resolve_default_ollama_models_dir(Some(&cfg)));

    let catalog = OllamaCatalogService::new(Arc::clone(&store));
    let (
        model_tag,
        digest,
        family,
        param_size,
        quant,
        size_bytes,
        gguf_paths,
        gguf_header,
        capabilities,
    ) = if let Some(desc) = catalog.find_by_tag(&opts.model_tag, gpu_vram_mb, Some(&models_dir)) {
        // Explicitly re-verify first GGUF header via oflo_core::gguf::read_gguf_header_from_path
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
    } else if Path::new(&opts.model_tag).is_file() {
        let p = Path::new(&opts.model_tag);
        let sz = fs::metadata(p).map(|m| m.len() as i64).unwrap_or(0);
        let parsed_gguf = gguf::read_gguf_header_from_path(p);
        let tag_name = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-gguf")
            .to_string();
        let caps = gguf::classify_model(&tag_name, parsed_gguf.as_ref(), true);
        let fam = parsed_gguf
            .as_ref()
            .map(|g| g.architecture.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "gguf".into());
        let q = parsed_gguf
            .as_ref()
            .map(|g| g.quantization.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "GGUF".into());
        let pb = gguf::parse_param_billions_from_tag(&tag_name, sz, &q);
        let psize = if pb > 0.0 {
            format!("{pb:.1}B").replace(".0B", "B")
        } else {
            "unknown".into()
        };
        (
            tag_name,
            String::new(),
            fam,
            psize,
            q,
            sz,
            vec![p.to_string_lossy().into_owned()],
            parsed_gguf,
            caps,
        )
    } else {
        return Err(format!(
            "Model '{}' not found in Ollama catalog ({}) and is not a GGUF file path.",
            opts.model_tag,
            models_dir.display()
        ));
    };

    if gguf_paths.is_empty() {
        return Err(format!("No GGUF shard blobs found for model '{model_tag}'."));
    }

    let slot_plan = slots::calculate_slots(
        size_bytes,
        gguf_header.as_ref(),
        gpu_vram_mb,
        0,
        free_ram_mb,
        opts.slot_mode,
        opts.manual_slots,
        &opts.kv_cache_type,
    );
    let native_ctx = gguf_header
        .as_ref()
        .map(|g| g.context_length)
        .unwrap_or(32768);

    // Load existing engine-config.json if present so machine-specific paths/knobs are preserved
    let mut eng_obj: Map<String, Value> = fs::read_to_string(&engine_config_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(s.trim_start_matches('\u{feff}')).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    let engine_host = eng_obj
        .get("engineHost")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1")
        .to_string();
    let engine_port = eng_obj
        .get("enginePort")
        .and_then(Value::as_u64)
        .unwrap_or(11436) as u16;
    let router_port = eng_obj
        .get("routerPort")
        .and_then(Value::as_u64)
        .unwrap_or(11434) as u16;
    let engine_exe = eng_obj
        .get("engineExe")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| resolve_llama_server_exe(&engine_dir));
    let router_exe = resolve_jstack_router_exe(&store, &engine_dir);

    eng_obj.insert("mode".into(), json!("llama-server"));
    eng_obj.insert("modelTag".into(), json!(model_tag));
    eng_obj.insert("modelFamily".into(), json!(family));
    eng_obj.insert("modelParamSize".into(), json!(param_size));
    eng_obj.insert("modelQuant".into(), json!(quant));
    eng_obj.insert("modelDigest".into(), json!(digest.trim_start_matches("sha256:")));
    eng_obj.insert("modelShardPaths".into(), json!(gguf_paths));
    eng_obj.insert("engineHost".into(), json!(engine_host));
    eng_obj.insert("enginePort".into(), json!(engine_port));
    eng_obj.insert("routerHost".into(), json!("0.0.0.0"));
    eng_obj.insert("routerPort".into(), json!(router_port));
    eng_obj.insert("engineExe".into(), json!(engine_exe.to_string_lossy()));
    eng_obj.insert("nParallel".into(), json!(slot_plan.resolved_count));
    eng_obj.insert("ctxTotal".into(), json!(slot_plan.ctx_total_tokens));
    eng_obj.insert("kvUnified".into(), json!(capabilities.supports_unified_kv));
    eng_obj.insert(
        "kvUnifiedPerSlot".into(),
        json!(slot_plan.kv_per_slot_tokens),
    );
    eng_obj.insert("kvType".into(), json!(slot_plan.kv_cache_type));
    eng_obj.insert(
        "flashAttn".into(),
        json!(capabilities.supports_flash_attn),
    );
    eng_obj.insert(
        "specType".into(),
        json!(if capabilities.supports_draft_mtp {
            "draft-mtp"
        } else {
            "none"
        }),
    );
    eng_obj.insert(
        "ollamaModelsDir".into(),
        json!(models_dir.to_string_lossy()),
    );
    eng_obj.insert(
        "ollamaBlobsDir".into(),
        json!(models_dir.join("blobs").to_string_lossy()),
    );
    eng_obj.insert("routerImpl".into(), json!("rust"));

    let engine_config = Value::Object(eng_obj);
    let primary_model_path = if gguf_paths.len() == 1 {
        gguf_paths[0].clone()
    } else {
        engine_dir
            .join("active-shards")
            .join(format!("model-00001-of-{:05}.gguf", gguf_paths.len()))
            .to_string_lossy()
            .into_owned()
    };
    let llama_server_args =
        build_llama_server_args(&engine_config, &engine_host, engine_port, &primary_model_path);

    Ok(SwitchEnginePlan {
        model_tag,
        digest,
        family,
        param_size,
        quant,
        size_bytes,
        native_context_length: native_ctx,
        gguf_paths,
        gguf_header,
        capabilities,
        slot_plan,
        engine_config,
        engine_config_path,
        engine_dir,
        engine_exe,
        router_exe,
        llama_server_args,
    })
}

pub fn build_llama_server_args(
    cfg: &Value,
    host: &str,
    port: u16,
    model_path: &str,
) -> Vec<String> {
    let log_verbosity = cfg.get("logVerbosity").and_then(Value::as_i64).unwrap_or(1);
    let load_mode = cfg.get("loadMode").and_then(Value::as_str).unwrap_or("none");
    let n_parallel = cfg.get("nParallel").and_then(Value::as_i64).unwrap_or(4);
    let ctx_total = cfg.get("ctxTotal").and_then(Value::as_i64).unwrap_or(131072);
    let batch_size = cfg.get("batchSize").and_then(Value::as_i64).unwrap_or(2048);
    let ubatch_size = cfg.get("ubatchSize").and_then(Value::as_i64).unwrap_or(768);
    let flash_attn = cfg.get("flashAttn").and_then(Value::as_bool).unwrap_or(true);
    let kv_type = cfg.get("kvType").and_then(Value::as_str).unwrap_or("q8_0");
    let slot_sim = cfg
        .get("slotPromptSimilarity")
        .and_then(Value::as_f64)
        .unwrap_or(0.5);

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
        "99".into(),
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
        kv_type.to_string(),
        "--context-shift".into(),
        "--keep".into(),
        "4".into(),
        "--slot-prompt-similarity".into(),
        slot_sim.to_string(),
        "--slots".into(),
        "--metrics".into(),
    ];

    if cfg.get("contBatching").and_then(Value::as_bool).unwrap_or(true) {
        a.push("-cb".into());
    }
    if cfg.get("kvUnified").and_then(Value::as_bool).unwrap_or(true) {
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
    if let Some(tb) = cfg.get("threadsBatch").and_then(Value::as_i64).filter(|&n| n > 0) {
        a.push("-tb".into());
        a.push(tb.to_string());
    }
    if let Some(spec) = cfg.get("specType").and_then(Value::as_str) {
        if !spec.is_empty() && spec != "none" {
            a.push("--spec-type".into());
            a.push(spec.to_string());
            if let Some(dmax) = cfg
                .get("specDraftNMax")
                .or_else(|| cfg.get("specDraftMax"))
                .and_then(Value::as_i64)
                .filter(|&n| n > 0)
            {
                a.push("--spec-draft-n-max".into());
                a.push(dmax.to_string());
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
    a
}

fn stage_shards_atomic(plan: &SwitchEnginePlan) -> Result<String, String> {
    fs::create_dir_all(&plan.engine_dir).map_err(|e| e.to_string())?;
    let manifest_path = plan.engine_dir.join("active-shards.manifest.json");
    let clean_digest = plan.digest.trim_start_matches("sha256:").to_string();

    if plan.gguf_paths.len() == 1 {
        let p0 = &plan.gguf_paths[0];
        let sz = fs::metadata(p0).map(|m| m.len()).unwrap_or(0);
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
        write_file_atomic(
            &manifest_path,
            &(serde_json::to_string_pretty(&manifest).unwrap_or_default() + "\n"),
        )
        .map_err(|e| e.to_string())?;
        return Ok(p0.clone());
    }

    let tmp_dir = plan
        .engine_dir
        .join(format!("active-shards.tmp-{}", std::process::id()));
    let cur_dir = plan.engine_dir.join("active-shards");
    let prev_dir = plan.engine_dir.join("active-shards.prev");
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;

    let mut staged = Vec::new();
    let mut total_bytes = 0u64;
    let total_count = plan.gguf_paths.len();
    for (idx, src) in plan.gguf_paths.iter().enumerate() {
        let src_path = Path::new(src);
        let sz = fs::metadata(src_path)
            .map_err(|e| format!("Missing shard {src}: {e}"))?
            .len();
        let name = format!("model-{:05}-of-{:05}.gguf", idx + 1, total_count);
        let dst = tmp_dir.join(&name);
        if fs::hard_link(src_path, &dst).is_err() {
            fs::copy(src_path, &dst).map_err(|e| format!("Failed staging shard {src}: {e}"))?;
        }
        total_bytes += sz;
        staged.push(json!({ "name": name, "size": sz }));
    }

    let _ = fs::remove_dir_all(&prev_dir);
    if cur_dir.exists() {
        fs::rename(&cur_dir, &prev_dir).map_err(|e| e.to_string())?;
    }
    if let Err(e) = fs::rename(&tmp_dir, &cur_dir) {
        if prev_dir.exists() && !cur_dir.exists() {
            let _ = fs::rename(&prev_dir, &cur_dir);
        }
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!("Failed swapping active-shards: {e}"));
    }
    let _ = fs::remove_dir_all(&prev_dir);

    let first_shard = cur_dir
        .join(format!("model-00001-of-{total_count:05}.gguf"))
        .to_string_lossy()
        .into_owned();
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
    write_file_atomic(
        &manifest_path,
        &(serde_json::to_string_pretty(&manifest).unwrap_or_default() + "\n"),
    )
    .map_err(|e| e.to_string())?;
    Ok(first_shard)
}

fn resolve_llama_server_exe(engine_dir: &Path) -> PathBuf {
    if let Ok(env_exe) = env::var("OFLO_LLAMA_SERVER_EXE") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return p;
        }
    }
    let candidates = [
        engine_dir.join("llama-server.exe"),
        engine_dir.join("bin").join("llama-server.exe"),
    ];
    for c in &candidates {
        if c.is_file() {
            return c.clone();
        }
    }
    PathBuf::from("llama-server.exe")
}

fn resolve_jstack_router_exe(store: &OfloConfigStore, engine_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_bin) = env::var("JSTACK_ROUTER_BIN") {
        let p = PathBuf::from(env_bin.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let bin_name = if cfg!(windows) {
        "jstack-router.exe"
    } else {
        "jstack-router"
    };
    let mut candidates = vec![
        engine_dir.join(bin_name),
        store.resolve_repo_root().join("rust").join("bin").join(bin_name),
        store
            .resolve_repo_root()
            .join("rust")
            .join("target")
            .join("release")
            .join(bin_name),
        store
            .resolve_repo_root()
            .join("rust")
            .join("target")
            .join("debug")
            .join(bin_name),
    ];
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.insert(0, dir.join(bin_name));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

fn stop_existing_engine_processes() {
    #[cfg(windows)]
    {
        for img in ["jstack-router.exe", "llama-server.exe", "ollama.exe"] {
            let mut cmd = Command::new("taskkill");
            cmd.args(["/F", "/T", "/IM", img])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null());
            hide_window(&mut cmd);
            let _ = cmd.status();
        }
    }
}

async fn wait_for_health_url(url: &str, max_secs: u64) -> bool {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let deadline = Instant::now() + Duration::from_secs(max_secs);
    while Instant::now() < deadline {
        if let Ok(resp) = client.get(url).send().await {
            if resp.status().is_success() {
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
    false
}

pub async fn run_cli(args: &[String]) -> i32 {
    let opts = match parse_switch_engine_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let plan = match build_switch_plan(Arc::clone(&store), &opts) {
        Ok(p) => p,
        Err(e) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({ "ok": false, "error": e }))
                    .unwrap_or_default()
            );
            return 1;
        }
    };

    if opts.dry_run {
        let out = json!({
            "ok": true,
            "dryRun": true,
            "modelTag": plan.model_tag,
            "digest": plan.digest,
            "family": plan.family,
            "paramSize": plan.param_size,
            "quant": plan.quant,
            "sizeBytes": plan.size_bytes,
            "nativeContextLength": plan.native_context_length,
            "ggufPaths": plan.gguf_paths,
            "ggufHeader": plan.gguf_header,
            "capabilities": plan.capabilities,
            "slots": plan.slot_plan,
            "engineConfigPath": plan.engine_config_path,
            "engineConfig": plan.engine_config,
            "engineExe": plan.engine_exe,
            "routerExe": plan.router_exe,
            "llamaServerArgs": plan.llama_server_args,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
        return 0;
    }

    // Live switch path
    let staged_model_path = match stage_shards_atomic(&plan) {
        Ok(p) => p,
        Err(e) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({ "ok": false, "error": e }))
                    .unwrap_or_default()
            );
            return 1;
        }
    };

    // Persist OfloConfig + engine-config.json atomically
    let mut cfg = store.load();
    cfg.active_model = ActiveModelSelection {
        tag: plan.model_tag.clone(),
        digest: plan.digest.clone(),
        family: plan.family.clone(),
        param_size: plan.param_size.clone(),
        quant: plan.quant.clone(),
        size_bytes: plan.size_bytes,
        native_context_length: plan.native_context_length,
        gguf_paths: plan.gguf_paths.clone(),
        capabilities: plan.capabilities.clone(),
        engine_mode: "llama-server".into(),
        gguf: plan.gguf_header.clone(),
    };
    cfg.slots = plan.slot_plan.clone();
    let _ = store.save(cfg, true);

    if let Err(e) = write_file_atomic(
        &plan.engine_config_path,
        &(serde_json::to_string_pretty(&plan.engine_config).unwrap_or_default() + "\n"),
    ) {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({ "ok": false, "error": e.to_string() }))
                .unwrap_or_default()
        );
        return 1;
    }

    stop_existing_engine_processes();
    tokio::time::sleep(Duration::from_millis(800)).await;

    let engine_host = plan
        .engine_config
        .get("engineHost")
        .and_then(Value::as_str)
        .unwrap_or("127.0.0.1");
    let engine_port = plan
        .engine_config
        .get("enginePort")
        .and_then(Value::as_u64)
        .unwrap_or(11436) as u16;
    let router_port = plan
        .engine_config
        .get("routerPort")
        .and_then(Value::as_u64)
        .unwrap_or(11434) as u16;

    let ls_args =
        build_llama_server_args(&plan.engine_config, engine_host, engine_port, &staged_model_path);

    let mut ls_cmd = Command::new(&plan.engine_exe);
    ls_cmd
        .args(&ls_args)
        .env("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(lib_dir) = plan.engine_exe.parent() {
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
            ls_cmd.env(
                "PATH",
                format!("{};{};{}", use_dir.display(), lib_dir.display(), cur_path),
            );
        }
        if use_dir.is_dir() {
            ls_cmd.current_dir(&use_dir);
        }
    }
    hide_window(&mut ls_cmd);
    let ls_pid = match ls_cmd.spawn() {
        Ok(c) => c.id(),
        Err(e) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": false,
                    "error": format!("Failed to spawn {}: {e}", plan.engine_exe.display())
                }))
                .unwrap_or_default()
            );
            return 1;
        }
    };

    let llama_health = wait_for_health_url(&format!("http://127.0.0.1:{engine_port}/health"), 90).await;
    if !llama_health {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": false,
                "llamaPid": ls_pid,
                "error": format!("llama-server failed /health probe on :{engine_port}")
            }))
            .unwrap_or_default()
        );
        return 1;
    }

    let Some(ref router_exe) = plan.router_exe else {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": false,
                "llamaPid": ls_pid,
                "error": "jstack-router binary not found"
            }))
            .unwrap_or_default()
        );
        return 1;
    };

    let mut r_cmd = Command::new(router_exe);
    r_cmd
        .env("LOCAL_AIDE_ENGINE_CONFIG", &plan.engine_config_path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    hide_window(&mut r_cmd);
    let router_pid = match r_cmd.spawn() {
        Ok(c) => c.id(),
        Err(e) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": false,
                    "llamaPid": ls_pid,
                    "error": format!("Failed to spawn router {}: {e}", router_exe.display())
                }))
                .unwrap_or_default()
            );
            return 1;
        }
    };

    let router_health =
        wait_for_health_url(&format!("http://127.0.0.1:{router_port}/router/health"), 15).await;

    let out = json!({
        "ok": router_health,
        "action": "switch-engine",
        "modelTag": plan.model_tag,
        "slots": plan.slot_plan.resolved_count,
        "llamaPid": ls_pid,
        "routerPid": router_pid,
        "enginePort": engine_port,
        "routerPort": router_port,
        "llamaHealthy": llama_health,
        "routerHealthy": router_health,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    if router_health { 0 } else { 1 }
}
