use oflo_core::engine::{
    build_engine_plan_with_options, start_engine_stack, stop_engine_stack, switch_engine_atomic,
    switch_engine_atomic_with_recovery, EnginePlanOptions, EngineRuntimePlan,
};
use oflo_core::{
    ActiveModelSelection, ContextWindowMode, GgufCatalogService, OfloConfigStore,
    SlotAllocationMode,
};
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct SwitchEngineOptions {
    pub model_tag: String,
    pub slot_mode: Option<SlotAllocationMode>,
    pub manual_slots: Option<i32>,
    pub kv_cache_type: Option<String>,
    pub context_mode: Option<ContextWindowMode>,
    pub manual_context_tokens: Option<i32>,
    pub strata_mode: Option<oflo_core::StrataMode>,
    /// Override for native v8 `oflo-engine` preference (`None` defaults to `true`).
    pub prefer_v8: Option<bool>,
    pub dry_run: bool,
    pub engine_dir_override: Option<PathBuf>,
    pub models_dir_override: Option<PathBuf>,
    pub vram_mb_override: Option<i64>,
}

pub fn parse_engine_args(
    args: &[String],
    require_model: bool,
    usage: &str,
) -> Result<SwitchEngineOptions, String> {
    let mut model_tag = String::new();
    let mut slot_mode: Option<SlotAllocationMode> = None;
    let mut manual_slots: Option<i32> = None;
    let mut kv_cache_type: Option<String> = None;
    let mut context_mode: Option<ContextWindowMode> = None;
    let mut manual_context_tokens: Option<i32> = None;
    let mut strata_mode: Option<oflo_core::StrataMode> = None;
    let mut prefer_v8: Option<bool> = None;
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
                if i >= args.len() {
                    return Err(format!("Missing value for {a}"));
                }
                model_tag = args[i].trim().to_string();
                if model_tag.is_empty() {
                    return Err(format!("Missing value for {a}"));
                }
            }
            "--slots" | "-s" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("Missing value for {a}"));
                }
                let raw = args[i].trim().to_ascii_lowercase();
                parse_slots_value(&raw, &mut slot_mode, &mut manual_slots)?;
            }
            "--kv" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --kv".into());
                }
                let v = args[i].trim().to_ascii_lowercase();
                if v.is_empty() {
                    return Err("Missing value for --kv".into());
                }
                kv_cache_type = Some(v);
            }
            "--ctx" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --ctx".into());
                }
                let raw = args[i].trim().to_ascii_lowercase();
                parse_ctx_value(&raw, &mut context_mode, &mut manual_context_tokens)?;
            }
            "--dry-run" => {
                dry_run = true;
            }
            "--prefer-v8" => {
                prefer_v8 = Some(true);
            }
            "--engine" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --engine".into());
                }
                let raw = args[i].trim().to_ascii_lowercase();
                if matches!(raw.as_str(), "oflo-engine" | "oflo-engine-v8" | "v8") {
                    prefer_v8 = Some(true);
                } else {
                    return Err(format!(
                        "Unsupported --engine '{raw}'. Oflo uses pure native `oflo-engine`."
                    ));
                }
            }
            other if other.starts_with("--engine=") => {
                let raw = other["--engine=".len()..].trim().to_ascii_lowercase();
                if matches!(raw.as_str(), "oflo-engine" | "oflo-engine-v8" | "v8") {
                    prefer_v8 = Some(true);
                } else {
                    return Err(format!(
                        "Unsupported --engine '{raw}'. Oflo uses pure native `oflo-engine`."
                    ));
                }
            }
            "--strata" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --strata".into());
                }
                strata_mode = Some(oflo_core::StrataMode::parse_loose(&args[i]));
            }
            other if other.starts_with("--strata=") => {
                strata_mode = Some(oflo_core::StrataMode::parse_loose(
                    &other["--strata=".len()..],
                ));
            }
            "--engine-dir" => {
                i += 1;
                if i >= args.len() || args[i].trim().is_empty() {
                    return Err("Missing value for --engine-dir".into());
                }
                engine_dir_override = Some(PathBuf::from(args[i].trim()));
            }
            "--models-dir" => {
                i += 1;
                if i >= args.len() || args[i].trim().is_empty() {
                    return Err("Missing value for --models-dir".into());
                }
                models_dir_override = Some(PathBuf::from(args[i].trim()));
            }
            "--vram-mb" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing value for --vram-mb".into());
                }
                let raw = args[i].trim();
                let parsed = raw
                    .parse::<i64>()
                    .map_err(|_| format!("Invalid --vram-mb value '{raw}'"))?;
                if parsed <= 0 {
                    return Err(format!("--vram-mb must be > 0, got '{raw}'"));
                }
                vram_mb_override = Some(parsed);
            }
            other if other.starts_with("--model=") => {
                model_tag = other["--model=".len()..].trim().to_string();
                if model_tag.is_empty() {
                    return Err("Missing value for --model".into());
                }
            }
            other if other.starts_with("--slots=") => {
                let raw = other["--slots=".len()..].trim().to_ascii_lowercase();
                parse_slots_value(&raw, &mut slot_mode, &mut manual_slots)?;
            }
            other if other.starts_with("--kv=") => {
                let v = other["--kv=".len()..].trim().to_ascii_lowercase();
                if !v.is_empty() {
                    kv_cache_type = Some(v);
                }
            }
            other if other.starts_with("--ctx=") => {
                let raw = other["--ctx=".len()..].trim().to_ascii_lowercase();
                parse_ctx_value(&raw, &mut context_mode, &mut manual_context_tokens)?;
            }
            other if other.starts_with("--engine-dir=") => {
                let v = other["--engine-dir=".len()..].trim();
                if !v.is_empty() {
                    engine_dir_override = Some(PathBuf::from(v));
                }
            }
            other if other.starts_with("--models-dir=") => {
                let v = other["--models-dir=".len()..].trim();
                if !v.is_empty() {
                    models_dir_override = Some(PathBuf::from(v));
                }
            }
            other if other.starts_with("--vram-mb=") => {
                let raw = other["--vram-mb=".len()..].trim();
                let parsed = raw
                    .parse::<i64>()
                    .map_err(|_| format!("Invalid --vram-mb value '{raw}'"))?;
                if parsed <= 0 {
                    return Err(format!("--vram-mb must be > 0, got '{raw}'"));
                }
                vram_mb_override = Some(parsed);
            }
            other if !other.starts_with('-') && model_tag.is_empty() => {
                model_tag = other.trim().to_string();
            }
            other if other.starts_with('-') => {
                return Err(format!("Unknown flag '{other}'"));
            }
            other => {
                return Err(format!("Unexpected argument '{other}'"));
            }
        }
        i += 1;
    }

    if require_model && model_tag.is_empty() {
        return Err(usage.to_string());
    }

    Ok(SwitchEngineOptions {
        model_tag,
        slot_mode,
        manual_slots,
        kv_cache_type,
        context_mode,
        manual_context_tokens,
        strata_mode,
        prefer_v8,
        dry_run,
        engine_dir_override,
        models_dir_override,
        vram_mb_override,
    })
}

fn parse_ctx_value(
    raw: &str,
    context_mode: &mut Option<ContextWindowMode>,
    manual_context_tokens: &mut Option<i32>,
) -> Result<(), String> {
    if raw == "auto" {
        *context_mode = Some(ContextWindowMode::Auto);
        *manual_context_tokens = None;
        return Ok(());
    }
    let parsed = if let Some(k_str) = raw.strip_suffix('k') {
        k_str.parse::<i32>().ok().map(|k| k.saturating_mul(1024))
    } else {
        raw.parse::<i32>().ok()
    };
    if let Some(tokens) = parsed {
        if (4096..=131072).contains(&tokens) {
            *context_mode = Some(ContextWindowMode::Manual);
            *manual_context_tokens = Some(tokens);
            return Ok(());
        }
    }
    Err(format!(
        "--ctx must be 'auto' or 4096..131072 (or 8k..128k), got '{raw}'"
    ))
}

fn parse_slots_value(
    raw: &str,
    slot_mode: &mut Option<SlotAllocationMode>,
    manual_slots: &mut Option<i32>,
) -> Result<(), String> {
    if raw == "auto" {
        *slot_mode = Some(SlotAllocationMode::Auto);
        *manual_slots = None;
        Ok(())
    } else if let Ok(n) = raw.parse::<i32>() {
        if !(1..=8).contains(&n) {
            return Err(format!("--slots must be 'auto' or 1..8, got '{raw}'"));
        }
        *slot_mode = Some(SlotAllocationMode::Manual);
        *manual_slots = Some(n);
        Ok(())
    } else {
        Err(format!("--slots must be 'auto' or 1..8, got '{raw}'"))
    }
}

pub fn parse_switch_engine_args(args: &[String]) -> Result<SwitchEngineOptions, String> {
    parse_engine_args(
        args,
        true,
        "Usage: oflo-mcp switch-engine --model <tag> [--slots <auto|1..8>] [--dry-run]",
    )
}

fn to_engine_plan_options(store: &OfloConfigStore, opts: &SwitchEngineOptions) -> EnginePlanOptions {
    EnginePlanOptions {
        engine_dir_override: opts.engine_dir_override.clone(),
        models_dir_override: opts.models_dir_override.clone(),
        repo_root_override: Some(store.resolve_repo_root()),
        vram_mb_override: opts.vram_mb_override,
        kv_cache_type_override: opts.kv_cache_type.clone(),
        context_mode_override: opts.context_mode,
        manual_context_tokens_override: opts.manual_context_tokens,
        slot_mode_override: opts.slot_mode,
        strata_mode_override: opts.strata_mode,
        prefer_v8: opts.prefer_v8,
        dry_run: opts.dry_run,
    }
}

fn resolve_default_model_tag(store: &OfloConfigStore, opts: &SwitchEngineOptions) -> Option<String> {
    if !opts.model_tag.trim().is_empty() {
        return Some(opts.model_tag.trim().to_string());
    }
    let cfg = store.load();
    if !cfg.active_model.tag.trim().is_empty() {
        return Some(cfg.active_model.tag.trim().to_string());
    }
    let engine_dir = opts
        .engine_dir_override
        .clone()
        .unwrap_or_else(|| store.resolve_engine_dir());
    let eng_cfg_path = engine_dir.join("engine-config.json");
    if let Ok(raw) = fs::read_to_string(&eng_cfg_path) {
        if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
            if let Some(tag) = v
                .get("modelTag")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return Some(tag.to_string());
            }
        }
    }
    None
}

/// Delegates plan construction directly to `oflo_core::engine::build_engine_plan_with_options`.
pub fn build_switch_plan(
    store: Arc<OfloConfigStore>,
    opts: &SwitchEngineOptions,
) -> Result<EngineRuntimePlan, String> {
    let mut cfg = store.load();
    if let Some(sm) = opts.slot_mode {
        cfg.slots.mode = sm;
        if let Some(m) = opts.manual_slots {
            cfg.slots.manual_count = m.clamp(1, 8);
        }
    }
    let catalog = GgufCatalogService::new(Arc::clone(&store));
    let plan_opts = to_engine_plan_options(&store, opts);
    build_engine_plan_with_options(&cfg, &opts.model_tag, opts.manual_slots, &catalog, &plan_opts)
}

fn plan_to_dry_run_json(plan: &EngineRuntimePlan) -> Value {
    json!({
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
    })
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

    if opts.dry_run {
        return match build_switch_plan(Arc::clone(&store), &opts) {
            Ok(plan) => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&plan_to_dry_run_json(&plan)).unwrap_or_default()
                );
                0
            }
            Err(e) => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "ok": false, "error": e }))
                        .unwrap_or_default()
                );
                1
            }
        };
    }

    let catalog = GgufCatalogService::new(Arc::clone(&store));
    let has_extended_overrides = opts.models_dir_override.is_some()
        || opts.vram_mb_override.is_some()
        || opts.kv_cache_type.is_some()
        || opts.context_mode.is_some()
        || opts.manual_context_tokens.is_some()
        || opts.slot_mode == Some(SlotAllocationMode::Auto)
        || opts.prefer_v8.is_some();

    let outcome_res = if !has_extended_overrides {
        switch_engine_atomic(
            &store,
            &opts.model_tag,
            opts.manual_slots,
            &catalog,
            opts.engine_dir_override.as_deref(),
        )
        .await
    } else {
        let plan_opts = EnginePlanOptions {
            dry_run: false,
            ..to_engine_plan_options(&store, &opts)
        };
        let state_dir = store.state_dir().to_path_buf();
        let recovery_state_dir = state_dir.clone();
        switch_engine_atomic_with_recovery(
            &store,
            &opts.model_tag,
            opts.manual_slots,
            &catalog,
            &plan_opts,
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
    };

    match outcome_res {
        Ok(outcome) => {
            let stack = outcome.stack.as_ref();
            let mut out = json!({
                "ok": outcome.ok,
                "action": "switch-engine",
                "rolledBack": outcome.rolled_back,
                "message": outcome.message,
                "modelTag": outcome.plan.model_tag,
                "slots": outcome.plan.slot_plan.resolved_count,
                "llamaPid": stack.map(|s| s.engine_pid),
                "routerPid": stack.and_then(|s| s.router_pid),
                "enginePort": stack.map(|s| s.engine_port).unwrap_or(outcome.plan.engine_port),
                "routerPort": stack.map(|s| s.router_port).unwrap_or(outcome.plan.router_port),
                "llamaHealthy": stack.map(|s| s.engine_healthy).unwrap_or(false),
                "routerHealthy": stack.map(|s| s.router_healthy).unwrap_or(false),
            });
            if let Some(ref err) = outcome.error_detail {
                if let Some(m) = out.as_object_mut() {
                    m.insert("error".into(), json!(err));
                }
            }
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            if outcome.ok { 0 } else { 1 }
        }
        Err(e) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({ "ok": false, "error": e }))
                    .unwrap_or_default()
            );
            1
        }
    }
}

pub async fn run_start_engine_cli(args: &[String]) -> i32 {
    let mut opts = match parse_engine_args(
        args,
        false,
        "Usage: oflo-mcp start-engine [--model <tag>] [--slots <auto|1..8>] [--dry-run]",
    ) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let Some(model_tag) = resolve_default_model_tag(&store, &opts) else {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": false,
                "action": "start-engine",
                "error": "No model specified and no active model configured in oflo-config.json or engine-config.json. Pass --model <tag>."
            }))
            .unwrap_or_default()
        );
        return 1;
    };
    opts.model_tag = model_tag;

    let plan = match build_switch_plan(Arc::clone(&store), &opts) {
        Ok(p) => p,
        Err(e) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": false,
                    "action": "start-engine",
                    "error": e
                }))
                .unwrap_or_default()
            );
            return 1;
        }
    };

    if opts.dry_run {
        println!(
            "{}",
            serde_json::to_string_pretty(&plan_to_dry_run_json(&plan)).unwrap_or_default()
        );
        return 0;
    }

    match start_engine_stack(store.state_dir(), &plan.engine_dir, &plan).await {
        Ok(stack) => {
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
                engine_mode: plan.engine_mode.clone(),
                gguf: plan.gguf_header.clone(),
            };
            cfg.slots = plan.slot_plan.clone();
            let _ = store.save(cfg, true);

            let out = json!({
                "ok": stack.ok,
                "action": "start-engine",
                "modelTag": plan.model_tag,
                "slots": plan.slot_plan.resolved_count,
                "llamaPid": stack.engine_pid,
                "routerPid": stack.router_pid,
                "enginePort": stack.engine_port,
                "routerPort": stack.router_port,
                "llamaHealthy": stack.engine_healthy,
                "routerHealthy": stack.router_healthy,
                "stagedModelPath": stack.staged_model_path,
                "message": stack.message,
            });
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            if stack.ok { 0 } else { 1 }
        }
        Err(e) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": false,
                    "action": "start-engine",
                    "modelTag": plan.model_tag,
                    "error": e
                }))
                .unwrap_or_default()
            );
            1
        }
    }
}

pub fn run_stop_engine_cli() -> i32 {
    let res = stop_engine_stack();
    let out = json!({
        "ok": res.ok,
        "action": "stop-engine",
        "stoppedImages": res.stopped_images,
        "warnings": res.warnings,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    if res.ok { 0 } else { 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_engine_args_rejects_missing_and_invalid_flag_values() {
        assert!(parse_switch_engine_args(&["--model".into()]).is_err());
        assert!(parse_switch_engine_args(&["--model".into(), "m".into(), "--slots".into()]).is_err());
        assert!(parse_switch_engine_args(&[
            "--model".into(),
            "m".into(),
            "--vram-mb".into(),
            "nope".into()
        ])
        .is_err());
        assert!(parse_switch_engine_args(&[
            "--model".into(),
            "m".into(),
            "--slot".into(),
            "4".into()
        ])
        .is_err());
        let ok = parse_switch_engine_args(&[
            "--model".into(),
            "m".into(),
            "--slots".into(),
            "4".into(),
            "--vram-mb".into(),
            "24576".into(),
        ])
        .unwrap();
        assert_eq!(ok.manual_slots, Some(4));
        assert_eq!(ok.vram_mb_override, Some(24576));
    }
}
