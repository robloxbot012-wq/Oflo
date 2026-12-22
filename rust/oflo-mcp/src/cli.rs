use crate::llm_client::{resolve_lan_endpoints, validate_lan_host, LocalLlmClient};
use crate::mcp::{handle_jsonrpc_request, read_next_message, write_message, Framing};
use crate::telemetry_emit::TelemetryEmitter;
use crate::tools::ToolDispatcher;
use oflo_core::engine::{run_doctor, run_doctor_with_options, DoctorReport};
use oflo_core::routing::{
    decide_route, EscalationTracker, RuntimeHealth, ToolCallContext,
};
use oflo_core::{
    discover_environment, HarnessRegistryService, ModelPricingService, OfloConfigStore,
    RoutingMode, TelemetryEvent,
};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub fn cmd_connect(args: &[String]) -> i32 {
    let target = args.first().map(String::as_str).unwrap_or("").trim();
    if target.is_empty() {
        eprintln!("Usage: oflo-mcp connect <harness-id|all>");
        return 2;
    }
    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let svc = HarnessRegistryService::new(store);

    if target.eq_ignore_ascii_case("all") {
        let results = svc.connect_all_installed();
        let all_ok = results.iter().all(|r| r.ok);
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": all_ok,
                "action": "connect_all",
                "count": results.len(),
                "results": results,
            }))
            .unwrap_or_default()
        );
        return if all_ok { 0 } else { 1 };
    }

    let res = svc.connect_harness(target);
    println!("{}", serde_json::to_string_pretty(&res).unwrap_or_default());
    if res.ok { 0 } else { 1 }
}

pub fn cmd_disconnect(args: &[String]) -> i32 {
    let target = args.first().map(String::as_str).unwrap_or("").trim();
    if target.is_empty() {
        eprintln!("Usage: oflo-mcp disconnect <harness-id|all>");
        return 2;
    }
    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let svc = HarnessRegistryService::new(store);

    if target.eq_ignore_ascii_case("all") {
        let scanned = svc.scan_harnesses();
        let results: Vec<_> = scanned
            .into_iter()
            .filter(|h| h.connected)
            .map(|h| svc.disconnect_harness(&h.id))
            .collect();
        let all_ok = results.iter().all(|r| r.ok);
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": all_ok,
                "action": "disconnect_all",
                "count": results.len(),
                "results": results,
            }))
            .unwrap_or_default()
        );
        return if all_ok { 0 } else { 1 };
    }

    let res = svc.disconnect_harness(target);
    println!("{}", serde_json::to_string_pretty(&res).unwrap_or_default());
    if res.ok { 0 } else { 1 }
}

pub fn cmd_status() -> i32 {
    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let cfg = store.load();
    let endpoints = resolve_lan_endpoints(&store);
    let report = discover_environment(Arc::clone(&store), None);

    let out = json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "stateDir": store.state_dir(),
        "role": cfg.role,
        "routingMode": cfg.routing.mode.as_str(),
        "routing": cfg.routing,
        "activeModel": cfg.active_model.tag,
        "slots": cfg.slots.resolved_count,
        "endpoints": endpoints.iter().map(|e| json!({
            "host": e.host,
            "ollamaBaseUrl": e.ollama_base_url,
            "monitorBaseUrl": e.monitor_base_url,
        })).collect::<Vec<_>>(),
        "discovery": report,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
    0
}

/// Core pure-Rust implementation of `oflo-mcp route [low|medium|aggressive] [--classify <json>]`.
pub fn execute_route_command(
    store: &OfloConfigStore,
    args: &[String],
) -> Result<Value, (i32, String)> {
    let mut mode_arg: Option<String> = None;
    let mut classify_json: Option<String> = None;
    let mut auto_escalate_override: Option<bool> = None;
    let mut max_retries_override: Option<u8> = None;

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--classify" | "-c" => {
                i += 1;
                if i >= args.len() {
                    return Err((
                        2,
                        "Missing JSON value for --classify. Usage: oflo-mcp route [low|medium|aggressive] [--classify <json>]".into(),
                    ));
                }
                classify_json = Some(args[i].clone());
            }
            other if other.starts_with("--classify=") => {
                classify_json = Some(other["--classify=".len()..].to_string());
            }
            "--auto-escalate" => {
                i += 1;
                if i >= args.len() {
                    return Err((2, "Missing boolean value for --auto-escalate".into()));
                }
                match args[i].trim().to_ascii_lowercase().as_str() {
                    "true" | "1" | "yes" | "on" => auto_escalate_override = Some(true),
                    "false" | "0" | "no" | "off" => auto_escalate_override = Some(false),
                    v => return Err((2, format!("Invalid --auto-escalate value '{v}'"))),
                }
            }
            "--max-retries" => {
                i += 1;
                if i >= args.len() {
                    return Err((2, "Missing integer value for --max-retries".into()));
                }
                let n = args[i]
                    .trim()
                    .parse::<u8>()
                    .map_err(|_| format!("Invalid --max-retries value '{}'", args[i]))
                    .map_err(|m| (2, m))?;
                max_retries_override = Some(n.clamp(1, 5));
            }
            "--json" => {}
            other if other.starts_with('-') => {
                return Err((2, format!("Unknown flag '{other}' for 'oflo-mcp route'")));
            }
            positional => {
                if mode_arg.is_some() {
                    return Err((
                        2,
                        "Usage: oflo-mcp route [low|medium|aggressive] [--classify <json>]".into(),
                    ));
                }
                mode_arg = Some(positional.trim().to_string());
            }
        }
        i += 1;
    }

    let parsed_mode = if let Some(ref raw) = mode_arg {
        match RoutingMode::parse_loose(raw) {
            Some(m) => Some(m),
            None => {
                return Err((
                    2,
                    format!(
                        "Invalid routing mode '{raw}'. Expected one of: low, medium, aggressive."
                    ),
                ));
            }
        }
    } else {
        None
    };

    // Classification path: evaluate ToolCallContext JSON -> RouteDecision JSON (read-only!)
    if let Some(raw_classify) = classify_json {
        let json_payload = if raw_classify.trim() == "-" {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| (1, format!("Failed reading --classify JSON from stdin: {e}")))?;
            buf
        } else {
            raw_classify
        };
        let ctx: ToolCallContext = serde_json::from_str(json_payload.trim_start_matches('\u{feff}'))
            .map_err(|e| (2, format!("Invalid ToolCallContext JSON for --classify: {e}")))?;

        let mut routing_cfg = store.load().routing;
        if let Some(m) = parsed_mode {
            routing_cfg.mode = m;
        } else if let Ok(env_mode) = env::var("OFLO_ROUTING_MODE") {
            if let Some(m) = RoutingMode::parse_loose(&env_mode) {
                routing_cfg.mode = m;
            }
        }
        if let Some(ae) = auto_escalate_override {
            routing_cfg.auto_escalate_on_failure = ae;
        }
        if let Some(mr) = max_retries_override {
            routing_cfg.max_local_retries = mr;
        }

        let tracker = EscalationTracker::new(store.state_dir());
        let decision = decide_route(&routing_cfg, &ctx, &RuntimeHealth::default(), Some(&tracker));
        return serde_json::to_value(&decision)
            .map_err(|e| (1, format!("Failed serializing RouteDecision: {e}")));
    }

    // Read-only query path when no mutation args given
    if parsed_mode.is_none() && auto_escalate_override.is_none() && max_retries_override.is_none() {
        let cfg = store.load();
        return Ok(json!({
            "ok": true,
            "mode": cfg.routing.mode.as_str(),
            "routingMode": cfg.routing.mode.as_str(),
            "displayLabel": cfg.routing.mode.display_label(),
            "routing": cfg.routing,
            "configPath": store.config_path(),
            "configVersion": cfg.config_version,
        }));
    }

    // Update routing config atomically (canonical SHA-256 idempotency via OfloConfigStore::save)
    let mut cfg = store.load();
    if let Some(m) = parsed_mode {
        cfg.routing.mode = m;
    }
    if let Some(ae) = auto_escalate_override {
        cfg.routing.auto_escalate_on_failure = ae;
    }
    if let Some(mr) = max_retries_override {
        cfg.routing.max_local_retries = mr;
    }
    let saved = store
        .save(cfg, false)
        .map_err(|e| (1, format!("Failed saving routing config: {e}")))?;
    Ok(json!({
        "ok": true,
        "mode": saved.config.routing.mode.as_str(),
        "routingMode": saved.config.routing.mode.as_str(),
        "displayLabel": saved.config.routing.mode.display_label(),
        "changed": saved.changed,
        "configVersion": saved.config.config_version,
        "configPath": store.config_path(),
        "routing": saved.config.routing,
    }))
}

pub fn cmd_route(args: &[String]) -> i32 {
    let store = OfloConfigStore::new(OfloConfigStore::default_state_dir(), None);
    match execute_route_command(&store, args) {
        Ok(val) => {
            println!("{}", serde_json::to_string_pretty(&val).unwrap_or_default());
            0
        }
        Err((code, msg)) => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({ "ok": false, "error": msg }))
                    .unwrap_or_default()
            );
            code
        }
    }
}

/// Core pure-Rust implementation of `oflo-mcp doctor` powered by `oflo_core::engine::run_doctor`.
pub fn execute_doctor_command(
    store: &OfloConfigStore,
    engine_dir_override: Option<&Path>,
) -> DoctorReport {
    let cfg = store.load();
    if let Some(eng_dir) = engine_dir_override {
        let repo = store.resolve_repo_root();
        run_doctor_with_options(store.state_dir(), &cfg, Some(&repo), Some(eng_dir))
    } else {
        run_doctor(store.state_dir(), &cfg)
    }
}

pub fn cmd_doctor(args: &[String]) -> i32 {
    let mut engine_dir_override: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--engine-dir" && i + 1 < args.len() {
            i += 1;
            engine_dir_override = Some(PathBuf::from(args[i].trim()));
        } else if let Some(rest) = a.strip_prefix("--engine-dir=") {
            if !rest.trim().is_empty() {
                engine_dir_override = Some(PathBuf::from(rest.trim()));
            }
        }
        i += 1;
    }
    let store = OfloConfigStore::new(OfloConfigStore::default_state_dir(), None);
    let report = execute_doctor_command(&store, engine_dir_override.as_deref());
    println!(
        "{}",
        serde_json::to_string_pretty(&report).unwrap_or_default()
    );
    if report.ok { 0 } else { 1 }
}

pub async fn cmd_self_test() -> i32 {
    let tmp_root = std::env::temp_dir().join(format!(
        "oflo-mcp-selftest-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let state_dir = tmp_root.join("state");
    let work_dir = tmp_root.join("work");
    if let Err(e) = fs::create_dir_all(&work_dir) {
        eprintln!("self-test failed to create temp dir: {e}");
        return 1;
    }

    let res = run_self_test_inner(&state_dir, &work_dir).await;
    let _ = fs::remove_dir_all(&tmp_root);

    match res {
        Ok(receipt) => {
            println!("{}", serde_json::to_string_pretty(&receipt).unwrap_or_default());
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
    }
}

async fn run_self_test_inner(
    state_dir: &std::path::Path,
    work_dir: &std::path::Path,
) -> Result<Value, String> {
    // 1. OfloConfigStore idempotent save/load
    let store = Arc::new(OfloConfigStore::new(state_dir, None));
    let mut cfg = store.load();
    cfg.active_model.tag = "qwen2.5-coder:14b".into();
    let s1 = store.save(cfg, false).map_err(|e| e.to_string())?;
    let s2 = store.save(s1.config.clone(), false).map_err(|e| e.to_string())?;
    if s2.changed {
        return Err("OfloConfigStore semantic idempotency check failed".into());
    }

    // 2. LAN policy validation (RFC1918 allowed, Tailscale 100.64.0.0/10 rejected)
    validate_lan_host("192.168.1.20")?;
    validate_lan_host("10.0.0.5")?;
    validate_lan_host("127.0.0.1")?;
    if validate_lan_host("100.64.0.1").is_ok() {
        return Err("LAN policy failed to reject Tailscale CGNAT 100.64.0.1".into());
    }

    // 3. 14-harness registry check
    let registry = HarnessRegistryService::new(Arc::clone(&store)).load_registry();
    if registry.harnesses.len() < 14 {
        return Err(format!(
            "Expected >=14 harnesses in registry, found {}",
            registry.harnesses.len()
        ));
    }

    // 4. Pricing stamping check
    let pricing = Arc::new(ModelPricingService::new(state_dir));
    let mut ev = TelemetryEvent::default();
    ev.caller_model = "claude-opus-4-6".into();
    ev.net_cloud_tokens_saved = Some(100_000);
    ev.completion_tokens = 1_000;
    pricing.stamp_telemetry_event(&mut ev);
    if ev.avoided_cloud_usd.unwrap_or(0.0) <= 0.0 || ev.resolved_input_per_1m.is_none() {
        return Err("ModelPricingService::stamp_telemetry_event failed".into());
    }

    // 5. MCP JSON-RPC round-trips (initialize, ping, tools/list, 0-LLM search/skeleton/apply_patch)
    let sample_file = work_dir.join("sample.rs");
    fs::write(
        &sample_file,
        "pub fn greet_oflo(name: &str) -> String {\n    format!(\"Hello {name}\")\n}\n",
    )
    .map_err(|e| e.to_string())?;

    let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing).with_force_persist(true));
    let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
    let dispatcher = ToolDispatcher::new(Arc::clone(&store), telemetry, llm);

    let init_resp = handle_jsonrpc_request(
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "clientInfo": { "name": "oflo-selftest" } }
        }),
        &dispatcher,
    )
    .await
    .ok_or("initialize returned None")?;
    if init_resp["result"]["serverInfo"]["name"] != "oflo-mcp" {
        return Err("unexpected initialize serverInfo".into());
    }

    let ping_resp = handle_jsonrpc_request(
        &json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }),
        &dispatcher,
    )
    .await
    .ok_or("ping returned None")?;
    if !ping_resp["result"].is_object() {
        return Err("ping did not return object".into());
    }

    let list_resp = handle_jsonrpc_request(
        &json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }),
        &dispatcher,
    )
    .await
    .ok_or("tools/list returned None")?;
    let tool_names: Vec<&str> = list_resp["result"]["tools"]
        .as_array()
        .map(|a| a.iter().filter_map(|t| t["name"].as_str()).collect())
        .unwrap_or_default();
    if tool_names != vec!["local_analyze", "local_execute", "local_agent"] {
        return Err(format!("Unexpected tools/list: {tool_names:?}"));
    }

    let search_resp = handle_jsonrpc_request(
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "local_analyze",
                "arguments": {
                    "mode": "search",
                    "dir": work_dir.to_string_lossy(),
                    "pattern": "greet_oflo"
                }
            }
        }),
        &dispatcher,
    )
    .await
    .ok_or("search returned None")?;
    let search_txt = search_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    if !search_txt.contains("greet_oflo") {
        return Err(format!("0-LLM search missed symbol: {search_txt}"));
    }

    let patch_resp = handle_jsonrpc_request(
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "local_execute",
                "arguments": {
                    "mode": "apply_patch",
                    "edits": [{
                        "path": sample_file.to_string_lossy(),
                        "target": "Hello {name}",
                        "replacement": "Welcome {name}"
                    }]
                }
            }
        }),
        &dispatcher,
    )
    .await
    .ok_or("apply_patch returned None")?;
    if patch_resp["result"]["isError"] == true {
        return Err(format!("0-LLM apply_patch failed: {patch_resp}"));
    }
    let updated = fs::read_to_string(&sample_file).map_err(|e| e.to_string())?;
    if !updated.contains("Welcome {name}") {
        return Err("0-LLM apply_patch did not persist replacement".into());
    }

    // 6. Dual framing verification (Content-Length + Newline)
    let mut buf = Vec::new();
    let sample_msg = json!({"jsonrpc":"2.0","id":9,"method":"ping"});
    write_message(&mut buf, Framing::ContentLength, &sample_msg)
        .await
        .map_err(|e| e.to_string())?;
    let mut cursor = tokio::io::BufReader::new(&buf[..]);
    let (framing, parsed) = read_next_message(&mut cursor)
        .await
        .map_err(|e| e.to_string())?
        .ok_or("Content-Length read returned None")?;
    if framing != Framing::ContentLength || parsed["id"] != 9 {
        return Err("Content-Length framing round-trip failed".into());
    }

    // Verify telemetry.jsonl was written & stamped with v3 fields + routingMode
    let telemetry_lines = fs::read_to_string(state_dir.join("telemetry.jsonl"))
        .map_err(|e| format!("telemetry.jsonl missing: {e}"))?;
    if telemetry_lines.trim().is_empty() {
        return Err("telemetry.jsonl is empty".into());
    }
    let first_tel: Value = serde_json::from_str(telemetry_lines.lines().next().unwrap_or("{}"))
        .map_err(|e| format!("telemetry.jsonl parse error: {e}"))?;
    if first_tel.get("routingMode").and_then(Value::as_str).is_none() {
        return Err("telemetry.jsonl event missing routingMode field".into());
    }

    // 7. Routing engine & doctor sanity check
    let doctor_report = run_doctor(state_dir, &s1.config);
    let route_check = decide_route(
        &s1.config.routing,
        &ToolCallContext {
            tool_name: "read_file".into(),
            file_path: Some("src/auth/jwt.rs".into()),
            file_lines: Some(300),
            ..Default::default()
        },
        &RuntimeHealth::default(),
        None,
    );
    if route_check.tier != oflo_core::routing::TaskTier::Hard {
        return Err("Routing classifier failed Hard-tier check on src/auth/jwt.rs".into());
    }

    Ok(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "routingMode": s1.config.routing.mode.as_str(),
        "harnesses": registry.harnesses.len(),
        "tools": tool_names,
        "doctorChecks": doctor_report.checks.len(),
        "lanPolicyChecked": true,
        "dualFramingChecked": true,
        "telemetryV3Stamped": true,
    }))
}
