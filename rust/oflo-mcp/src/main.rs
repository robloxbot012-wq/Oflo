mod agent_worker;
mod cli;
mod cluster_cli;
mod llm_client;
mod mcp;
mod switch_engine;
mod telemetry_emit;
mod tools;
mod zero_llm;

use llm_client::LocalLlmClient;
use oflo_core::{ModelPricingService, OfloConfigStore};
use std::env;
use std::sync::Arc;
use telemetry_emit::TelemetryEmitter;
use tools::ToolDispatcher;

fn print_usage() {
    eprintln!("oflo-mcp v{} — Native Rust MCP Server, Engine Manager & Harness CLI", env!("CARGO_PKG_VERSION"));
    eprintln!("Usage:");
    eprintln!("  oflo-mcp [mcp]                                  Start stdio JSON-RPC 2.0 MCP server (default)");
    eprintln!("  oflo-mcp switch-engine --model <tag> [--slots <auto|1..8>] [--dry-run]");
    eprintln!("  oflo-mcp start-engine [--model <tag>] [--slots <auto|1..8>] [--dry-run]");
    eprintln!("  oflo-mcp stop-engine                            Gracefully stop llama-server + jstack-router");
    eprintln!("  oflo-mcp route [low|medium|aggressive] [--classify <json>]");
    eprintln!("  oflo-mcp doctor                                 Run structured native Rust diagnostics");
    eprintln!("  oflo-mcp connect <id|all>                       Connect harness(es) via Oflo registry");
    eprintln!("  oflo-mcp disconnect <id|all>                    Disconnect harness(es)");
    eprintln!("  oflo-mcp status                                 Inspect Oflo config, LAN routes & environment");
    eprintln!("  oflo-mcp cluster <sim|plan|probe|status|start|stop|rebalance|bench> [--json]");
    eprintln!("  oflo-mcp cluster-daemon [--port 11438]          Run unified LAN Cluster coordinator daemon");
    eprintln!("  oflo-mcp worker [--join <ip>] [--port 11438]    Run headless LAN Cluster worker supervisor");
    eprintln!("  oflo-mcp --self-test                            Run isolated self-test suite");
    eprintln!("  oflo-mcp --version                              Print version");
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let first = args
        .first()
        .cloned()
        .unwrap_or_else(|| "mcp".to_string());

    match first.as_str() {
        "--version" | "-V" | "version" => {
            println!("oflo-mcp {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        "--help" | "-h" | "help" => {
            print_usage();
            return;
        }
        "connect" => {
            std::process::exit(cli::cmd_connect(&args[1..]));
        }
        "disconnect" => {
            std::process::exit(cli::cmd_disconnect(&args[1..]));
        }
        "status" => {
            std::process::exit(cli::cmd_status());
        }
        "route" => {
            std::process::exit(cli::cmd_route(&args[1..]));
        }
        "doctor" => {
            std::process::exit(cli::cmd_doctor(&args[1..]));
        }
        "stop-engine" => {
            std::process::exit(switch_engine::run_stop_engine_cli());
        }
        _ => {}
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build tokio runtime");

    let code = rt.block_on(async move {
        match first.as_str() {
            "mcp" => {
                let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
                let pricing = Arc::new(ModelPricingService::new(store.state_dir()));
                let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing));
                let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
                let dispatcher = Arc::new(ToolDispatcher::new(store, telemetry, llm));
                if let Err(e) = mcp::run_stdio_server(dispatcher).await {
                    eprintln!("oflo-mcp stdio error: {e}");
                    return 1;
                }
                0
            }
            "switch-engine" => switch_engine::run_cli(&args[1..]).await,
            "start-engine" => switch_engine::run_start_engine_cli(&args[1..]).await,
            "agent-worker" => agent_worker::run_worker(&args[1..]).await,
            "cluster" => cluster_cli::run_cluster_cli(&args[1..]).await,
            "cluster-daemon" => cluster_cli::run_cluster_daemon_cli(&args[1..], false).await,
            "worker" => cluster_cli::run_cluster_daemon_cli(&args[1..], true).await,
            "--self-test" | "self-test" => cli::cmd_self_test().await,
            other => {
                eprintln!("Unknown subcommand: {other}");
                print_usage();
                2
            }
        }
    });

    if code != 0 {
        std::process::exit(code);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_client::{resolve_lan_endpoints, validate_lan_host, LlmRequest};
    use crate::mcp::{read_next_message, run_mcp_loop, write_message, Framing};
    use crate::switch_engine::{build_switch_plan, parse_switch_engine_args};
    use crate::zero_llm::{apply_text_patches, is_sensitive_write_path, TextPatch};
    use axum::{extract::State, routing::post, Json, Router};
    use oflo_core::{config::build_lan_host_binding, OfloConfig, OfloRole, TelemetryEvent};
    use serde_json::{json, Value};
    use std::fs;
    use std::sync::Mutex;
    use tempfile::TempDir;

    #[test]
    fn lan_policy_preserves_rfc1918_and_rejects_tailscale() {
        assert_eq!(validate_lan_host("192.168.10.42").unwrap(), "192.168.10.42");
        assert_eq!(validate_lan_host("10.0.0.8").unwrap(), "10.0.0.8");
        assert_eq!(validate_lan_host("172.16.5.2").unwrap(), "172.16.5.2");
        assert_eq!(validate_lan_host("127.0.0.1").unwrap(), "127.0.0.1");
        assert!(validate_lan_host("100.64.0.1").is_err());
        assert!(validate_lan_host("100.127.255.10").is_err());
        assert!(validate_lan_host("8.8.8.8").is_err());

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("local-aide").join("state");
        fs::create_dir_all(&state_dir).unwrap();
        // Write a local-aide/config.json containing both valid RFC1918 and forbidden Tailscale IP
        fs::write(
            tmp.path().join("local-aide").join("config.json"),
            r#"{"hosts":["100.80.12.34","192.168.44.10","127.0.0.1"]}"#,
        )
        .unwrap();

        let store = OfloConfigStore::new(&state_dir, Some(tmp.path().to_path_buf()));
        let mut cfg = OfloConfig::default();
        cfg.role = OfloRole::Client;
        cfg.lan_host = Some(build_lan_host_binding("10.0.0.25", "GPU-HOST", 11434, 11435).unwrap());
        store.save(cfg, false).unwrap();

        let eps = resolve_lan_endpoints(&store);
        let hosts: Vec<&str> = eps.iter().map(|e| e.host.as_str()).collect();
        assert!(hosts.contains(&"10.0.0.25"));
        assert!(hosts.contains(&"192.168.44.10"));
        assert!(hosts.contains(&"127.0.0.1"));
        assert!(!hosts.iter().any(|h| h.starts_with("100.")));
    }

    #[tokio::test]
    async fn mcp_server_supports_both_newline_and_content_length_framing() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let work_dir = tmp.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        fs::write(
            work_dir.join("math.rs"),
            "pub fn multiply_values(a: i32, b: i32) -> i32 { a * b }\n",
        )
        .unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing).with_force_persist(true));
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = Arc::new(ToolDispatcher::new(store, telemetry, llm));

        // 1. Newline-delimited JSON round-trip
        let (mut c_tx, s_rx) = tokio::io::duplex(64 * 1024);
        let (s_tx, c_rx) = tokio::io::duplex(64 * 1024);
        let disp_clone = Arc::clone(&dispatcher);
        let srv = tokio::spawn(async move {
            run_mcp_loop(tokio::io::BufReader::new(s_rx), s_tx, disp_clone)
                .await
                .unwrap();
        });

        write_message(
            &mut c_tx,
            Framing::Newline,
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"clientInfo":{"name":"claude-code"}}}),
        )
        .await
        .unwrap();
        write_message(
            &mut c_tx,
            Framing::Newline,
            &json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        )
        .await
        .unwrap();
        write_message(
            &mut c_tx,
            Framing::ContentLength,
            &json!({
                "jsonrpc":"2.0",
                "id":3,
                "method":"tools/call",
                "params":{
                    "name":"local_analyze",
                    "arguments":{"mode":"search","dir":work_dir.to_string_lossy(),"pattern":"multiply_values"}
                }
            }),
        )
        .await
        .unwrap();
        drop(c_tx);

        let mut client_reader = tokio::io::BufReader::new(c_rx);
        let mut responses: Vec<(Framing, Value)> = Vec::new();
        while let Some(item) = read_next_message(&mut client_reader).await.unwrap() {
            responses.push(item);
        }
        srv.await.unwrap();

        assert_eq!(responses.len(), 3);
        let r1 = responses.iter().find(|(_, v)| v["id"] == 1).unwrap();
        assert_eq!(r1.0, Framing::Newline);
        assert_eq!(r1.1["result"]["serverInfo"]["name"], "oflo-mcp");

        let r2 = responses.iter().find(|(_, v)| v["id"] == 2).unwrap();
        assert_eq!(r2.0, Framing::Newline);
        assert_eq!(r2.1["result"]["tools"].as_array().unwrap().len(), 3);

        let r3 = responses.iter().find(|(_, v)| v["id"] == 3).unwrap();
        assert_eq!(r3.0, Framing::ContentLength);
        assert!(r3.1["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("multiply_values"));
    }

    #[tokio::test]
    async fn llm_call_stamps_v3_telemetry_and_posts_ingest_start_tick_finish() {
        #[derive(Default)]
        struct Captured {
            starts: Vec<TelemetryEvent>,
            ticks: Vec<TelemetryEvent>,
            finishes: Vec<TelemetryEvent>,
        }
        let captured = Arc::new(Mutex::new(Captured::default()));

        let app = Router::new()
            .route(
                "/api/chat",
                post(|| async {
                    let body = concat!(
                        r#"{"message":{"role":"assistant","content":"chunk1 "},"done":false}"#, "\n",
                        r#"{"message":{"role":"assistant","content":"chunk2"},"done":false}"#, "\n",
                        r#"{"message":{"role":"assistant","content":""},"done":true,"prompt_eval_count":1200,"eval_count":20,"eval_duration":500000000}"#, "\n"
                    );
                    (
                        [("x-aide-slot", "2"), ("content-type", "application/x-ndjson")],
                        body,
                    )
                }),
            )
            .route(
                "/ingest/start",
                post(|State(cap): State<Arc<Mutex<Captured>>>, Json(ev): Json<TelemetryEvent>| async move {
                    cap.lock().unwrap().starts.push(ev);
                    Json(json!({"ok": true}))
                }),
            )
            .route(
                "/ingest/tick",
                post(|State(cap): State<Arc<Mutex<Captured>>>, Json(ev): Json<TelemetryEvent>| async move {
                    cap.lock().unwrap().ticks.push(ev);
                    Json(json!({"ok": true}))
                }),
            )
            .route(
                "/ingest/finish",
                post(|State(cap): State<Arc<Mutex<Captured>>>, Json(ev): Json<TelemetryEvent>| async move {
                    cap.lock().unwrap().finishes.push(ev);
                    Json(json!({"ok": true}))
                }),
            )
            .with_state(Arc::clone(&captured));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = OfloConfig::default();
        cfg.role = OfloRole::Client;
        cfg.active_model.tag = "qwen2.5-coder:14b".into();
        cfg.lan_host = Some(
            build_lan_host_binding("127.0.0.1", "LOCAL-TEST", addr.port(), addr.port()).unwrap(),
        );
        store.save(cfg, false).unwrap();

        // Point caller model env for pricing stamp verification (isolated inside test process)
        env::set_var("OFLO_CALLER_MODEL", "claude-opus-4-6");
        env::set_var("OFLO_CALLER_CHAT_ID", "chat-split-42");

        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing).with_force_persist(true));
        let llm = LocalLlmClient::new(Arc::clone(&store), telemetry);

        let res = llm
            .run(LlmRequest {
                mode: "prompt".into(),
                prompt: "Explain Rust ownership briefly".into(),
                system_prompt: String::new(),
                files: Vec::new(),
                summary: "Ownership test".into(),
                workspace_hint: tmp.path().to_string_lossy().into_owned(),
                num_predict: 128,
                timeout_ms: 10_000,
            })
            .await;

        assert!(!res.is_error, "LLM call failed: {}", res.text);
        assert_eq!(res.text, "chunk1 chunk2");

        // Wait briefly for non-blocking /ingest/* tasks to arrive
        for _ in 0..20 {
            if !captured.lock().unwrap().finishes.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }

        let cap = captured.lock().unwrap();
        assert_eq!(cap.starts.len(), 1);
        assert_eq!(cap.starts[0].caller_model, "claude-opus-4-6");
        assert_eq!(cap.starts[0].caller_chat_id, "chat-split-42");
        assert_eq!(cap.finishes.len(), 1);
        assert_eq!(cap.finishes[0].schema_version, 3);
        assert_eq!(cap.finishes[0].slot, 2);
        assert!(cap.finishes[0].resolved_input_per_1m.unwrap_or(0.0) > 0.0);
        assert!(cap.finishes[0].avoided_cloud_usd.unwrap_or(0.0) > 0.0);

        // Verify telemetry.jsonl on disk has the stamped v3 event + routingMode
        let raw = fs::read_to_string(state_dir.join("telemetry.jsonl")).unwrap();
        let first_line = raw.lines().next().unwrap();
        let disk_ev: TelemetryEvent = serde_json::from_str(first_line).unwrap();
        assert_eq!(disk_ev.schema_version, 3);
        assert_eq!(disk_ev.caller_chat_id, "chat-split-42");
        assert!(disk_ev.avoided_cloud_usd.unwrap_or(0.0) > 0.0);
        let disk_val: Value = serde_json::from_str(first_line).unwrap();
        assert_eq!(disk_val["routingMode"], "medium");

        srv.abort();
    }

    #[test]
    fn switch_engine_dry_run_parses_synthetic_gguf_and_computes_slots() {
        let tmp = TempDir::new().unwrap();
        let models_dir = tmp.path().join("ollama_models");
        let blobs_dir = models_dir.join("blobs");
        let manifest_dir = models_dir
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("test-coder");
        fs::create_dir_all(&blobs_dir).unwrap();
        fs::create_dir_all(&manifest_dir).unwrap();

        // Build minimal valid GGUF v3 header with architecture="qwen2", block_count=28, head_count_kv=4, context_length=32768
        let mut gguf_bytes = Vec::new();
        let push_u32 = |buf: &mut Vec<u8>, v: u32| buf.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |buf: &mut Vec<u8>, v: u64| buf.extend_from_slice(&v.to_le_bytes());
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            push_u64(buf, s.len() as u64);
            buf.extend_from_slice(s.as_bytes());
        };
        push_u32(&mut gguf_bytes, 0x4655_4747); // GGUF
        push_u32(&mut gguf_bytes, 3); // version 3
        push_u64(&mut gguf_bytes, 0); // tensor_count
        push_u64(&mut gguf_bytes, 4); // kv_count
        push_str(&mut gguf_bytes, "general.architecture");
        push_u32(&mut gguf_bytes, 8); // STRING
        push_str(&mut gguf_bytes, "qwen2");
        push_str(&mut gguf_bytes, "qwen2.block_count");
        push_u32(&mut gguf_bytes, 4); // UINT32
        push_u32(&mut gguf_bytes, 28);
        push_str(&mut gguf_bytes, "qwen2.attention.head_count_kv");
        push_u32(&mut gguf_bytes, 4); // UINT32
        push_u32(&mut gguf_bytes, 4);
        push_str(&mut gguf_bytes, "qwen2.context_length");
        push_u32(&mut gguf_bytes, 4); // UINT32
        push_u32(&mut gguf_bytes, 32768);

        let digest = "sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
        let blob_path = blobs_dir.join(digest.replace(':', "-"));
        fs::write(&blob_path, &gguf_bytes).unwrap();
        fs::write(
            manifest_dir.join("7b"),
            json!({
                "layers": [{
                    "mediaType": "application/vnd.ollama.image.model",
                    "digest": digest,
                    "size": gguf_bytes.len()
                }]
            })
            .to_string(),
        )
        .unwrap();

        let state_dir = tmp.path().join("state");
        let engine_dir = tmp.path().join("engine");
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let opts = parse_switch_engine_args(&[
            "--model".into(),
            "test-coder:7b".into(),
            "--slots".into(),
            "4".into(),
            "--dry-run".into(),
            "--models-dir".into(),
            models_dir.to_string_lossy().into_owned(),
            "--engine-dir".into(),
            engine_dir.to_string_lossy().into_owned(),
            "--vram-mb".into(),
            "24576".into(),
        ])
        .unwrap();
        assert!(opts.dry_run);

        let plan = build_switch_plan(store, &opts).unwrap();
        assert_eq!(plan.model_tag, "test-coder:7b");
        assert_eq!(plan.slot_plan.resolved_count, 4);
        assert_eq!(plan.gguf_header.as_ref().unwrap().architecture, "qwen2");
        assert_eq!(plan.gguf_header.as_ref().unwrap().block_count, 28);
        assert!(plan.llama_server_args.iter().any(|a| a == "--port"));
        assert!(plan.llama_server_args.iter().any(|a| a == "-np"));
        // Dry-run plan construction must NOT create engine-config.json on disk
        assert!(!plan.engine_config_path.exists());
    }

    #[test]
    fn exact_patch_preserves_crlf_and_blocks_sensitive_paths() {
        let orig = "line1\r\nconst x = 1;\r\nline3\r\n";
        let res = apply_text_patches(
            orig,
            &[TextPatch {
                target: "const x = 1;".into(),
                replacement: "const x = 42;".into(),
            }],
            true,
        );
        assert!(res.ok);
        assert_eq!(res.content, "line1\r\nconst x = 42;\r\nline3\r\n");
        assert!(is_sensitive_write_path(r"C:\Users\dev\.ssh\authorized_keys"));
        assert!(is_sensitive_write_path(r"C:\Windows\System32\drivers\etc\hosts"));
        assert!(!is_sensitive_write_path(r"C:\workspace\src\lib.rs"));
    }

    #[test]
    fn route_subcommand_persists_modes_and_classifies_tool_call_context() {
        use crate::cli::execute_route_command;
        use oflo_core::RoutingMode;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let store = OfloConfigStore::new(&state_dir, None);

        // 1. Default mode is medium
        let read_def = execute_route_command(&store, &[]).unwrap();
        assert_eq!(read_def["ok"], true);
        assert_eq!(read_def["mode"], "medium");

        // 2. Switch medium -> aggressive -> idempotent aggressive -> low
        let set_agg = execute_route_command(&store, &["aggressive".into()]).unwrap();
        assert_eq!(set_agg["mode"], "aggressive");
        assert_eq!(set_agg["changed"], true);
        assert_eq!(store.load().routing.mode, RoutingMode::Aggressive);

        let set_agg_again = execute_route_command(&store, &["aggressive".into()]).unwrap();
        assert_eq!(set_agg_again["changed"], false);

        // 3. --classify evaluates ToolCallContext JSON against active Aggressive mode
        let complex_ctx = json!({
            "toolName": "write_file",
            "filePath": "src/widget.rs",
            "fileLines": 140,
            "affectedFiles": 3
        })
        .to_string();
        let dec_agg = execute_route_command(
            &store,
            &["--classify".into(), complex_ctx.clone()],
        )
        .unwrap();
        assert_eq!(dec_agg["mode"], "aggressive");
        assert_eq!(dec_agg["tier"], "complex");
        assert_eq!(dec_agg["target"], "local_gpu");
        assert_eq!(dec_agg["hookAction"], "redirect_local");

        // Hard auth path stays on Cloud even in Aggressive mode!
        let hard_ctx = json!({
            "toolName": "edit_file",
            "filePath": "src/auth/jwt.rs",
            "fileLines": 150,
            "affectedFiles": 2
        })
        .to_string();
        let dec_hard = execute_route_command(&store, &["--classify".into(), hard_ctx]).unwrap();
        assert_eq!(dec_hard["tier"], "hard");
        assert_eq!(dec_hard["target"], "cloud");
        assert_eq!(dec_hard["hookAction"], "allow");

        // Explicit mode override on --classify (`route low --classify ...`)
        let dec_low = execute_route_command(
            &store,
            &["low".into(), "--classify".into(), complex_ctx],
        )
        .unwrap();
        assert_eq!(dec_low["mode"], "low");
        assert_eq!(dec_low["target"], "cloud");
        assert_eq!(dec_low["hookAction"], "allow");

        // Invalid mode rejected cleanly with exit code 2
        let err = execute_route_command(&store, &["turbo_invalid".into()]).unwrap_err();
        assert_eq!(err.0, 2);
    }

    #[test]
    fn doctor_subcommand_returns_structured_checks_and_routing_mode() {
        use crate::cli::execute_doctor_command;
        use oflo_core::RoutingMode;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("local-aide").join("state");
        let engine_dir = tmp.path().join("local-aide").join("engine");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&engine_dir).unwrap();

        let store = OfloConfigStore::new(&state_dir, Some(tmp.path().to_path_buf()));
        let mut cfg = OfloConfig::default();
        cfg.routing.mode = RoutingMode::Low;
        store.save(cfg, false).unwrap();

        let report = execute_doctor_command(&store, Some(&engine_dir));
        assert!(report.ok);
        assert_eq!(report.routing_mode, RoutingMode::Low);
        assert_eq!(report.checks.len(), 8);
        let ids: Vec<&str> = report.checks.iter().map(|c| c.id.as_str()).collect();
        for required in [
            "config",
            "lan_policy",
            "ollama_store",
            "llama_server",
            "jstack_router",
            "oflo_mcp",
            "jstack_fast",
            "graphify",
        ] {
            assert!(ids.contains(&required), "missing doctor check: {required}");
        }
    }

    #[tokio::test]
    async fn mcp_tool_failure_records_escalation_when_auto_escalate_enabled() {
        use oflo_core::routing::{decide_route, EscalationTracker, HookAction, RouteTarget, RuntimeHealth, ToolCallContext};
        use oflo_core::RoutingMode;

        // Reserve and immediately close a local port so local LLM call deterministically fails
        let probe = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed_port = probe.local_addr().unwrap().port();
        drop(probe);

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let target_file = tmp.path().join("src").join("helper.rs");
        fs::create_dir_all(target_file.parent().unwrap()).unwrap();
        fs::write(&target_file, "pub fn old() {}\n").unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = OfloConfig::default();
        cfg.role = OfloRole::Client;
        cfg.routing.mode = RoutingMode::Aggressive;
        cfg.routing.auto_escalate_on_failure = true;
        cfg.routing.max_local_retries = 1;
        cfg.lan_host = Some(
            build_lan_host_binding("127.0.0.1", "DEAD-TEST", closed_port, closed_port).unwrap(),
        );
        store.save(cfg.clone(), false).unwrap();

        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing).with_force_persist(true));
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = ToolDispatcher::new(Arc::clone(&store), telemetry, llm);

        let mut args = serde_json::Map::new();
        args.insert("path".into(), json!(target_file.to_string_lossy()));
        args.insert("instruction".into(), json!("Add helper documentation"));

        let out = dispatcher.dispatch("execute:write_file", &args).await;
        assert!(out.is_error, "expected local LLM failure on closed port");

        // EscalationTracker on disk MUST now mark this file escalated -> decide_route routes straight to Cloud!
        let tracker = EscalationTracker::new(&state_dir);
        assert!(tracker.file_path().is_file(), "routing-escalations.json must be persisted");

        let caller_harness = crate::telemetry_emit::detect_caller_platform("");
        let chat_id = crate::telemetry_emit::detect_caller_chat_id("", &caller_harness);
        let ctx = ToolCallContext {
            tool_name: "write_file".into(),
            file_path: Some(target_file.to_string_lossy().into_owned()),
            file_lines: Some(150),
            affected_files: 1,
            chat_id: if chat_id.is_empty() { None } else { Some(chat_id) },
            ..Default::default()
        };
        let dec = decide_route(&cfg.routing, &ctx, &RuntimeHealth::default(), Some(&tracker));
        assert!(dec.escalated, "expected EscalationTracker to escalate after 1 MCP failure");
        assert_eq!(dec.target, RouteTarget::Cloud);
        assert_eq!(dec.hook_action, HookAction::Allow);

        // When auto_escalate_on_failure == false, failures must NOT write routing-escalations.json
        let tmp_off = TempDir::new().unwrap();
        let state_off = tmp_off.path().join("state");
        fs::create_dir_all(&state_off).unwrap();
        let store_off = Arc::new(OfloConfigStore::new(&state_off, None));
        let mut cfg_off = cfg.clone();
        cfg_off.routing.auto_escalate_on_failure = false;
        store_off.save(cfg_off, false).unwrap();
        let pricing_off = Arc::new(ModelPricingService::new(&state_off));
        let tel_off = Arc::new(TelemetryEmitter::new(Arc::clone(&store_off), pricing_off).with_force_persist(true));
        let llm_off = Arc::new(LocalLlmClient::new(Arc::clone(&store_off), Arc::clone(&tel_off)));
        let disp_off = ToolDispatcher::new(Arc::clone(&store_off), tel_off, llm_off);
        let out_off = disp_off.dispatch("execute:write_file", &args).await;
        assert!(out_off.is_error);
        assert!(
            !EscalationTracker::new(&state_off).file_path().exists(),
            "auto_escalate_on_failure=false must not record escalations"
        );
    }
}
