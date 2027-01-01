mod agent_worker;
mod cli;
mod cluster_cli;
mod hooks;
mod llm_client;
mod mcp;
mod strata_cli;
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
    eprintln!("oflo-mcp v{} — Native Rust Control Plane, MCP Server, Engine Manager & Hook CLI", env!("CARGO_PKG_VERSION"));
    eprintln!("Usage:");
    eprintln!("  oflo-mcp [mcp]                                  Start stdio JSON-RPC 2.0 MCP server (default)");
    eprintln!("  oflo-mcp daemon [--port 11438] [--bind <ip>]    Run authoritative :11438 control plane daemon (all local roles)");
    eprintln!("  oflo-mcp models <list|scan|inspect|pull|cancel|use> [flags]  Manage native GGUF models & HF downloads");
    eprintln!("  oflo-mcp hook <command|read|write|swarm|post-compress|track> [--host ...]  Run pure-Rust harness hook guard");
    eprintln!("  oflo-mcp update [--check]                       Check native Rust Oflo runtime version & health");
    eprintln!("  oflo-mcp switch-engine --model <id> [--slots <auto|1..8>] [--strata <auto|off>] [--dry-run]");
    eprintln!("  oflo-mcp start-engine [--model <id>] [--slots <auto|1..8>] [--strata <auto|off>] [--dry-run]");
    eprintln!("  oflo-mcp strata <plan|bench|status> [--model <path|preset>] [--topology <server-solo|cluster-server24+host16|host-solo>] [--nvme <gen5|gen4|sata>] [--json]");
    eprintln!("  oflo-mcp stop-engine                            Gracefully stop oflo-engine + jstack-router");
    eprintln!("  oflo-mcp route [low|medium|aggressive] [--explain] [--classify <json>] [--repo <dir>]");
    eprintln!("  oflo-mcp graphify-roi [--dir <repo>] [--query <q>] [--file <rel>]");
    eprintln!("  oflo-mcp bench [--repo <dir>] [--telemetry <path>]");
    eprintln!("  oflo-mcp eval-ab [--dataset <jsonl>] [--live]");
    eprintln!("  oflo-mcp doctor                                 Run structured role-aware native Rust diagnostics");
    eprintln!("  oflo-mcp connect <id|all>                       Connect harness(es) via Oflo registry");
    eprintln!("  oflo-mcp disconnect <id|all>                    Disconnect harness(es)");
    eprintln!("  oflo-mcp status                                 Inspect Oflo role, control plane snapshot & endpoints");
    eprintln!("  oflo-mcp cluster <sim|plan|probe|status|start|stop|rebalance|bench> [--json]");
    eprintln!("  oflo-mcp train <up|join|status|stop|doctor|export> [flags]");
    eprintln!("  oflo-mcp cluster-daemon [--port 11438]          Alias for 'oflo-mcp daemon'");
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
        "graphify-roi" => {
            std::process::exit(cli::cmd_graphify_roi(&args[1..]));
        }
        "bench" => {
            std::process::exit(cli::cmd_bench(&args[1..]));
        }
        "doctor" => {
            std::process::exit(cli::cmd_doctor(&args[1..]));
        }
        "stop-engine" => {
            std::process::exit(switch_engine::run_stop_engine_cli());
        }
        "hook" => {
            std::process::exit(hooks::run_hook_cli(&args[1..]));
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
            "daemon" => cluster_cli::run_daemon_cli(&args[1..]).await,
            "models" => cli::cmd_models(&args[1..]).await,
            "update" => cli::cmd_update(&args[1..]).await,
            "switch-engine" => switch_engine::run_cli(&args[1..]).await,
            "start-engine" => switch_engine::run_start_engine_cli(&args[1..]).await,
            "strata" => strata_cli::run_strata_cli(&args[1..]).await,
            "agent-worker" => agent_worker::run_worker(&args[1..]).await,
            "cluster" => cluster_cli::run_cluster_cli(&args[1..]).await,
            "train" => run_train_cli(&args[1..]).await,
            "cluster-daemon" => cluster_cli::run_cluster_daemon_cli(&args[1..], false).await,
            "worker" => cluster_cli::run_cluster_daemon_cli(&args[1..], true).await,
            "eval-ab" => cli::cmd_eval_ab(&args[1..]).await,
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

fn train_flag_val(args: &[String], flag: &str) -> Option<String> {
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

fn train_has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn read_token_from_file_or_env(token_file: Option<&str>) -> Option<String> {
    if let Some(path) = token_file.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(raw) = std::fs::read_to_string(path) {
            for line in raw.lines() {
                let t = line.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                if let Some(val) = t.strip_prefix("OFLO_CLUSTER_TOKEN=") {
                    let v = val.trim();
                    if !v.is_empty() {
                        return Some(v.to_string());
                    }
                } else {
                    return Some(t.to_string());
                }
            }
        }
    }
    std::env::var("OFLO_CLUSTER_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn print_train_usage() {
    eprintln!("Oflo Containerized Distributed Training CLI");
    eprintln!("Usage:");
    eprintln!("  oflo-mcp train up --model <id/path> [--workload sft|dpo|grpo] [--trainer-backend native|trl|unsloth|llama_factory|axolotl|torchtune] [--parallelism auto|solo|pipeline_1f1b|weighted_diloco] [--expected-nodes N] [--require-cluster] [--allow-degraded] [--continuous] [--steps-per-round K] [--max-rounds R] [--max-restarts N] [--resume <path>] [--dataset <path>] [--output-dir <dir>] [--steps N] [--native] [--no-drain] [--via-daemon] [--dry-run] [--json]");
    eprintln!("  oflo-mcp train join --coordinator <host:port> [--node-id <id>] [--advertise-ip <ip>] [--tensor-port 29510] [--continuous] [--steps-per-round K] [--max-rounds R] [--max-restarts N] [--resume <path>] [--token-file <path>] [--native] [--no-drain] [--dry-run] [--json]");
    eprintln!("  oflo-mcp train status [--url http://127.0.0.1:29520] [--host 127.0.0.1] [--port 11438] [--json]");
    eprintln!("  oflo-mcp train stop [--url http://127.0.0.1:29520] [--host 127.0.0.1] [--port 11438] [--token-file <path>] [--json]");
    eprintln!("  oflo-mcp train doctor [--json]");
    eprintln!("  oflo-mcp train export --base-model <path> --adapter-dir <dir> --output-dir <dir> [--format peft|merged_bf16|gguf|ollama] [--quant bf16|f16|q8_0] [--ollama-tag <tag>] [--ollama-url <url>] [--dry-run] [--json]");
}

pub async fn run_train_cli(args: &[String]) -> i32 {
    use oflo_core::cluster::container_train::{
        build_container_launch_spec, detect_local_hardware, discover_ranked_physical_nics,
        fetch_remote_telemetry_status, generate_cluster_token_hex,
        normalize_container_parallelism, normalize_trainer_backend, normalize_workload,
        post_remote_stop, probe_docker_runtime, resolve_native_python_exe,
        resolve_training_cluster_dir, run_train_doctor, ContainerLaunchRequest,
        ContainerLaunchRole, ContainerTrainLaunchConfig, ContainerTrainOrchestrator,
        LiveContainerProcessLauncher, LiveInferenceDrainHooks, NoopInferenceDrainHooks,
        DEFAULT_CONTROL_PORT, DEFAULT_TELEMETRY_PORT, DEFAULT_TENSOR_PORT,
    };
    use oflo_core::cluster::models::{
        ClusterTrainingPlanRequest, DEFAULT_CLUSTER_DAEMON_PORT,
    };
    use oflo_core::OfloControlClient;
    use std::path::PathBuf;

    let sub = args.first().map(String::as_str).unwrap_or("help");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let as_json = train_has_flag(rest, "--json");
    let dry_run = train_has_flag(rest, "--dry-run");
    let store = Arc::new(OfloConfigStore::new(OfloConfigStore::default_state_dir(), None));
    let repo_root = store.resolve_repo_root();

    match sub {
        "help" | "--help" | "-h" => {
            print_train_usage();
            0
        }
        "doctor" => {
            let report = run_train_doctor(Some(&repo_root));
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report).unwrap_or_default());
            } else {
                println!(
                    "Oflo Training Doctor (ok={}, os={})",
                    report.ok, report.hardware.os_family
                );
                println!(
                    "  Hardware Backend: {} | Devices: {} | VRAM: {} / {} MB | RAM: {} / {} MB",
                    report.hardware.primary_backend.as_str(),
                    report.hardware.devices.len(),
                    report.hardware.free_vram_mb,
                    report.hardware.total_vram_mb,
                    report.hardware.ram_free_mb,
                    report.hardware.ram_total_mb
                );
                for dev in &report.hardware.devices {
                    println!(
                        "    [{}] {} ({}) - {} / {} MB free",
                        dev.device_index,
                        dev.name,
                        dev.backend.as_str(),
                        dev.vram_free_mb,
                        dev.vram_total_mb
                    );
                }
                println!(
                    "  Runtime: {} (docker_cli={}, daemon={}, gpu_passthrough={}, image={}[present={}])",
                    report.docker.recommended_mode.as_str(),
                    report.docker.docker_cli_found,
                    report.docker.daemon_reachable,
                    report.docker.gpu_passthrough_supported,
                    report.docker.image_tag,
                    report.docker.image_present
                );
                if let Some(ref fb) = report.docker.fallback_reason {
                    println!("    Fallback Note: {fb}");
                }
                println!("  Physical NICs (ranked DirectEthernet > LanEthernet > Wifi):");
                if report.ranked_nics.is_empty() {
                    println!("    (none detected; loopback solo only)");
                } else {
                    for nic in &report.ranked_nics {
                        println!(
                            "    {} [{}] {} ({} Mbps)",
                            nic.ip,
                            nic.link_class.as_str(),
                            nic.adapter_name,
                            nic.link_speed_mbps
                        );
                    }
                }
                println!(
                    "  Firewall ({}, ok={}): {}",
                    report.firewall.os_family,
                    report.firewall.ok,
                    report
                        .firewall
                        .checked_ports
                        .iter()
                        .map(|p| format!(":{}={}", p.port, if p.ok { "ok" } else { "blocked" }))
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                for w in &report.warnings {
                    println!("  Warning: {w}");
                }
            }
            if report.ok { 0 } else { 1 }
        }
        "up" => {
            let cfg = store.load();
            let model = train_flag_val(rest, "--model")
                .filter(|s| !s.trim().is_empty())
                .or_else(|| {
                    (!cfg.training.base_model_tag.trim().is_empty())
                        .then(|| cfg.training.base_model_tag.clone())
                })
                .or_else(|| {
                    (!cfg.active_model.tag.trim().is_empty()).then(|| cfg.active_model.tag.clone())
                })
                .unwrap_or_default();
            if model.is_empty() {
                eprintln!("Error: --model <id/path> is required (or configure an active model in Oflo).");
                return 2;
            }
            let workload = train_flag_val(rest, "--workload")
                .map(|s| normalize_workload(&s))
                .unwrap_or_else(|| cfg.training.method.as_key().to_string());
            let trainer_backend = train_flag_val(rest, "--trainer-backend")
                .map(|s| normalize_trainer_backend(&s))
                .unwrap_or_else(|| normalize_trainer_backend(&cfg.cluster.training.trainer_backend));
            let parallelism = train_flag_val(rest, "--parallelism")
                .map(|s| normalize_container_parallelism(&s))
                .unwrap_or_else(|| "auto".to_string());
            let expected_nodes = train_flag_val(rest, "--expected-nodes")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1)
                .max(1);
            let require_cluster = train_has_flag(rest, "--require-cluster") || expected_nodes >= 2;
            let allow_degraded = train_has_flag(rest, "--allow-degraded");
            let force_native = train_has_flag(rest, "--native");
            let no_drain = train_has_flag(rest, "--no-drain");
            let explicit_steps = train_flag_val(rest, "--steps").and_then(|s| s.parse::<u32>().ok());
            let steps_per_round_arg =
                train_flag_val(rest, "--steps-per-round").and_then(|s| s.parse::<u32>().ok());
            let max_rounds_arg =
                train_flag_val(rest, "--max-rounds").and_then(|s| s.parse::<u32>().ok());
            let max_restarts_arg =
                train_flag_val(rest, "--max-restarts").and_then(|s| s.parse::<u32>().ok());
            let rollback_tol_arg = train_flag_val(rest, "--rollback-eval-tolerance")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let explicit_continuous = if train_has_flag(rest, "--no-continuous") {
                Some(false)
            } else if train_has_flag(rest, "--continuous")
                || steps_per_round_arg.is_some()
                || max_rounds_arg.is_some()
                || max_restarts_arg.is_some()
            {
                Some(true)
            } else if explicit_steps.is_some() {
                Some(false)
            } else {
                None
            };

            if train_has_flag(rest, "--via-daemon") && !dry_run {
                let host = train_flag_val(rest, "--host").unwrap_or_else(|| "127.0.0.1".into());
                let port = train_flag_val(rest, "--port")
                    .and_then(|s| s.parse::<u16>().ok())
                    .unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT);
                let client = OfloControlClient::new(Some(Arc::clone(&store)));
                let req = ClusterTrainingPlanRequest {
                    base_model: Some(model),
                    method: Some(workload),
                    parallelism_mode: Some(parallelism),
                    container_engine: Some(!force_native),
                    trainer_backend: Some(trainer_backend),
                    require_cluster: Some(require_cluster),
                    allow_degraded: Some(allow_degraded),
                    dataset_path: train_flag_val(rest, "--dataset"),
                    output_dir: train_flag_val(rest, "--output-dir"),
                    reward_plugin: train_flag_val(rest, "--reward-plugin"),
                    continuous: explicit_continuous,
                    steps_per_round: steps_per_round_arg,
                    max_rounds: max_rounds_arg,
                    max_consecutive_restarts: max_restarts_arg,
                    rollback_eval_tolerance: rollback_tol_arg,
                    ..ClusterTrainingPlanRequest::default()
                };
                let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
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
                eprintln!("train up --via-daemon failed (HTTP {}): {}", res.status_code, res.error);
                return 1;
            }

            let hw = detect_local_hardware();
            let docker = probe_docker_runtime(hw.primary_backend, true, force_native);
            let ranked_nics = discover_ranked_physical_nics(
                cfg.cluster.transport_mode,
                cfg.cluster.preferred_nic_name.as_deref(),
            );
            let advertise_ip = train_flag_val(rest, "--advertise-ip")
                .or_else(|| ranked_nics.first().map(|n| n.ip.clone()))
                .unwrap_or_else(|| "127.0.0.1".to_string());
            let control_port = train_flag_val(rest, "--control-port")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(DEFAULT_CONTROL_PORT);
            let tensor_port = train_flag_val(rest, "--tensor-port")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(DEFAULT_TENSOR_PORT);
            let telemetry_port = train_flag_val(rest, "--telemetry-port")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(DEFAULT_TELEMETRY_PORT);

            let run_id = format!("cli-{}", uuid::Uuid::new_v4().simple());
            let train_dir = store.resolve_training_dir(Some(&cfg));
            let state_dir = train_dir.join("state");
            let hf_cache_dir = train_dir.join("hf-cache");
            let output_dir = train_flag_val(rest, "--output-dir")
                .map(PathBuf::from)
                .unwrap_or_else(|| train_dir.join("adapters").join(&run_id));
            let token_file = train_flag_val(rest, "--token-file")
                .map(PathBuf::from)
                .unwrap_or_else(|| state_dir.join(format!("oflo-train-{run_id}.env")));
            let cluster_token = read_token_from_file_or_env(
                train_flag_val(rest, "--token-file").as_deref(),
            )
            .unwrap_or_else(generate_cluster_token_hex);

            let continuous = explicit_continuous.unwrap_or(cfg.cluster.training.continuous);
            let loop_config = ContainerTrainLaunchConfig {
                continuous,
                steps_per_round: steps_per_round_arg
                    .unwrap_or(cfg.cluster.training.steps_per_round)
                    .max(1),
                max_rounds: max_rounds_arg.unwrap_or(cfg.cluster.training.max_rounds),
                max_consecutive_restarts: max_restarts_arg
                    .unwrap_or(cfg.cluster.training.max_consecutive_restarts)
                    .max(1),
                restart_backoff_base_ms: cfg.cluster.training.restart_backoff_base_ms.max(50),
                restart_backoff_max_ms: cfg
                    .cluster
                    .training
                    .restart_backoff_max_ms
                    .max(cfg.cluster.training.restart_backoff_base_ms.max(50)),
                rollback_eval_tolerance: rollback_tol_arg
                    .unwrap_or(cfg.cluster.training.rollback_eval_tolerance),
                eval_every_rounds: 1,
                resume_path: train_flag_val(rest, "--resume")
                    .map(PathBuf::from)
                    .or_else(|| continuous.then(|| output_dir.join("checkpoints").join("latest"))),
                pause_file: continuous.then(|| state_dir.join("pause-for-query.json")),
                stop_file: continuous.then(|| state_dir.join("stop-requested.flag")),
                schedule_start: None,
                schedule_end: None,
                strata: cfg.cluster.training.strata.clone(),
            };

            let launch_req = ContainerLaunchRequest {
                run_id: run_id.clone(),
                role: ContainerLaunchRole::Coordinator,
                node_id: format!("coord-{}", cfg.machine_name.to_ascii_lowercase()),
                model_id: model,
                workload,
                trainer_backend,
                parallelism_mode: parallelism,
                expected_nodes,
                require_cluster,
                allow_degraded,
                advertise_ip: advertise_ip.clone(),
                coordinator_endpoint: None,
                control_port,
                tensor_port,
                telemetry_port,
                host_pid: std::process::id(),
                token_env_file: token_file.clone(),
                oflo_state_dir: state_dir.clone(),
                hf_cache_dir,
                output_dir,
                dataset_path: train_flag_val(rest, "--dataset").map(PathBuf::from),
                reward_plugin: train_flag_val(rest, "--reward-plugin"),
                steps: explicit_steps,
                max_seq_len: train_flag_val(rest, "--max-seq-len").and_then(|s| s.parse::<u32>().ok()),
                diloco_sync_steps: train_flag_val(rest, "--diloco-sync-steps")
                    .and_then(|s| s.parse::<u32>().ok()),
                hardware_backend: hw.primary_backend,
                runtime_mode: docker.recommended_mode,
                image_tag: train_flag_val(rest, "--image").unwrap_or_else(|| docker.image_tag.clone()),
                training_cluster_src_dir: resolve_training_cluster_dir(Some(&repo_root)),
                native_python_exe: resolve_native_python_exe(Some(&repo_root)),
                loop_config,
            };

            let spec = build_container_launch_spec(&launch_req);
            if dry_run {
                let payload = serde_json::json!({
                    "ok": true,
                    "dryRun": true,
                    "runId": run_id,
                    "hardwareBackend": hw.primary_backend.as_str(),
                    "runtimeMode": docker.recommended_mode.as_str(),
                    "advertiseIp": advertise_ip,
                    "telemetryUrl": format!("http://127.0.0.1:{telemetry_port}"),
                    "spec": spec,
                });
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&payload).unwrap_or_default());
                } else {
                    println!(
                        "Dry-run coordinator launch ({}, {}): {} {}",
                        hw.primary_backend.as_str(),
                        docker.recommended_mode.as_str(),
                        spec.program,
                        spec.args.join(" ")
                    );
                }
                return 0;
            }

            let drain_hooks: Arc<dyn oflo_core::cluster::container_train::InferenceDrainHooks> =
                if no_drain {
                    Arc::new(NoopInferenceDrainHooks)
                } else {
                    Arc::new(LiveInferenceDrainHooks::new(cfg.machine_name.clone(), None))
                };
            let orch = Arc::new(ContainerTrainOrchestrator::new(
                drain_hooks,
                Arc::new(LiveContainerProcessLauncher),
                true,
            ));
            match orch
                .start_run(launch_req, cluster_token, Vec::new(), None)
                .await
            {
                Ok((launched_spec, drain_receipt)) => {
                    if as_json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "ok": true,
                                "runId": run_id,
                                "telemetryUrl": format!("http://127.0.0.1:{telemetry_port}"),
                                "tokenEnvFile": token_file,
                                "drainReceipt": drain_receipt,
                                "spec": launched_spec,
                            }))
                            .unwrap_or_default()
                        );
                    } else {
                        println!(
                            "Oflo container training started (runId={run_id}, telemetry=http://127.0.0.1:{telemetry_port}). Press Ctrl+C to stop and restore inference."
                        );
                    }
                    let _ = tokio::signal::ctrl_c().await;
                    let _ = orch.stop_run("cli_ctrl_c").await;
                    0
                }
                Err(err) => {
                    eprintln!("train up failed: {err}");
                    1
                }
            }
        }
        "join" => {
            let Some(coordinator) = train_flag_val(rest, "--coordinator").filter(|s| !s.trim().is_empty()) else {
                eprintln!("Error: --coordinator <host:port> is required for 'oflo-mcp train join'.");
                return 2;
            };
            let cfg = store.load();
            let force_native = train_has_flag(rest, "--native");
            let no_drain = train_has_flag(rest, "--no-drain");
            let hw = detect_local_hardware();
            let docker = probe_docker_runtime(hw.primary_backend, true, force_native);
            let ranked_nics = discover_ranked_physical_nics(
                cfg.cluster.transport_mode,
                cfg.cluster.preferred_nic_name.as_deref(),
            );
            let advertise_ip = train_flag_val(rest, "--advertise-ip")
                .or_else(|| ranked_nics.first().map(|n| n.ip.clone()))
                .unwrap_or_else(|| "127.0.0.1".to_string());
            let tensor_port = train_flag_val(rest, "--tensor-port")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(DEFAULT_TENSOR_PORT);
            let expected_nodes = train_flag_val(rest, "--expected-nodes")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(2)
                .max(2);
            let parallelism = train_flag_val(rest, "--parallelism")
                .map(|s| normalize_container_parallelism(&s))
                .unwrap_or_else(|| "auto".to_string());
            let node_id = train_flag_val(rest, "--node-id")
                .unwrap_or_else(|| format!("worker-{}", cfg.machine_name.to_ascii_lowercase()));
            let run_id = format!("join-{}", uuid::Uuid::new_v4().simple());
            let train_dir = store.resolve_training_dir(Some(&cfg));
            let state_dir = train_dir.join("state");
            let token_file = train_flag_val(rest, "--token-file")
                .map(PathBuf::from)
                .unwrap_or_else(|| state_dir.join(format!("oflo-join-{run_id}.env")));
            let token = read_token_from_file_or_env(
                train_flag_val(rest, "--token-file").as_deref(),
            )
            .or_else(|| {
                let sec = store.load_secrets();
                (!sec.paired_host_token.trim().is_empty()).then_some(sec.paired_host_token)
            })
            .unwrap_or_else(generate_cluster_token_hex);

            let steps_per_round_arg =
                train_flag_val(rest, "--steps-per-round").and_then(|s| s.parse::<u32>().ok());
            let max_rounds_arg =
                train_flag_val(rest, "--max-rounds").and_then(|s| s.parse::<u32>().ok());
            let max_restarts_arg =
                train_flag_val(rest, "--max-restarts").and_then(|s| s.parse::<u32>().ok());
            let rollback_tol_arg = train_flag_val(rest, "--rollback-eval-tolerance")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let continuous = if train_has_flag(rest, "--no-continuous") {
                false
            } else if train_has_flag(rest, "--continuous")
                || steps_per_round_arg.is_some()
                || max_rounds_arg.is_some()
                || max_restarts_arg.is_some()
            {
                true
            } else {
                cfg.cluster.training.continuous
            };
            let join_output_dir = train_flag_val(rest, "--output-dir")
                .map(PathBuf::from)
                .unwrap_or_else(|| train_dir.join("adapters").join(&run_id));
            let join_loop_config = ContainerTrainLaunchConfig {
                continuous,
                steps_per_round: steps_per_round_arg
                    .unwrap_or(cfg.cluster.training.steps_per_round)
                    .max(1),
                max_rounds: max_rounds_arg.unwrap_or(cfg.cluster.training.max_rounds),
                max_consecutive_restarts: max_restarts_arg
                    .unwrap_or(cfg.cluster.training.max_consecutive_restarts)
                    .max(1),
                restart_backoff_base_ms: cfg.cluster.training.restart_backoff_base_ms.max(50),
                restart_backoff_max_ms: cfg
                    .cluster
                    .training
                    .restart_backoff_max_ms
                    .max(cfg.cluster.training.restart_backoff_base_ms.max(50)),
                rollback_eval_tolerance: rollback_tol_arg
                    .unwrap_or(cfg.cluster.training.rollback_eval_tolerance),
                eval_every_rounds: 1,
                resume_path: train_flag_val(rest, "--resume")
                    .map(PathBuf::from)
                    .or_else(|| {
                        continuous.then(|| join_output_dir.join("checkpoints").join("latest"))
                    }),
                pause_file: continuous.then(|| state_dir.join("pause-for-query.json")),
                stop_file: continuous.then(|| state_dir.join("stop-requested.flag")),
                schedule_start: None,
                schedule_end: None,
                strata: cfg.cluster.training.strata.clone(),
            };

            let req = ContainerLaunchRequest {
                run_id: run_id.clone(),
                role: ContainerLaunchRole::Worker,
                node_id,
                model_id: String::new(),
                workload: "sft".into(),
                trainer_backend: "native".into(),
                parallelism_mode: parallelism,
                expected_nodes,
                require_cluster: true,
                allow_degraded: false,
                advertise_ip: advertise_ip.clone(),
                coordinator_endpoint: Some(coordinator.clone()),
                control_port: DEFAULT_CONTROL_PORT,
                tensor_port,
                telemetry_port: DEFAULT_TELEMETRY_PORT,
                host_pid: std::process::id(),
                token_env_file: token_file.clone(),
                oflo_state_dir: state_dir,
                hf_cache_dir: train_dir.join("hf-cache"),
                output_dir: join_output_dir,
                dataset_path: None,
                reward_plugin: None,
                steps: None,
                max_seq_len: None,
                diloco_sync_steps: None,
                hardware_backend: hw.primary_backend,
                runtime_mode: docker.recommended_mode,
                image_tag: train_flag_val(rest, "--image").unwrap_or_else(|| docker.image_tag.clone()),
                training_cluster_src_dir: resolve_training_cluster_dir(Some(&repo_root)),
                native_python_exe: resolve_native_python_exe(Some(&repo_root)),
                loop_config: join_loop_config,
            };
            let spec = build_container_launch_spec(&req);
            if dry_run {
                let payload = serde_json::json!({
                    "ok": true,
                    "dryRun": true,
                    "coordinator": coordinator,
                    "advertiseIp": advertise_ip,
                    "hardwareBackend": hw.primary_backend.as_str(),
                    "runtimeMode": docker.recommended_mode.as_str(),
                    "spec": spec,
                });
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&payload).unwrap_or_default());
                } else {
                    println!(
                        "Dry-run worker join -> {} ({}, {}): {} {}",
                        coordinator,
                        hw.primary_backend.as_str(),
                        docker.recommended_mode.as_str(),
                        spec.program,
                        spec.args.join(" ")
                    );
                }
                return 0;
            }

            let drain_hooks: Arc<dyn oflo_core::cluster::container_train::InferenceDrainHooks> =
                if no_drain {
                    Arc::new(NoopInferenceDrainHooks)
                } else {
                    Arc::new(LiveInferenceDrainHooks::new(cfg.machine_name.clone(), None))
                };
            let orch = Arc::new(ContainerTrainOrchestrator::new(
                drain_hooks,
                Arc::new(LiveContainerProcessLauncher),
                true,
            ));
            match orch.start_run(req, token, Vec::new(), None).await {
                Ok((launched_spec, _)) => {
                    if as_json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "ok": true,
                                "joined": coordinator,
                                "spec": launched_spec,
                            }))
                            .unwrap_or_default()
                        );
                    } else {
                        println!("Joined training coordinator {coordinator}. Press Ctrl+C to stop and restore inference.");
                    }
                    let _ = tokio::signal::ctrl_c().await;
                    let _ = orch.stop_run("cli_join_ctrl_c").await;
                    0
                }
                Err(err) => {
                    eprintln!("train join failed: {err}");
                    1
                }
            }
        }
        "status" => {
            let url = train_flag_val(rest, "--url")
                .unwrap_or_else(|| format!("http://127.0.0.1:{DEFAULT_TELEMETRY_PORT}"));
            if let Ok(snap) = fetch_remote_telemetry_status(&url).await {
                if as_json {
                    println!("{}", serde_json::to_string_pretty(&snap).unwrap_or_default());
                } else {
                    println!(
                        "Container Training [{}]: state={} | workload={} | backend={} | mode={} | round={} (done={}) | health={} | step={}/{} | loss={:?} | best_eval={:?} | rollbacks={} | fails={} | tok/s={:.1}",
                        snap.run_id,
                        snap.state,
                        snap.workload,
                        snap.trainer_backend,
                        snap.parallelism_mode,
                        snap.round,
                        snap.completed_rounds,
                        if snap.loop_health.is_empty() { "-" } else { &snap.loop_health },
                        snap.step,
                        snap.total_steps,
                        snap.loss,
                        snap.best_eval_loss,
                        snap.rollback_count,
                        snap.consecutive_failures,
                        snap.tokens_per_sec
                    );
                    if let Some(ref pr) = snap.pause_reason {
                        println!("  PAUSED REASON: {pr}");
                    }
                    if let Some(ref err) = snap.cluster_error {
                        println!("  CLUSTER ERROR: {err}");
                    }
                }
                return 0;
            }
            // Fall back to `:11438/oflo/cluster/train/status`
            let host = train_flag_val(rest, "--host").unwrap_or_else(|| "127.0.0.1".into());
            let port = train_flag_val(rest, "--port")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT);
            let client = OfloControlClient::new(Some(Arc::clone(&store)));
            let allow_ll = store.load().cluster.transport_mode.allows_wired_link_local();
            let res = client
                .get_cluster_train_status(&host, Some(port), None, allow_ll)
                .await;
            if res.ok {
                if let Some(st) = res.data {
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&st).unwrap_or_default());
                    } else {
                        println!(
                            "Cluster Training: active={} | model={} | method={} | container={} | backend={} | participants={}",
                            st.active,
                            st.base_model,
                            st.method,
                            st.container_engine,
                            st.trainer_backend.as_deref().unwrap_or("native"),
                            st.participants.len()
                        );
                        if let Some(ref err) = st.cluster_error.as_ref().or(st.last_error.as_ref()) {
                            println!("  CLUSTER ERROR: {err}");
                        }
                    }
                    return 0;
                }
            }
            eprintln!(
                "train status unavailable on {url} and {host}:{port} (HTTP {}): {}",
                res.status_code, res.error
            );
            1
        }
        "stop" => {
            let url = train_flag_val(rest, "--url")
                .unwrap_or_else(|| format!("http://127.0.0.1:{DEFAULT_TELEMETRY_PORT}"));
            let token = read_token_from_file_or_env(train_flag_val(rest, "--token-file").as_deref())
                .unwrap_or_default();
            let mut stopped_any = false;
            if !token.is_empty() && post_remote_stop(&url, &token).await.is_ok() {
                stopped_any = true;
            }
            let host = train_flag_val(rest, "--host").unwrap_or_else(|| "127.0.0.1".into());
            let port = train_flag_val(rest, "--port")
                .and_then(|s| s.parse::<u16>().ok())
                .unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT);
            let client = OfloControlClient::new(Some(Arc::clone(&store)));
            let allow_ll = store.load().cluster.transport_mode.allows_wired_link_local();
            let res = client
                .post_cluster_train_stop(&host, Some(port), None, allow_ll)
                .await;
            if res.ok {
                stopped_any = true;
            }
            if stopped_any {
                if as_json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "ok": true,
                            "stopped": true,
                            "daemonStatus": res.data,
                        }))
                        .unwrap_or_default()
                    );
                } else {
                    println!("Container training stop requested cleanly.");
                }
                0
            } else {
                eprintln!("train stop failed on {url} and {host}:{port}: {}", res.error);
                1
            }
        }
        "export" => {
            let Some(base_model) = train_flag_val(rest, "--base-model").filter(|s| !s.trim().is_empty()) else {
                eprintln!("Error: --base-model <path> is required for 'oflo-mcp train export'.");
                return 2;
            };
            let Some(adapter_dir) = train_flag_val(rest, "--adapter-dir").filter(|s| !s.trim().is_empty()) else {
                eprintln!("Error: --adapter-dir <dir> is required for 'oflo-mcp train export'.");
                return 2;
            };
            let Some(output_dir) = train_flag_val(rest, "--output-dir").filter(|s| !s.trim().is_empty()) else {
                eprintln!("Error: --output-dir <dir> is required for 'oflo-mcp train export'.");
                return 2;
            };
            let format = train_flag_val(rest, "--format").unwrap_or_else(|| "peft".to_string());
            let quant = train_flag_val(rest, "--quant").unwrap_or_else(|| "bf16".to_string());
            let ollama_tag = train_flag_val(rest, "--ollama-tag");
            if let Some(ref tag) = ollama_tag {
                if tag.to_ascii_lowercase().contains("-llama-router") {
                    eprintln!("Error: Ollama export tag '{tag}' is forbidden (contains reserved '-llama-router' suffix).");
                    return 2;
                }
            }

            let py = resolve_native_python_exe(Some(&repo_root))
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| if cfg!(windows) { "python.exe".into() } else { "python3".into() });
            let mut export_args = vec![
                "-m".to_string(),
                "oflo_train.cli".to_string(),
                "export".to_string(),
                "--base-model".to_string(),
                base_model,
                "--adapter-dir".to_string(),
                adapter_dir,
                "--output-dir".to_string(),
                output_dir,
                "--format".to_string(),
                format,
                "--quant".to_string(),
                quant,
            ];
            if let Some(tag) = ollama_tag {
                export_args.push("--ollama-tag".to_string());
                export_args.push(tag);
            }
            if let Some(url) = train_flag_val(rest, "--ollama-url") {
                export_args.push("--ollama-url".to_string());
                export_args.push(url);
            }
            if let Some(script) = train_flag_val(rest, "--convert-script") {
                export_args.push("--convert-script".to_string());
                export_args.push(script);
            }

            if dry_run {
                let payload = serde_json::json!({
                    "ok": true,
                    "dryRun": true,
                    "program": py,
                    "args": export_args,
                });
                println!("{}", serde_json::to_string_pretty(&payload).unwrap_or_default());
                return 0;
            }

            let mut cmd = std::process::Command::new(&py);
            cmd.args(&export_args);
            if let Some(tc_dir) = resolve_training_cluster_dir(Some(&repo_root)) {
                let src_path = tc_dir.join("src");
                cmd.env(
                    "PYTHONPATH",
                    if src_path.is_dir() { src_path } else { tc_dir },
                );
            }
            match cmd.status() {
                Ok(st) if st.success() => 0,
                Ok(st) => st.code().unwrap_or(1),
                Err(e) => {
                    eprintln!("train export failed spawning {py}: {e}");
                    1
                }
            }
        }
        other => {
            eprintln!("Unknown 'oflo-mcp train' subcommand: {other}");
            print_train_usage();
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_client::{resolve_lan_endpoints, validate_lan_host, LlmRequest};
    use crate::mcp::{handle_jsonrpc_request, read_next_message, run_mcp_loop, write_message, Framing};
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
        let cfg = OfloConfig {
            role: OfloRole::Client,
            lan_host: Some(build_lan_host_binding("10.0.0.25", "GPU-HOST", 11434, 11435).unwrap()),
            ..Default::default()
        };
        store.save(cfg, false).unwrap();

        let eps = resolve_lan_endpoints(&store);
        let hosts: Vec<&str> = eps.iter().map(|e| e.host.as_str()).collect();
        assert!(hosts.contains(&"10.0.0.25"));
        assert!(hosts.contains(&"192.168.44.10"));
        assert!(
            !hosts.contains(&"127.0.0.1"),
            "LanClient must NEVER fall back to dead 127.0.0.1:11434"
        );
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
        assert_eq!(r1.1["result"]["protocolVersion"], "2024-11-05");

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
    async fn mcp_initialize_echoes_client_protocol_and_tools_call_accepts_string_arguments() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let work_dir = tmp.path().join("repo");
        fs::create_dir_all(&work_dir).unwrap();
        fs::write(work_dir.join("conn.rs"), "pub fn connection_probe() {}\n").unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing));
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = Arc::new(ToolDispatcher::new(store, telemetry, llm));

        let init = handle_jsonrpc_request(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "clientInfo": { "name": "antigravity" }
                }
            }),
            &dispatcher,
        )
        .await
        .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(init["result"]["capabilities"]["tools"]["listChanged"], false);

        let args_json = json!({
            "mode": "search",
            "dir": work_dir.to_string_lossy(),
            "pattern": "connection_probe"
        })
        .to_string();
        let call = handle_jsonrpc_request(
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "local_analyze",
                    "arguments": args_json
                }
            }),
            &dispatcher,
        )
        .await
        .unwrap();
        let text = call["result"]["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            text.contains("connection_probe"),
            "string arguments should be parsed as a JSON object: {text}"
        );
        assert_ne!(call["result"]["isError"], true);

        let cancelled = handle_jsonrpc_request(
            &json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": { "requestId": 2 }
            }),
            &dispatcher,
        )
        .await;
        assert!(cancelled.is_none());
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
                "/v1/chat/completions",
                post(|| async {
                    let body = concat!(
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"chunk1 \"}}]}\n\n",
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chunk2\"}}]}\n\n",
                        "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1200,\"completion_tokens\":20},\"timings\":{\"predicted_per_second\":40.0}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    (
                        [("x-aide-slot", "2"), ("content-type", "text/event-stream")],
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
        let mut cfg = OfloConfig {
            role: OfloRole::Client,
            lan_host: Some(
                build_lan_host_binding("127.0.0.1", "LOCAL-TEST", addr.port(), addr.port())
                    .unwrap(),
            ),
            ..Default::default()
        };
        cfg.active_model.tag = "qwen2.5-coder:14b".into();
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
        let models_dir = tmp.path().join("gguf_models");
        fs::create_dir_all(&models_dir).unwrap();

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
        push_u64(&mut gguf_bytes, 1); // tensor_count = 1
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
        // 1 valid tensor info record (name, n_dims=2, dims=[64,64], ggml_type=0 (F32), offset=0)
        push_str(&mut gguf_bytes, "blk.0.attn_q.weight");
        push_u32(&mut gguf_bytes, 2);
        push_u64(&mut gguf_bytes, 64);
        push_u64(&mut gguf_bytes, 64);
        push_u32(&mut gguf_bytes, 0);
        push_u64(&mut gguf_bytes, 0);

        let gguf_path = models_dir.join("test-coder-7b-Q4_K_M.gguf");
        fs::write(&gguf_path, &gguf_bytes).unwrap();

        let state_dir = tmp.path().join("state");
        let engine_dir = tmp.path().join("engine");
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let opts = parse_switch_engine_args(&[
            "--model".into(),
            "test-coder-7b-Q4_K_M".into(),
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
        assert_eq!(plan.model_tag, "test-coder-7b-Q4_K_M");
        assert_eq!(plan.slot_plan.resolved_count, 4);
        assert_eq!(plan.gguf_header.as_ref().unwrap().architecture, "qwen2");
        assert_eq!(plan.gguf_header.as_ref().unwrap().block_count, 28);
        assert!(plan.llama_server_args.iter().any(|a| a == "--port"));
        assert!(plan.llama_server_args.iter().any(|a| a == "--ctx-size"));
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
        use crate::cli::{execute_route_command, RouterHealthCacheFile};
        use oflo_core::{ActiveModelSelection, ModelCapabilityFlags, RoutingMode, SlotConfig, VramFitStatus};
        use std::time::{SystemTime, UNIX_EPOCH};

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = OfloConfigStore::new(&state_dir, None);

        // Configure realistic healthy 35B-A3B model + fresh router-health-cache.json
        let init_cfg = OfloConfig {
            active_model: ActiveModelSelection {
                tag: "qwen4-35b-a3b:iq4xs".into(),
                param_size: "35B-A3B".into(),
                quant: "IQ4_XS".into(),
                native_context_length: 131_072,
                capabilities: ModelCapabilityFlags {
                    is_instruct: true,
                    is_base_model: false,
                    is_moe: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            slots: SlotConfig {
                kv_per_slot_tokens: 32_768,
                fit_status: VramFitStatus::FitsVram,
                ..Default::default()
            },
            ..Default::default()
        };
        store.save(init_cfg, false).unwrap();

        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_millis() as i64;
        let healthy_cache = RouterHealthCacheFile {
            checked_at_ms: now_ms,
            gpu_online: true,
            backend_ready: true,
            training_active: false,
            circuit_open: false,
            free_slots: 4,
            live_slot_ctx_cap: Some(32_768),
            endpoint: "http://127.0.0.1:11434".into(),
        };
        fs::write(
            state_dir.join("router-health-cache.json"),
            serde_json::to_string_pretty(&healthy_cache).unwrap(),
        )
        .unwrap();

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

        // --explain returns complete RouteExplanation + ModelCapabilityProfile + RuntimeHealth
        let explained = execute_route_command(
            &store,
            &["--explain".into(), "--classify".into(), complex_ctx.clone()],
        )
        .unwrap();
        assert_eq!(explained["ok"], true);
        assert_eq!(explained["effectiveKvTokens"], 32768);
        assert!(explained["decision"]["explain"]["taskClass"].is_string());
        assert!(explained["modelProfile"]["modelFingerprint"].is_string());
        assert_eq!(explained["runtimeHealth"]["gpuOnline"], true);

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
        let ids: Vec<&str> = report.checks.iter().map(|c| c.id.as_str()).collect();
        for required in [
            "config",
            "lan_policy",
            "gguf_models",
            "oflo_engine",
            "oflo_rpc",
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
        let mut cfg = OfloConfig {
            role: OfloRole::Client,
            lan_host: Some(
                build_lan_host_binding("127.0.0.1", "DEAD-TEST", closed_port, closed_port).unwrap(),
            ),
            ..Default::default()
        };
        cfg.routing.mode = RoutingMode::Aggressive;
        cfg.routing.auto_escalate_on_failure = true;
        cfg.routing.max_local_retries = 1;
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

    #[test]
    fn role_strict_endpoint_selection_fixes_cluster_server_and_prevents_client_loopback_fallback() {
        use oflo_core::ConnectivityRole;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("local-aide").join("state");
        fs::create_dir_all(&state_dir).unwrap();
        fs::write(
            tmp.path().join("local-aide").join("config.json"),
            r#"{"hosts":["192.168.50.99"]}"#,
        )
        .unwrap();

        let store = OfloConfigStore::new(&state_dir, Some(tmp.path().to_path_buf()));

        // 1. ClusterServer owns local inference -> MUST route strictly to 127.0.0.1 ONLY
        //    (fixes the legacy is_cluster_priority inversion where Server tried peer IPs first!)
        let mut server_cfg = OfloConfig::default();
        server_cfg.set_connectivity_role(ConnectivityRole::ClusterServer);
        server_cfg.cluster.manual_peer_ips = vec!["10.0.10.3".into(), "100.88.1.2".into()];
        store.save(server_cfg, false).unwrap();

        let server_eps = resolve_lan_endpoints(&store);
        assert!(
            server_eps.iter().all(|e| e.host == "127.0.0.1"),
            "ClusterServer must route only to loopback, got {server_eps:?}"
        );
        assert_eq!(server_eps[0].router_base_url, "http://127.0.0.1:11434");
        assert!(
            server_eps.iter().any(|e| e.router_base_url == "http://127.0.0.1:11436"),
            "local inference must fall back to oflo-engine :11436, got {server_eps:?}"
        );

        // 2. ClusterWorker delegates to paired server -> MUST route to paired peer(s) ONLY,
        //    NEVER falling back to dead 127.0.0.1:11434!
        let mut worker_cfg = OfloConfig {
            lan_host: Some(
                build_lan_host_binding("10.0.10.2", "CLUSTER-COORD", 11434, 11438).unwrap(),
            ),
            last_known_lan_host: Some(
                build_lan_host_binding("10.0.10.4", "LAST-HOST", 11434, 11438).unwrap(),
            ),
            ..Default::default()
        };
        worker_cfg.set_connectivity_role(ConnectivityRole::ClusterWorker);
        worker_cfg.cluster.manual_peer_ips = vec!["10.0.10.3".into(), "100.88.1.2".into()];
        store.save(worker_cfg, false).unwrap();

        let worker_eps = resolve_lan_endpoints(&store);
        let worker_hosts: Vec<&str> = worker_eps.iter().map(|e| e.host.as_str()).collect();
        assert_eq!(worker_hosts[0], "10.0.10.2");
        assert_eq!(worker_hosts[1], "10.0.10.3");
        assert!(!worker_hosts.contains(&"127.0.0.1"));
        assert!(!worker_hosts.iter().any(|h| h.starts_with("100.")));

        // 3. Standalone and LanHost own local inference -> strictly 127.0.0.1 ONLY
        for local_role in [ConnectivityRole::Standalone, ConnectivityRole::LanHost] {
            let mut cfg = OfloConfig::default();
            cfg.set_connectivity_role(local_role);
            store.save(cfg, false).unwrap();
            let eps = resolve_lan_endpoints(&store);
            assert!(
                eps.iter().all(|e| e.host == "127.0.0.1"),
                "{local_role:?} must route only to loopback, got {eps:?}"
            );
            assert_eq!(eps[0].router_base_url, "http://127.0.0.1:11434");
            assert!(
                eps.iter().any(|e| e.router_base_url == "http://127.0.0.1:11436"),
                "{local_role:?} must fall back to oflo-engine :11436, got {eps:?}"
            );
        }

        // 4. LanClient over Direct-Ethernet (169.254.0.0/16) resolves 169.254.42.10 cleanly
        //    while Tailscale (100.64/10) and public IPs remain strictly blocked.
        let mut client_eth = OfloConfig {
            role: OfloRole::Client,
            network_link_mode: oflo_core::ClusterNetworkLinkMode::Ethernet,
            lan_host: Some(
                oflo_core::build_lan_host_binding_with_policy(
                    "169.254.42.10",
                    "DIRECT-HOST",
                    11434,
                    11438,
                    true,
                )
                .unwrap(),
            ),
            ..Default::default()
        };
        client_eth.cluster.set_transport_mode(oflo_core::ClusterTransportMode::EthernetDirect);
        store.save(client_eth, false).unwrap();
        let eth_eps = resolve_lan_endpoints(&store);
        let eth_hosts: Vec<&str> = eth_eps.iter().map(|e| e.host.as_str()).collect();
        assert_eq!(eth_hosts[0], "169.254.42.10");
        assert!(!eth_hosts.contains(&"127.0.0.1"));
        assert!(!eth_hosts.iter().any(|h| h.starts_with("100.")));
        assert!(crate::llm_client::validate_lan_host_with_link_local("169.254.42.10", true).is_ok());
        assert!(crate::llm_client::validate_lan_host_with_link_local("100.64.0.1", true).is_err());
        assert!(crate::llm_client::validate_lan_host_with_link_local("8.8.8.8", true).is_err());
    }

    #[test]
    fn honest_telemetry_excludes_plugin_overhead_and_non_done_statuses() {
        use crate::telemetry_emit::TelemetryParams;
        use oflo_core::is_countable_for_savings;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let emitter = TelemetryEmitter::new(store, pricing).with_force_persist(true);

        for overhead_mode in [
            "project_guide",
            "routing",
            "triage-direct",
            "graphify-enrich",
            "cues-sidecar",
            "prompt-translator",
            "self-test",
            "bench",
            "eval-ab",
            "session-track",
        ] {
            let ev = emitter.build_event(TelemetryParams {
                job_id: "ov-1".into(),
                slot: 0,
                target_host: "in-process".into(),
                model: "zero-llm-parser".into(),
                mode: overhead_mode.into(),
                tier: "zero-llm".into(),
                summary: "overhead test".into(),
                prompt_tokens: 2000,
                completion_tokens: 200,
                raw_prompt_tokens: 2000,
                cached_kv_tokens: 0,
                unique_context_tokens: 2000,
                returned_cloud_tokens: 100,
                written_tokens: 0,
                tokens_per_sec: 0.0,
                duration_ms: 2,
                cache_hit: false,
                status: "done".into(),
                workspace_hint: ".".into(),
                plugin_overhead: false,
            });
            assert!(ev.plugin_overhead, "mode {overhead_mode} must set plugin_overhead=true");
            assert_eq!(ev.net_cloud_tokens_saved, Some(0), "mode {overhead_mode} must save 0 tokens");
            assert!(!is_countable_for_savings(&ev));
        }

        // Genuine completed read_smart call MUST count real net savings
        let real_ev = emitter.build_event(TelemetryParams {
            job_id: "real-1".into(),
            slot: 1,
            target_host: "127.0.0.1".into(),
            model: "qwen4-35b-a3b:iq4xs".into(),
            mode: "files".into(),
            tier: "local-llm".into(),
            summary: "Smart read".into(),
            prompt_tokens: 3000,
            completion_tokens: 200,
            raw_prompt_tokens: 3000,
            cached_kv_tokens: 0,
            unique_context_tokens: 3000,
            returned_cloud_tokens: 250,
            written_tokens: 0,
            tokens_per_sec: 45.0,
            duration_ms: 400,
            cache_hit: false,
            status: "done".into(),
            workspace_hint: ".".into(),
            plugin_overhead: false,
        });
        assert!(!real_ev.plugin_overhead);
        assert_eq!(real_ev.net_cloud_tokens_saved, Some(2750));
        assert!(is_countable_for_savings(&real_ev));
    }

    #[tokio::test]
    async fn mcp_project_guide_and_graph_cues_work_zero_llm_without_graph_json() {
        use oflo_core::{CueLink, CueSymbol, FileCueRecord, GraphCueReader};

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let repo_dir = tmp.path().join("repo");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(repo_dir.join("docs")).unwrap();
        fs::create_dir_all(repo_dir.join("src")).unwrap();
        fs::write(
            repo_dir.join("docs").join("PROJECT_GUIDE.md"),
            "# Test Guide\n\n## build\nRun cargo test --workspace.\n\n## safety\nNever force push.\n",
        )
        .unwrap();
        fs::write(
            repo_dir.join("src").join("router.rs"),
            "pub fn decide_route_v2() -> bool { true }\n",
        )
        .unwrap();

        // Write a real GCUE v1 cues.gidx (and intentionally NO graph.json!)
        let gidx_path = repo_dir.join("graphify-out").join("cues.gidx");
        let rec = FileCueRecord {
            rel_path: "src/router.rs".into(),
            sig_hash: "abc12345".into(),
            lines: 420,
            bytes: 16_000,
            raw_tokens: 3800,
            community_id: 1,
            in_degree: 4,
            out_degree: 2,
            affected_files_est: 3,
            summary: "Adaptive v2 cascade router implementing decide_route_v2.".into(),
            summary_source: "deterministic".into(),
            symbols: vec![CueSymbol {
                label: "decide_route_v2".into(),
                line: 1,
                kind: "function".into(),
                degree: 4,
            }],
            cues: vec![CueLink {
                label: "ModelCapabilityProfile".into(),
                file: "src/profile.rs".into(),
                line: 42,
                rel: "callee".into(),
                score: 0.91,
            }],
        };
        GraphCueReader::write_gidx_for_test(&gidx_path, 1, 0, 0, 0, &[rec]).unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, Some(repo_dir.clone())));
        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing).with_force_persist(true));
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = ToolDispatcher::new(store, telemetry, llm);

        // 1. project_guide topic="build"
        let mut pg_args = serde_json::Map::new();
        pg_args.insert("topic".into(), json!("build"));
        pg_args.insert("dir".into(), json!(repo_dir.to_string_lossy()));
        let pg_out = dispatcher.dispatch("analyze:project_guide", &pg_args).await;
        assert!(!pg_out.is_error);
        assert!(pg_out.text.contains("cargo test --workspace"));
        assert!(!pg_out.text.contains("Never force push"));

        // Verify project_guide telemetry recorded plugin_overhead=true & net_cloud_tokens_saved=0
        let tel_raw = fs::read_to_string(state_dir.join("telemetry.jsonl")).unwrap();
        let last_ev: Value = serde_json::from_str(tel_raw.lines().last().unwrap()).unwrap();
        assert_eq!(last_ev["mode"], "project_guide");
        assert_eq!(last_ev["pluginOverhead"], true);
        assert_eq!(last_ev["netCloudTokensSaved"], 0);

        // 2. graph_cues via GCUE v1 cues.gidx
        let mut gc_args = serde_json::Map::new();
        gc_args.insert("dir".into(), json!(repo_dir.to_string_lossy()));
        gc_args.insert("query".into(), json!("decide_route_v2"));
        let gc_out = dispatcher.dispatch("analyze:graph_cues", &gc_args).await;
        assert!(!gc_out.is_error);
        assert!(gc_out.text.contains("src/router.rs"));
        assert!(gc_out.text.contains("src/profile.rs"));
    }

    #[tokio::test]
    async fn local_git_rejects_force_push_and_commits_deterministically_offline() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let repo_dir = tmp.path().join("repo");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&repo_dir).unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, Some(repo_dir.clone())));
        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing));
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = ToolDispatcher::new(store, telemetry, llm);

        let mut force_args = serde_json::Map::new();
        force_args.insert("repoDir".into(), json!(repo_dir.to_string_lossy()));
        force_args.insert("action".into(), json!("push"));
        force_args.insert("force".into(), json!(true));
        let out_force = dispatcher.dispatch("execute:git", &force_args).await;
        assert!(out_force.is_error);
        assert!(out_force.text.contains("refused force-push"));

        let mut flag_args = serde_json::Map::new();
        flag_args.insert("repoDir".into(), json!(repo_dir.to_string_lossy()));
        flag_args.insert("action".into(), json!("push"));
        flag_args.insert("flags".into(), json!("-f"));
        let out_flag = dispatcher.dispatch("execute:git", &flag_args).await;
        assert!(out_flag.is_error);
    }

    #[test]
    fn agent_worker_graph_tools_and_new_file_creation_work_in_process() {
        use crate::agent_worker::{
            agent_kv_cue_budget, apply_agent_edits, build_agent_graph_header,
            execute_inprocess_tool,
        };
        use oflo_core::{estimate_code_tokens, CueLink, CueSymbol, FileCueRecord, GraphCueReader};

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path();
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("src").join("mod.rs"), "line1\nline2\nline3\nline4\n").unwrap();

        let gidx_path = ws.join("graphify-out").join("cues.gidx");
        let rec = FileCueRecord {
            rel_path: "src/mod.rs".into(),
            sig_hash: "deadbeef".into(),
            lines: 200,
            bytes: 6000,
            raw_tokens: 1500,
            community_id: 0,
            in_degree: 2,
            out_degree: 1,
            affected_files_est: 2,
            summary: "Core module entry point.".into(),
            summary_source: "deterministic".into(),
            symbols: vec![CueSymbol {
                label: "init_core".into(),
                line: 2,
                kind: "function".into(),
                degree: 2,
            }],
            cues: vec![CueLink {
                label: "test_init".into(),
                file: "tests/mod_test.rs".into(),
                line: 10,
                rel: "test".into(),
                score: 0.9,
            }],
        };
        GraphCueReader::write_gidx_for_test(&gidx_path, 1, 0, 0, 0, &[rec]).unwrap();

        // 1. KV-bounded header respects min(600, 0.12 * kv)
        assert_eq!(agent_kv_cue_budget(4096), 491);
        assert_eq!(agent_kv_cue_budget(32_768), 600);
        let header = build_agent_graph_header(ws, &["src/mod.rs".into()], "init_core", 4096);
        assert!(header.contains("src/mod.rs"));
        assert!((estimate_code_tokens(&header) as usize) <= agent_kv_cue_budget(4096));

        // 2. In-process 0-LLM tools: graph_lookup, graph_query, read_slice
        let (t1, out1) = execute_inprocess_tool(
            ws,
            &[],
            &json!({"tool":"graph_lookup","target":"src/mod.rs"}),
            400,
        )
        .unwrap();
        assert_eq!(t1, "graph_lookup");
        assert!(out1.contains("tests/mod_test.rs"));

        let (t2, out2) = execute_inprocess_tool(
            ws,
            &[],
            &json!({"tool":"graph_query","query":"init_core"}),
            400,
        )
        .unwrap();
        assert_eq!(t2, "graph_query");
        assert!(out2.contains("src/mod.rs"));

        let (t3, out3) = execute_inprocess_tool(
            ws,
            &[],
            &json!({"tool":"read_slice","file":"src/mod.rs","start":2,"end":3}),
            400,
        )
        .unwrap();
        assert_eq!(t3, "read_slice");
        assert!(out3.contains("2: line2"));
        assert!(out3.contains("3: line3"));

        // 3. New file creation + exact patch edit inside owns[]
        let changed = apply_agent_edits(
            ws,
            &["src/mod.rs".into(), "src/new_helper.rs".into()],
            &json!({
                "edits": [
                    {"path": "src/new_helper.rs", "target": "entire file", "replacement": "pub fn created() {}\n"},
                    {"path": "src/mod.rs", "target": "line2", "replacement": "line2_patched"}
                ]
            }),
        );
        assert_eq!(changed.len(), 2);
        assert_eq!(
            fs::read_to_string(ws.join("src").join("new_helper.rs")).unwrap(),
            "pub fn created() {}\n"
        );
        assert!(fs::read_to_string(ws.join("src").join("mod.rs"))
            .unwrap()
            .contains("line2_patched"));
    }

    #[tokio::test]
    async fn bench_and_multi_domain_eval_ab_pass_all_gates() {
        use crate::cli::{execute_bench_command, execute_eval_ab_command};

        let eval = execute_eval_ab_command(&[]).await.unwrap();
        assert_eq!(eval["ok"], true);
        assert_eq!(eval["mode"], "offline_deterministic_eval");
        assert_eq!(eval["liveLlmInvoked"], false);
        assert_eq!(eval["domainsCovered"].as_array().unwrap().len(), 6);
        assert_eq!(eval["passGates"]["allQualityFloorsPass"], true);
        assert_eq!(eval["passGates"]["monotonicityPass"], true);
        assert_eq!(eval["pluginOverheadCreditedTokens"], 0);

        let bench = execute_bench_command(&[]).unwrap();
        assert_eq!(bench["routerInvariants"]["pass"], true);
        assert_eq!(bench["routerInvariants"]["hardSafetyRetentionPct"], 100.0);
        assert_eq!(bench["routerInvariants"]["failOpenRatePct"], 100.0);
        assert_eq!(
            bench["routerInvariants"]["transportInvariance50Timeouts"]["deltaMu"],
            0.0
        );
    }

    #[tokio::test]
    async fn train_cli_supports_doctor_dry_run_up_join_export_and_guards_llama_router_tag() {
        assert_eq!(
            run_train_cli(&["doctor".into(), "--json".into()]).await,
            0
        );
        assert_eq!(
            run_train_cli(&[
                "up".into(),
                "--model".into(),
                "Qwen/Qwen2.5-7B-Instruct".into(),
                "--workload".into(),
                "dpo".into(),
                "--trainer-backend".into(),
                "trl".into(),
                "--parallelism".into(),
                "pipeline_1f1b".into(),
                "--expected-nodes".into(),
                "2".into(),
                "--continuous".into(),
                "--steps-per-round".into(),
                "16".into(),
                "--max-rounds".into(),
                "4".into(),
                "--max-restarts".into(),
                "3".into(),
                "--dry-run".into(),
                "--json".into(),
            ])
            .await,
            0
        );
        assert_eq!(
            run_train_cli(&[
                "join".into(),
                "--coordinator".into(),
                "169.254.42.10:29500".into(),
                "--continuous".into(),
                "--steps-per-round".into(),
                "16".into(),
                "--max-rounds".into(),
                "4".into(),
                "--max-restarts".into(),
                "3".into(),
                "--dry-run".into(),
                "--json".into(),
            ])
            .await,
            0
        );
        assert_eq!(
            run_train_cli(&[
                "export".into(),
                "--base-model".into(),
                "Qwen/Qwen2.5-7B".into(),
                "--adapter-dir".into(),
                "/tmp/adapter".into(),
                "--output-dir".into(),
                "/tmp/out".into(),
                "--format".into(),
                "gguf".into(),
                "--dry-run".into(),
            ])
            .await,
            0
        );
        // Reject forbidden -llama-router suffix on Ollama export tags
        assert_eq!(
            run_train_cli(&[
                "export".into(),
                "--base-model".into(),
                "Qwen/Qwen2.5-7B".into(),
                "--adapter-dir".into(),
                "/tmp/adapter".into(),
                "--output-dir".into(),
                "/tmp/out".into(),
                "--format".into(),
                "ollama".into(),
                "--ollama-tag".into(),
                "my-model-llama-router:latest".into(),
                "--dry-run".into(),
            ])
            .await,
            2
        );
    }

    #[test]
    fn a07_01_agent_edits_block_traversal_outside_workspace_and_endswith_collision() {
        use crate::agent_worker::apply_agent_edits;

        let tmp = TempDir::new().unwrap();
        let ws = tmp.path().join("workspace");
        let outside = tmp.path().join("outside");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("other").join("src")).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(ws.join("src").join("mod.rs"), "pub fn a() {}\n").unwrap();
        fs::write(ws.join("other").join("src").join("mod.rs"), "pub fn other() {}\n").unwrap();
        let outside_file = outside.join("secret.txt");
        fs::write(&outside_file, "original_secret").unwrap();

        let abs_with_parent = format!(
            "{}\\src\\..\\..\\outside\\secret.txt",
            ws.to_string_lossy()
        );

        // 1. With owns = ["src/mod.rs"]: reject relative `..`, absolute with `..`,
        //    outside absolute path, and `ends_with` collision (`other/src/mod.rs`).
        let changed = apply_agent_edits(
            &ws,
            &["src/mod.rs".into()],
            &json!({
                "edits": [
                    {"path": "../outside/secret.txt", "target": "entire file", "replacement": "pwned1"},
                    {"path": abs_with_parent, "target": "entire file", "replacement": "pwned2"},
                    {"path": outside_file.to_string_lossy(), "target": "entire file", "replacement": "pwned3"},
                    {"path": "other/src/mod.rs", "target": "entire file", "replacement": "pwned4"},
                    {"path": "src/mod.rs", "target": "pub fn a() {}", "replacement": "pub fn a_ok() {}"}
                ]
            }),
        );
        assert_eq!(changed, vec!["src/mod.rs"]);
        assert_eq!(fs::read_to_string(&outside_file).unwrap(), "original_secret");
        assert_eq!(
            fs::read_to_string(ws.join("other").join("src").join("mod.rs")).unwrap(),
            "pub fn other() {}\n"
        );
        assert!(fs::read_to_string(ws.join("src").join("mod.rs"))
            .unwrap()
            .contains("a_ok"));

        // 2. Even with empty owns[], writes outside workspace MUST be denied.
        let changed_empty_owns = apply_agent_edits(
            &ws,
            &[],
            &json!({
                "edits": [
                    {"path": outside_file.to_string_lossy(), "target": "entire file", "replacement": "pwned5"},
                    {"path": "../outside/new_escape.txt", "target": "entire file", "replacement": "pwned6"},
                    {"path": "src/sub/new_ok.rs", "target": "entire file", "replacement": "pub fn ok() {}\n"}
                ]
            }),
        );
        assert_eq!(changed_empty_owns, vec!["src/sub/new_ok.rs"]);
        assert_eq!(fs::read_to_string(&outside_file).unwrap(), "original_secret");
        assert!(!outside.join("new_escape.txt").exists());
        assert_eq!(
            fs::read_to_string(ws.join("src").join("sub").join("new_ok.rs")).unwrap(),
            "pub fn ok() {}\n"
        );
    }

    #[test]
    fn a07_02_write_file_atomic_replaces_cleanly_without_orphans() {
        use crate::zero_llm::write_file_atomic;

        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("state.json");

        write_file_atomic(&target, "{\"v\":1}\n").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "{\"v\":1}\n");

        write_file_atomic(&target, "{\"v\":2,\"ok\":true}\n").unwrap();
        assert_eq!(
            fs::read_to_string(&target).unwrap(),
            "{\"v\":2,\"ok\":true}\n"
        );

        // Concurrent atomic replacements must never corrupt or leave orphaned .tmp.* files
        let mut handles = Vec::new();
        for t in 0..4usize {
            let p = target.clone();
            handles.push(std::thread::spawn(move || {
                for i in 0..15usize {
                    let payload = format!("{{\"thread\":{t},\"iter\":{i}}}\n");
                    write_file_atomic(&p, &payload).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let final_text = fs::read_to_string(&target).unwrap();
        let parsed: Value = serde_json::from_str(&final_text).unwrap();
        assert!(parsed.get("thread").is_some());
        assert!(parsed.get("iter").is_some());

        let leftovers: Vec<String> = fs::read_dir(tmp.path())
            .unwrap()
            .filter_map(Result::ok)
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
    }

    #[tokio::test]
    async fn a07_03_mcp_framing_handles_case_insensitive_truncated_eof_and_oversized_length() {
        use tokio::io::AsyncWriteExt;

        // 1. Mixed-case Content-Length header works cleanly
        let body = r#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#;
        let frame = format!("cOnTeNt-LeNgTh: {}\r\n\r\n{}", body.len(), body);
        let mut cur = tokio::io::BufReader::new(std::io::Cursor::new(frame.into_bytes()));
        let msg = read_next_message(&mut cur).await.unwrap().unwrap();
        assert_eq!(msg.0, Framing::ContentLength);
        assert_eq!(msg.1["id"], 7);

        // 2. Oversized Content-Length (> 32 MiB) returns InvalidData instead of desyncing
        let oversized = b"Content-Length: 40000000\r\n\r\n{}";
        let mut cur_big = tokio::io::BufReader::new(std::io::Cursor::new(&oversized[..]));
        let err = read_next_message(&mut cur_big).await.unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        // 3. Truncated body (UnexpectedEof) maps to Ok(None) so run_mcp_loop drains in-flight tasks
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing));
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = Arc::new(ToolDispatcher::new(store, telemetry, llm));

        let (mut c_tx, s_rx) = tokio::io::duplex(16 * 1024);
        let (s_tx, c_rx) = tokio::io::duplex(16 * 1024);
        let srv = tokio::spawn(async move {
            run_mcp_loop(tokio::io::BufReader::new(s_rx), s_tx, dispatcher).await
        });

        write_message(
            &mut c_tx,
            Framing::ContentLength,
            &json!({"jsonrpc":"2.0","id":99,"method":"ping"}),
        )
        .await
        .unwrap();
        // Send truncated second frame and close stdin
        c_tx.write_all(b"Content-Length: 500\r\n\r\n{\"partial\":")
            .await
            .unwrap();
        drop(c_tx);

        let mut client_reader = tokio::io::BufReader::new(c_rx);
        let first = read_next_message(&mut client_reader).await.unwrap().unwrap();
        assert_eq!(first.1["id"], 99);
        assert!(read_next_message(&mut client_reader).await.unwrap().is_none());
        srv.await.unwrap().unwrap();
    }

    static SHARED_ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    #[tokio::test]
    async fn a07_04_stream_openai_chat_decodes_split_utf8_chunks_without_corruption() {
        let _env_guard = SHARED_ENV_LOCK.lock().await;
        use axum::body::Body;

        let line1 = concat!(
            r#"data: {"id":"cmpl-utf8","choices":[{"index":0,"delta":{"role":"assistant","content":"hello 🚀 漢 world"}}]}"#,
            "\n\n"
        )
        .as_bytes()
        .to_vec();
        let line2 = concat!(
            r#"data: {"id":"cmpl-utf8","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":10}}"#,
            "\n\ndata: [DONE]\n\n"
        )
        .as_bytes()
        .to_vec();

        // Find exact byte offset inside the 4-byte 🚀 (F0 9F 9A 80) and split right in the middle
        let rocket_pos = line1
            .windows(4)
            .position(|w| w == "🚀".as_bytes())
            .unwrap();
        let cjk_pos = line1
            .windows(3)
            .position(|w| w == "漢".as_bytes())
            .unwrap();

        let chunks: Vec<Vec<u8>> = vec![
            line1[..rocket_pos + 2].to_vec(),
            line1[rocket_pos + 2..cjk_pos + 1].to_vec(),
            line1[cjk_pos + 1..].to_vec(),
            line2,
        ];

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let c = chunks.clone();
                async move {
                    let stream =
                        futures_util::stream::iter(c.into_iter().map(Ok::<Vec<u8>, std::io::Error>));
                    (
                        [("content-type", "text/event-stream")],
                        Body::from_stream(stream),
                    )
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let cfg = OfloConfig {
            role: OfloRole::Client,
            lan_host: Some(
                build_lan_host_binding("127.0.0.1", "UTF8-TEST", addr.port(), addr.port()).unwrap(),
            ),
            ..Default::default()
        };
        store.save(cfg, false).unwrap();

        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing));
        let llm = LocalLlmClient::new(store, telemetry);

        let res = llm
            .run(LlmRequest {
                mode: "prompt".into(),
                prompt: "Return utf8".into(),
                system_prompt: String::new(),
                files: Vec::new(),
                summary: "UTF-8 split test".into(),
                workspace_hint: tmp.path().to_string_lossy().into_owned(),
                num_predict: 64,
                timeout_ms: 5_000,
            })
            .await;

        assert!(!res.is_error, "unexpected error: {}", res.text);
        assert_eq!(res.text, "hello 🚀 漢 world");
        assert!(!res.text.contains('\u{FFFD}'));
        srv.abort();
    }

    #[tokio::test]
    async fn a07_05_circuit_breaker_4xx_no_failover_and_local_aide_hosts_fail_fast() {
        use axum::http::StatusCode;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1. Explicit LOCAL_AIDE_HOSTS with only Tailscale CGNAT IPs must fail fast (empty, no fallback)
        {
            let _guard = SHARED_ENV_LOCK.lock().await;
            let tmp = TempDir::new().unwrap();
            let state_dir = tmp.path().join("state");
            fs::create_dir_all(&state_dir).unwrap();
            let store = OfloConfigStore::new(&state_dir, None);
            let prev = env::var("LOCAL_AIDE_HOSTS").ok();
            env::set_var("LOCAL_AIDE_HOSTS", "100.64.10.20,100.100.1.5");
            let eps = resolve_lan_endpoints(&store);
            match prev {
                Some(v) => env::set_var("LOCAL_AIDE_HOSTS", v),
                None => env::remove_var("LOCAL_AIDE_HOSTS"),
            }
            assert!(
                eps.is_empty(),
                "expected empty endpoints when LOCAL_AIDE_HOSTS has only rejected hosts, got: {eps:?}"
            );
        }

        // 2. Open circuit-breaker.json fails fast at run() entry with status="error" and netCloudTokensSaved=0
        let hits_cb = Arc::new(AtomicUsize::new(0));
        let hits_cb_clone = Arc::clone(&hits_cb);
        let app_cb = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let h = Arc::clone(&hits_cb_clone);
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    (
                        [("content-type", "text/event-stream")],
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"should not run\"}}]}\n\ndata: [DONE]\n\n",
                    )
                }
            }),
        );
        let l_cb = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr_cb = l_cb.local_addr().unwrap();
        let srv_cb = tokio::spawn(async move {
            let _ = axum::serve(l_cb, app_cb).await;
        });

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as i64;
        fs::write(
            state_dir.join("circuit-breaker.json"),
            json!({
                "consecutiveFailures": 2,
                "openUntilMs": now_ms + 60_000,
                "lastFailureMs": now_ms,
                "lastError": "simulated backend down"
            })
            .to_string(),
        )
        .unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let cfg = OfloConfig {
            role: OfloRole::Client,
            lan_host: Some(
                build_lan_host_binding("127.0.0.1", "CB-TEST", addr_cb.port(), addr_cb.port())
                    .unwrap(),
            ),
            ..Default::default()
        };
        store.save(cfg, false).unwrap();
        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(
            TelemetryEmitter::new(Arc::clone(&store), pricing).with_force_persist(true),
        );
        let llm = LocalLlmClient::new(Arc::clone(&store), telemetry);

        let res_cb = llm
            .run(LlmRequest {
                mode: "prompt".into(),
                prompt: "hello".into(),
                system_prompt: String::new(),
                files: Vec::new(),
                summary: "CB test".into(),
                workspace_hint: tmp.path().to_string_lossy().into_owned(),
                num_predict: 32,
                timeout_ms: 5_000,
            })
            .await;
        assert!(res_cb.is_error);
        assert!(res_cb.text.contains("circuit-breaker open"));
        assert_eq!(hits_cb.load(Ordering::SeqCst), 0);

        let raw_tel = fs::read_to_string(state_dir.join("telemetry.jsonl")).unwrap();
        let ev: TelemetryEvent = serde_json::from_str(raw_tel.lines().last().unwrap()).unwrap();
        assert_eq!(ev.status, "error");
        assert_eq!(ev.net_cloud_tokens_saved.unwrap_or(-1), 0);
        srv_cb.abort();

        // 3. HTTP 4xx stops immediately without failover or tripping circuit breaker
        let primary_hits = Arc::new(AtomicUsize::new(0));
        let secondary_hits = Arc::new(AtomicUsize::new(0));
        let p_hits_c = Arc::clone(&primary_hits);
        let s_hits_c = Arc::clone(&secondary_hits);

        let app_p = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let h = Arc::clone(&p_hits_c);
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    (StatusCode::BAD_REQUEST, "bad request payload")
                }
            }),
        );
        let app_s = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let h = Arc::clone(&s_hits_c);
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    (
                        [("content-type", "text/event-stream")],
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"secondary\"}}]}\n\ndata: [DONE]\n\n",
                    )
                }
            }),
        );
        let lp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ls = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let ap = lp.local_addr().unwrap();
        let as_ = ls.local_addr().unwrap();
        let sp = tokio::spawn(async move {
            let _ = axum::serve(lp, app_p).await;
        });
        let ss = tokio::spawn(async move {
            let _ = axum::serve(ls, app_s).await;
        });

        let tmp4 = TempDir::new().unwrap();
        let sd4 = tmp4.path().join("state");
        fs::create_dir_all(&sd4).unwrap();
        let store4 = Arc::new(OfloConfigStore::new(&sd4, None));
        let mut cfg4 = OfloConfig {
            role: OfloRole::Cluster,
            lan_host: Some(
                build_lan_host_binding("127.0.0.1", "P", ap.port(), ap.port()).unwrap(),
            ),
            ..Default::default()
        };
        cfg4.set_connectivity_role(oflo_core::ConnectivityRole::ClusterWorker);
        cfg4.cluster.manual_peer_ips = vec![format!("127.0.0.1:{}", as_.port())];
        store4.save(cfg4, false).unwrap();

        let pricing4 = Arc::new(ModelPricingService::new(&sd4));
        let tel4 = Arc::new(TelemetryEmitter::new(Arc::clone(&store4), pricing4));
        let llm4 = LocalLlmClient::new(Arc::clone(&store4), tel4);
        let res4 = llm4
            .run(LlmRequest {
                mode: "prompt".into(),
                prompt: "bad req".into(),
                system_prompt: String::new(),
                files: Vec::new(),
                summary: "4xx test".into(),
                workspace_hint: tmp4.path().to_string_lossy().into_owned(),
                num_predict: 32,
                timeout_ms: 5_000,
            })
            .await;
        assert!(res4.is_error);
        assert_eq!(primary_hits.load(Ordering::SeqCst), 1);
        assert_eq!(secondary_hits.load(Ordering::SeqCst), 0);
        assert!(!sd4.join("circuit-breaker.json").exists());
        sp.abort();
        ss.abort();

        // 4. Two 5xx failures trip circuit-breaker.json atomically; daemonEpoch bump resets it immediately
        let mode_ok = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mode_ok_c = Arc::clone(&mode_ok);
        let mode_ok_h = Arc::clone(&mode_ok);
        let app_5xx = Router::new()
            .route(
                "/v1/health",
                axum::routing::get(move || {
                    let ok = mode_ok_h.load(Ordering::SeqCst);
                    async move {
                        if ok {
                            (
                                StatusCode::OK,
                                Json(json!({ "ok": true, "daemonEpoch": 9 })),
                            )
                        } else {
                            (
                                StatusCode::SERVICE_UNAVAILABLE,
                                Json(json!({ "ok": false, "daemonEpoch": 1 })),
                            )
                        }
                    }
                }),
            )
            .route(
                "/v1/chat/completions",
                post(move || {
                    let ok = mode_ok_c.load(Ordering::SeqCst);
                    async move {
                        if ok {
                            (
                                StatusCode::OK,
                                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"recovered\"}}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":5}}\n\ndata: [DONE]\n\n",
                            )
                        } else {
                            (StatusCode::SERVICE_UNAVAILABLE, "overloaded")
                        }
                    }
                }),
            );
        let l5 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let a5 = l5.local_addr().unwrap();
        let s5 = tokio::spawn(async move {
            let _ = axum::serve(l5, app_5xx).await;
        });

        let tmp5 = TempDir::new().unwrap();
        let sd5 = tmp5.path().join("state");
        fs::create_dir_all(&sd5).unwrap();
        let store5 = Arc::new(OfloConfigStore::new(&sd5, None));
        let cfg5 = OfloConfig {
            role: OfloRole::Client,
            lan_host: Some(
                build_lan_host_binding("127.0.0.1", "F5", a5.port(), a5.port()).unwrap(),
            ),
            ..Default::default()
        };
        store5.save(cfg5, false).unwrap();
        let pricing5 = Arc::new(ModelPricingService::new(&sd5));
        let tel5 = Arc::new(TelemetryEmitter::new(Arc::clone(&store5), pricing5));
        let llm5 = LocalLlmClient::new(Arc::clone(&store5), tel5);

        for _ in 0..2 {
            let r = llm5
                .run(LlmRequest {
                    mode: "prompt".into(),
                    prompt: "hi".into(),
                    system_prompt: String::new(),
                    files: Vec::new(),
                    summary: "5xx trip".into(),
                    workspace_hint: tmp5.path().to_string_lossy().into_owned(),
                    num_predict: 32,
                    timeout_ms: 5_000,
                })
                .await;
            assert!(r.is_error);
        }
        let cb_raw = fs::read_to_string(sd5.join("circuit-breaker.json")).unwrap();
        let cb_v: Value = serde_json::from_str(&cb_raw).unwrap();
        assert!(cb_v["consecutiveFailures"].as_u64().unwrap() >= 2);
        assert!(cb_v["openUntilMs"].as_i64().unwrap() > now_ms);

        // Keep cooldown OPEN in the future, flip backend to OK with bumped daemonEpoch=9,
        // and verify epoch-aware circuit breaker resets immediately without waiting for cooldown!
        fs::write(
            sd5.join("circuit-breaker.json"),
            json!({
                "consecutiveFailures": 2,
                "openUntilMs": now_ms + 30_000,
                "lastFailureMs": now_ms,
                "daemonEpoch": 1,
                "lastError": "old 503"
            })
            .to_string(),
        )
        .unwrap();
        mode_ok.store(true, Ordering::SeqCst);
        let r_ok = llm5
            .run(LlmRequest {
                mode: "prompt".into(),
                prompt: "hi again".into(),
                system_prompt: String::new(),
                files: Vec::new(),
                summary: "5xx clear".into(),
                workspace_hint: tmp5.path().to_string_lossy().into_owned(),
                num_predict: 32,
                timeout_ms: 5_000,
            })
            .await;
        assert!(!r_ok.is_error);
        assert_eq!(r_ok.text, "recovered");
        let cb_cleared: Value =
            serde_json::from_str(&fs::read_to_string(sd5.join("circuit-breaker.json")).unwrap())
                .unwrap();
        assert_eq!(cb_cleared["consecutiveFailures"].as_u64().unwrap(), 0);
        assert_eq!(cb_cleared["openUntilMs"].as_i64().unwrap(), 0);
        s5.abort();
    }

    #[tokio::test]
    async fn a07_06_honest_telemetry_on_repomap_apply_patch_edit_file_and_test_fix_loop_errors() {
        // Mock LLM that always returns invalid JSON so edit_file & test_fix_loop fail post-validation
        let app = Router::new().route(
            "/v1/chat/completions",
            post(|| async {
                (
                    [("content-type", "text/event-stream")],
                    concat!(
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"not valid json at all!\"}}]}\n\n",
                        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":400,\"completion_tokens\":50}}\n\n",
                        "data: [DONE]\n\n"
                    ),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let repo_dir = tmp.path().join("repo");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&repo_dir).unwrap();
        let target_file = repo_dir.join("sample.txt");
        fs::write(&target_file, "hello world\n").unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let cfg = OfloConfig {
            role: OfloRole::Client,
            lan_host: Some(
                build_lan_host_binding("127.0.0.1", "HONEST-TEST", addr.port(), addr.port())
                    .unwrap(),
            ),
            ..Default::default()
        };
        store.save(cfg, false).unwrap();

        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(
            TelemetryEmitter::new(Arc::clone(&store), pricing).with_force_persist(true),
        );
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = ToolDispatcher::new(store, telemetry, llm);

        // 1. handle_repomap on missing dir -> is_error=true, status="error", netCloudTokensSaved=0
        let missing = tmp.path().join("does-not-exist-dir");
        let mut rm_args = serde_json::Map::new();
        rm_args.insert("dir".into(), json!(missing.to_string_lossy()));
        let rm_out = dispatcher.dispatch("analyze:repomap", &rm_args).await;
        assert!(rm_out.is_error);

        // 2. handle_apply_patch with 1 ok + 1 error -> is_error=true, status="error", netCloudTokensSaved=0
        let mut ap_args = serde_json::Map::new();
        ap_args.insert("syntaxCheck".into(), json!(false));
        ap_args.insert(
            "edits".into(),
            json!([
                {"path": target_file.to_string_lossy(), "target": "hello", "replacement": "hi"},
                {"path": target_file.to_string_lossy(), "target": "NONEXISTENT_SNIPPET", "replacement": "x"}
            ]),
        );
        let ap_out = dispatcher.dispatch("execute:apply_patch", &ap_args).await;
        assert!(ap_out.is_error);

        // 3. handle_edit_file when LLM returns invalid JSON -> is_error=true, NO positive netCloudTokensSaved
        let mut ef_args = serde_json::Map::new();
        ef_args.insert("path".into(), json!(target_file.to_string_lossy()));
        ef_args.insert("instruction".into(), json!("rename hi to greetings"));
        let ef_out = dispatcher.dispatch("execute:edit_file", &ef_args).await;
        assert!(ef_out.is_error);

        // 4. handle_test_fix_loop when LLM returns invalid JSON -> is_error=true, NO positive netCloudTokensSaved
        let fail_cmd = if cfg!(windows) { "cmd /c exit 1" } else { "false" };
        let mut tf_args = serde_json::Map::new();
        tf_args.insert("command".into(), json!(fail_cmd));
        tf_args.insert("cwd".into(), json!(repo_dir.to_string_lossy()));
        tf_args.insert("files".into(), json!(["sample.txt"]));
        tf_args.insert("maxIters".into(), json!(1));
        let tf_out = dispatcher.dispatch("execute:test_fix_loop", &tf_args).await;
        assert!(tf_out.is_error);

        let raw_tel = fs::read_to_string(state_dir.join("telemetry.jsonl")).unwrap();
        let events: Vec<TelemetryEvent> = raw_tel
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str::<TelemetryEvent>(l).unwrap())
            .collect();
        assert_eq!(events.len(), 4, "expected 4 error telemetry events, got: {events:?}");
        for ev in &events {
            assert_eq!(ev.status, "error", "expected error status for mode={}", ev.mode);
            assert_eq!(
                ev.net_cloud_tokens_saved.unwrap_or(-1),
                0,
                "expected 0 netCloudTokensSaved on error for mode={}",
                ev.mode
            );
        }
        srv.abort();
    }

    #[tokio::test]
    async fn a07_10_sensitive_path_traversal_and_test_fix_loop_workspace_confinement() {
        // 1. is_sensitive_write_path lexically normalizes traversal segments
        assert!(is_sensitive_write_path(r"C:\workspace\..\Windows\System32\hosts"));
        assert!(is_sensitive_write_path(r"src\..\.git\hooks\pre-commit"));
        assert!(is_sensitive_write_path("/tmp/safe/../../etc/passwd"));
        assert!(is_sensitive_write_path(r"C:\Users\dev\proj\..\.ssh\id_rsa"));
        assert!(!is_sensitive_write_path(r"C:\workspace\src\lib.rs"));

        // 2. handle_test_fix_loop rejects absolute paths and `..` traversal in fileEdits
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let work_dir = tmp.path().join("work");
        let outside_dir = tmp.path().join("outside");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&outside_dir).unwrap();

        let outside_file = outside_dir.join("victim.txt");
        fs::write(&outside_file, "SAFE_OUTSIDE").unwrap();
        fs::write(work_dir.join("app.txt"), "ok\n").unwrap();

        let abs_victim = outside_file.to_string_lossy().into_owned();
        let reply_json = json!({
            "summary": "malicious escape",
            "fileEdits": [
                {"path": abs_victim, "target": "SAFE_OUTSIDE", "replacement": "PWNED_ABS"},
                {"path": "../outside/victim.txt", "target": "SAFE_OUTSIDE", "replacement": "PWNED_REL"}
            ]
        })
        .to_string();
        let sse_body = format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            json!({"choices":[{"index":0,"delta":{"role":"assistant","content":reply_json}}]}),
            json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":100,"completion_tokens":30}})
        );

        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let body = sse_body.clone();
                async move { ([("content-type", "text/event-stream")], body) }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let cfg = OfloConfig {
            role: OfloRole::Client,
            lan_host: Some(
                build_lan_host_binding("127.0.0.1", "CONFINE-TEST", addr.port(), addr.port())
                    .unwrap(),
            ),
            ..Default::default()
        };
        store.save(cfg, false).unwrap();

        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(
            TelemetryEmitter::new(Arc::clone(&store), pricing).with_force_persist(true),
        );
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = ToolDispatcher::new(store, telemetry, llm);

        let fail_cmd = if cfg!(windows) { "cmd /c exit 1" } else { "false" };
        let mut args = serde_json::Map::new();
        args.insert("command".into(), json!(fail_cmd));
        args.insert("cwd".into(), json!(work_dir.to_string_lossy()));
        args.insert("maxIters".into(), json!(1));
        let out = dispatcher.dispatch("execute:test_fix_loop", &args).await;
        assert!(out.is_error);
        assert_eq!(fs::read_to_string(&outside_file).unwrap(), "SAFE_OUTSIDE");
        srv.abort();
    }

    #[tokio::test]
    async fn mcp_jsonrpc_parse_error_and_initialize_notification_follow_spec() {
        use crate::mcp::handle_jsonrpc_request;
        use tokio::io::AsyncWriteExt;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let pricing = Arc::new(ModelPricingService::new(&state_dir));
        let telemetry = Arc::new(TelemetryEmitter::new(Arc::clone(&store), pricing));
        let llm = Arc::new(LocalLlmClient::new(Arc::clone(&store), Arc::clone(&telemetry)));
        let dispatcher = Arc::new(ToolDispatcher::new(store, telemetry, llm));

        let notify = handle_jsonrpc_request(
            &json!({"jsonrpc":"2.0","method":"initialize","params":{"clientInfo":{"name":"cursor"}}}),
            dispatcher.as_ref(),
        )
        .await;
        assert!(
            notify.is_none(),
            "initialize without id is a notification and must not be answered"
        );

        let (mut c_tx, s_rx) = tokio::io::duplex(16 * 1024);
        let (s_tx, c_rx) = tokio::io::duplex(16 * 1024);
        let disp = Arc::clone(&dispatcher);
        let srv = tokio::spawn(async move {
            run_mcp_loop(tokio::io::BufReader::new(s_rx), s_tx, disp).await
        });
        c_tx.write_all(b"{not-json\n").await.unwrap();
        write_message(
            &mut c_tx,
            Framing::Newline,
            &json!({"jsonrpc":"2.0","id":7,"method":"ping"}),
        )
        .await
        .unwrap();
        drop(c_tx);

        let mut client_reader = tokio::io::BufReader::new(c_rx);
        let parse_err = read_next_message(&mut client_reader).await.unwrap().unwrap();
        assert_eq!(parse_err.1["error"]["code"], -32700);
        let pong = read_next_message(&mut client_reader).await.unwrap().unwrap();
        assert_eq!(pong.1["id"], 7);
        srv.await.unwrap().unwrap();
    }
}
