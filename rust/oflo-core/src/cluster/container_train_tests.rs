use super::*;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use std::convert::Infallible;
use std::net::Ipv4Addr;
use tempfile::TempDir;

#[test]
fn hardware_vendor_classifier_and_runtime_matrix_cover_all_backends_and_oses() {
    assert_eq!(classify_gpu_vendor_name("NVIDIA GeForce RTX 5080"), HardwareBackend::Cuda);
    assert_eq!(classify_gpu_vendor_name("RTX PRO 4000 Blackwell"), HardwareBackend::Cuda);
    assert_eq!(classify_gpu_vendor_name("AMD Radeon RX 7900 XTX"), HardwareBackend::Rocm);
    assert_eq!(classify_gpu_vendor_name("AMD Instinct MI300X"), HardwareBackend::Rocm);
    assert_eq!(classify_gpu_vendor_name("Intel Arc A770"), HardwareBackend::Xpu);
    assert_eq!(classify_gpu_vendor_name("Apple M4 Max"), HardwareBackend::Mps);
    assert_eq!(classify_gpu_vendor_name("Generic CPU"), HardwareBackend::Cpu);

    // Windows + CUDA + Docker -> DockerNat + --gpus all
    let (mode, flags, reason) =
        select_runtime_mode("windows", HardwareBackend::Cuda, true, true, true, false);
    assert_eq!(mode, ContainerRuntimeMode::DockerNat);
    assert_eq!(flags, vec!["--gpus", "all"]);
    assert!(reason.is_none());

    // Linux + ROCm + Docker -> DockerHost + /dev/kfd + /dev/dri
    let (mode, flags, reason) =
        select_runtime_mode("linux", HardwareBackend::Rocm, true, true, true, false);
    assert_eq!(mode, ContainerRuntimeMode::DockerHost);
    assert!(flags.contains(&"--device=/dev/kfd".to_string()));
    assert!(flags.contains(&"--device=/dev/dri".to_string()));
    assert!(reason.is_none());

    // macOS + MPS -> always Native fallback even if Docker is installed
    let (mode, flags, reason) =
        select_runtime_mode("macos", HardwareBackend::Mps, true, false, false, false);
    assert_eq!(mode, ContainerRuntimeMode::Native);
    assert!(flags.is_empty());
    assert!(reason.unwrap().contains("MPS"));

    // Docker unavailable -> Native fallback
    let (mode, _, reason) =
        select_runtime_mode("windows", HardwareBackend::Cuda, false, false, false, false);
    assert_eq!(mode, ContainerRuntimeMode::Native);
    assert!(reason.unwrap().contains("Docker daemon"));
}

#[test]
fn physical_nic_ranking_prefers_direct_ethernet_over_lan_over_wifi_and_strips_virtual_vpn() {
    let mk = |ip: [u8; 4], lc: LinkClass, speed: u64, name: &str, desc: &str| ClusterLanInterface {
        iface: lan_policy::LocalLanInterface {
            address: Ipv4Addr::from(ip),
            broadcast: Ipv4Addr::new(ip[0], ip[1], ip[2], 255),
            link_class: lc,
            link_speed_mbps: speed,
        },
        adapter_name: name.to_string(),
        description: desc.to_string(),
        is_link_local: ip[0] == 169 && ip[1] == 254,
    };

    let ifaces = vec![
        mk([100, 64, 1, 5], LinkClass::WiredEthernet, 1000, "Tailscale", "Tailscale Tunnel"),
        mk([172, 17, 0, 1], LinkClass::WiredEthernet, 10000, "docker0", "Docker Bridge"),
        mk([172, 24, 16, 1], LinkClass::WiredEthernet, 10000, "vEthernet (WSL)", "Hyper-V Virtual Ethernet"),
        mk([192, 168, 1, 50], LinkClass::Wifi, 866, "Wi-Fi", "Intel Wi-Fi 6E"),
        mk([192, 168, 1, 20], LinkClass::WiredEthernet, 1000, "Ethernet", "Realtek PCIe GbE"),
        mk([169, 254, 42, 10], LinkClass::WiredEthernet, 2500, "Ethernet 2", "Intel I225-V 2.5GbE"),
        mk([169, 254, 99, 5], LinkClass::Wifi, 866, "Wi-Fi 2", "Bogus WiFi APIPA"),
    ];

    let ranked = rank_physical_nics_from(&ifaces);
    assert_eq!(ranked.len(), 3, "Expected only 3 physical NICs, got {ranked:?}");
    assert_eq!(ranked[0].ip, "169.254.42.10");
    assert_eq!(ranked[0].link_class, PhysicalLinkRank::DirectEthernet);
    assert_eq!(ranked[1].ip, "192.168.1.20");
    assert_eq!(ranked[1].link_class, PhysicalLinkRank::LanEthernet);
    assert_eq!(ranked[2].ip, "192.168.1.50");
    assert_eq!(ranked[2].link_class, PhysicalLinkRank::Wifi);
}

#[test]
fn firewall_parsers_detect_missing_public_profile_on_windows_and_check_linux_ufw() {
    let win_private_only = "\
Rule Name:                            Oflo Train
Enabled:                              Yes
Direction:                            In
Profiles:                             Private
Action:                               Allow
Protocol:                             TCP
LocalPort:                            29500-29520
";
    let rep = evaluate_windows_firewall_rules(win_private_only, &[29500, 29510, 29520]);
    assert!(!rep.ok, "Private-only rule MUST fail because Direct Ethernet uses Public profile");
    assert_eq!(rep.checked_ports.len(), 3);
    assert!(rep.checked_ports.iter().all(|p| p.private_profile_allowed == Some(true)));
    assert!(rep.checked_ports.iter().all(|p| p.public_profile_allowed == Some(false)));
    assert_eq!(rep.remediation_commands.len(), 3);

    let win_both = "\
Rule Name:                            Oflo Train Both
Enabled:                              Yes
Direction:                            In
Profiles:                             Private,Public
Action:                               Allow
Protocol:                             TCP
LocalPort:                            29500,29510,29520
";
    let rep_ok = evaluate_windows_firewall_rules(win_both, &[29500, 29510, 29520]);
    assert!(rep_ok.ok);
    assert!(rep_ok.warnings.is_empty());

    let ufw_ok = evaluate_linux_ufw_output(
        "Status: active\n29500:29520/tcp ALLOW Anywhere\n",
        &[29500, 29510, 29520],
    );
    assert!(ufw_ok.ok);

    let ufw_missing = evaluate_linux_ufw_output(
        "Status: active\n22/tcp ALLOW Anywhere\n",
        &[29500, 29510, 29520],
    );
    assert!(!ufw_missing.ok);
    assert_eq!(ufw_missing.remediation_commands.len(), 3);
}

#[test]
fn launch_spec_enforces_fixed_ports_env_file_secret_and_outbound_only_n2_workers() {
    let tmp = TempDir::new().unwrap();
    let token_file = tmp.path().join("cluster.env");
    let secret = "deadbeef0123456789abcdef01234567";
    write_private_token_env_file(&token_file, secret).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&token_file).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "cluster token env-file must be owner-only");
    }

    // Coordinator Docker NAT spec
    let coord_req = ContainerLaunchRequest {
        run_id: "run-42".into(),
        role: ContainerLaunchRole::Coordinator,
        node_id: "coord-0".into(),
        model_id: "Qwen/Qwen2.5-7B-Instruct".into(),
        workload: "grpo".into(),
        trainer_backend: "llama-factory".into(),
        parallelism_mode: "pipelineModelParallel".into(),
        expected_nodes: 2,
        require_cluster: true,
        allow_degraded: true, // MUST be suppressed because require_cluster=true!
        advertise_ip: "169.254.42.10".into(),
        coordinator_endpoint: None,
        control_port: 29500,
        tensor_port: 29510,
        telemetry_port: 29520,
        host_pid: 4242,
        token_env_file: token_file.clone(),
        oflo_state_dir: tmp.path().join("state"),
        hf_cache_dir: tmp.path().join("hf"),
        output_dir: tmp.path().join("out"),
        dataset_path: None,
        reward_plugin: Some("math_exact".into()),
        steps: Some(20),
        max_seq_len: Some(2048),
        diloco_sync_steps: None,
        hardware_backend: HardwareBackend::Cuda,
        runtime_mode: ContainerRuntimeMode::DockerNat,
        image_tag: DEFAULT_IMAGE_CUDA.into(),
        training_cluster_src_dir: None,
        native_python_exe: None,
        loop_config: ContainerTrainLaunchConfig::finite(),
    };
    let coord_spec = build_container_launch_spec(&coord_req);
    assert_eq!(coord_spec.program, "docker");
    assert_eq!(coord_spec.published_ports, vec![29500, 29510, 29520]);
    assert!(coord_spec.args.contains(&"--gpus".to_string()));
    assert!(coord_spec.args.contains(&"--env-file".to_string()));
    assert!(coord_spec.args.contains(&"--host-pid".to_string()));
    assert!(coord_spec.args.contains(&"4242".to_string()));
    assert!(coord_spec.args.contains(&"llama_factory".to_string()));
    assert!(coord_spec.args.contains(&"pipeline_1f1b".to_string()));
    assert!(!coord_spec.args.contains(&"--allow-degraded".to_string()));
    assert!(
        !coord_spec.args.iter().any(|a| a.contains(secret)),
        "Raw cluster secret MUST NEVER appear on CLI argv!"
    );

    // N=2 Worker Docker NAT spec -> ZERO inbound published ports!
    let mut worker_n2 = coord_req.clone();
    worker_n2.role = ContainerLaunchRole::Worker;
    worker_n2.node_id = "worker-1".into();
    worker_n2.coordinator_endpoint = Some("169.254.42.10:29500".into());
    let w2_spec = build_container_launch_spec(&worker_n2);
    assert!(w2_spec.published_ports.is_empty());
    assert!(!w2_spec.args.contains(&"-p".to_string()));

    // N=3 Pipeline Worker Docker NAT spec -> publishes ONLY :29510!
    let mut worker_n3 = worker_n2.clone();
    worker_n3.expected_nodes = 3;
    let w3_spec = build_container_launch_spec(&worker_n3);
    assert_eq!(w3_spec.published_ports, vec![29510]);
    assert!(w3_spec.args.contains(&"29510:29510".to_string()));
}

#[test]
fn fsm_enforces_drain_before_launch_double_start_rejection_and_stale_epoch_fencing() {
    let mut fsm = ContainerTrainFsm::new();
    assert_eq!(fsm.state(), ContainerTrainState::Idle);

    let ep1 = fsm.begin_run("run-1").expect("begin run-1");
    assert_eq!(ep1, 1);
    assert_eq!(fsm.state(), ContainerTrainState::Preflight);

    // Double start MUST fail
    assert!(matches!(
        fsm.begin_run("run-2"),
        Err(FsmTransitionError::AlreadyActive { .. })
    ));

    // Skipping DrainingInference directly to Launching MUST be rejected!
    assert!(matches!(
        fsm.transition(ep1, ContainerTrainState::Launching, "skip_drain"),
        Err(FsmTransitionError::IllegalTransition {
            from: ContainerTrainState::Preflight,
            to: ContainerTrainState::Launching
        })
    ));

    // Legal sequence: Preflight -> DrainingInference -> Launching -> Running -> Completed
    fsm.transition(ep1, ContainerTrainState::DrainingInference, "drain")
        .unwrap();
    fsm.transition(ep1, ContainerTrainState::Launching, "launch")
        .unwrap();
    fsm.transition(ep1, ContainerTrainState::Running, "running")
        .unwrap();

    // Stale epoch rejected
    assert!(matches!(
        fsm.transition(ep1 + 99, ContainerTrainState::Completed, "stale"),
        Err(FsmTransitionError::StaleEpoch { .. })
    ));

    fsm.transition(ep1, ContainerTrainState::Completed, "done")
        .unwrap();

    // New run increments epoch and fences old epoch
    let ep2 = fsm.begin_run("run-2").unwrap();
    assert_eq!(ep2, 2);
    assert!(matches!(
        fsm.transition(ep1, ContainerTrainState::Failed, "stale_ep1"),
        Err(FsmTransitionError::StaleEpoch {
            expected: 2,
            provided: 1
        })
    ));
}

#[tokio::test]
async fn orchestrator_drains_all_nodes_before_launch_prevents_concurrent_double_start_and_raii_restores_on_failure() {
    let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    struct RecordingDrainHooks {
        events: Arc<Mutex<Vec<String>>>,
    }
    impl InferenceDrainHooks for RecordingDrainHooks {
        fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                tokio::time::sleep(Duration::from_millis(15)).await;
                ev.lock().unwrap().push("drain:coordinator".into());
                InferenceDrainResult {
                    node_id: "coord-0".into(),
                    target_ip: Some("127.0.0.1".into()),
                    ok: true,
                    stopped_processes: vec!["ollama.exe".into(), "llama-server.exe".into()],
                    vram_free_mb_after: Some(15_800),
                    error: None,
                }
            })
        }
        fn drain_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                tokio::time::sleep(Duration::from_millis(10)).await;
                ev.lock().unwrap().push(format!("drain:{}", target.node_id));
                InferenceDrainResult {
                    node_id: target.node_id,
                    target_ip: Some(target.peer_ip),
                    ok: true,
                    stopped_processes: vec!["rpc-server.exe".into()],
                    vram_free_mb_after: Some(11_900),
                    error: None,
                }
            })
        }
        fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push("restore:coordinator".into());
                Ok(())
            })
        }
        fn restore_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push(format!("restore:{}", target.node_id));
                Ok(())
            })
        }
    }

    struct RecordingLauncher {
        events: Arc<Mutex<Vec<String>>>,
        fail_launch: AtomicBool,
    }
    impl ContainerProcessLauncher for RecordingLauncher {
        fn launch(
            &self,
            _spec: &ContainerLaunchSpec,
            _log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            self.events.lock().unwrap().push("launch:container".into());
            if self.fail_launch.load(Ordering::SeqCst) {
                return Err("simulated docker start failure".into());
            }
            Ok(None)
        }
        fn cleanup_container(&self, cname: &str) {
            self.events.lock().unwrap().push(format!("cleanup:{cname}"));
        }
    }

    let tmp = TempDir::new().unwrap();
    let launcher = Arc::new(RecordingLauncher {
        events: Arc::clone(&events),
        fail_launch: AtomicBool::new(false),
    });
    let orch = Arc::new(ContainerTrainOrchestrator::new(
        Arc::new(RecordingDrainHooks {
            events: Arc::clone(&events),
        }),
        Arc::clone(&launcher) as Arc<dyn ContainerProcessLauncher>,
        true,
    ));

    let mk_req = |run_id: &str| ContainerLaunchRequest {
        run_id: run_id.into(),
        role: ContainerLaunchRole::Coordinator,
        node_id: "coord-0".into(),
        model_id: "Qwen/Qwen2.5-0.5B".into(),
        workload: "sft".into(),
        trainer_backend: "native".into(),
        parallelism_mode: "auto".into(),
        expected_nodes: 2,
        require_cluster: true,
        allow_degraded: false,
        advertise_ip: "169.254.42.10".into(),
        coordinator_endpoint: None,
        control_port: 29500,
        tensor_port: 29510,
        telemetry_port: 29520,
        host_pid: std::process::id(),
        token_env_file: tmp.path().join(format!("{run_id}.env")),
        oflo_state_dir: tmp.path().join("state"),
        hf_cache_dir: tmp.path().join("hf"),
        output_dir: tmp.path().join("out"),
        dataset_path: None,
        reward_plugin: None,
        steps: Some(10),
        max_seq_len: None,
        diloco_sync_steps: None,
        hardware_backend: HardwareBackend::Cuda,
        runtime_mode: ContainerRuntimeMode::DockerNat,
        image_tag: DEFAULT_IMAGE_CUDA.into(),
        training_cluster_src_dir: None,
        native_python_exe: None,
        loop_config: ContainerTrainLaunchConfig::finite(),
    };
    let workers = vec![WorkerDrainTarget {
        node_id: "worker-1".into(),
        peer_ip: "169.254.42.11".into(),
        port: 11438,
        bearer_token: "tok".into(),
    }];

    // Concurrent double-start race: EXACTLY ONE succeeds, the other fails with AlreadyActive!
    let (r1, r2) = tokio::join!(
        orch.start_run(mk_req("run-a"), generate_cluster_token_hex(), workers.clone(), None),
        orch.start_run(mk_req("run-b"), generate_cluster_token_hex(), workers.clone(), None),
    );
    assert!(r1.is_ok() ^ r2.is_ok(), "Exactly one concurrent start must succeed: r1={r1:?}, r2={r2:?}");

    // Verify strict ordering: BOTH coordinator and worker drained BEFORE launch!
    {
        let ev = events.lock().unwrap();
        let launch_idx = ev.iter().position(|e| e == "launch:container").unwrap();
        let coord_drain_idx = ev.iter().position(|e| e == "drain:coordinator").unwrap();
        let worker_drain_idx = ev.iter().position(|e| e == "drain:worker-1").unwrap();
        assert!(coord_drain_idx < launch_idx);
        assert!(worker_drain_idx < launch_idx);
    }

    // Stop restores coordinator + worker inference cleanly
    let (stopped, warns) = orch.stop_run("test_stop").await;
    assert!(stopped);
    assert!(warns.is_empty());
    {
        let ev = events.lock().unwrap();
        assert!(ev.iter().any(|e| e == "restore:coordinator"));
        assert!(ev.iter().any(|e| e == "restore:worker-1"));
    }

    // Launch failure MUST automatically RAII-restore drained nodes!
    events.lock().unwrap().clear();
    launcher.fail_launch.store(true, Ordering::SeqCst);
    let err = orch
        .start_run(mk_req("run-fail"), generate_cluster_token_hex(), workers, None)
        .await
        .unwrap_err();
    assert!(err.contains("simulated docker start failure"));
    assert_eq!(orch.snapshot().state, ContainerTrainState::Failed);
    {
        let ev = events.lock().unwrap();
        assert!(ev.iter().any(|e| e == "restore:coordinator"));
        assert!(ev.iter().any(|e| e == "restore:worker-1"));
    }
}

#[tokio::test]
async fn sse_telemetry_subscriber_bridges_live_events_and_loud_errors_to_training_status_json() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();

    let snap1 = serde_json::json!({
        "timestamp_utc": "2026-12-27T01:25:00Z",
        "run_id": "run-sse-1",
        "state": "running",
        "parallelism_mode": "pipeline_1f1b",
        "workload": "grpo",
        "trainer_backend": "native",
        "step": 4,
        "total_steps": 20,
        "loss": 1.42,
        "eval_loss": 1.38,
        "grad_norm": 0.65,
        "learning_rate": 0.00002,
        "tokens_per_sec": 312.5,
        "workload_metrics": {
            "grpo_mean_reward": 0.78,
            "grpo_pass_rate": 0.85,
            "grpo_kl_divergence": 0.012
        },
        "nodes": [
            {
                "node_id": "coord-0",
                "hostname": "SERVER-PC",
                "role": "coordinator",
                "backend": "cuda",
                "device_name": "RTX 5080",
                "utilization_pct": 94.0,
                "mem_used_mb": 14100,
                "mem_total_mb": 16384,
                "temp_c": 68.0,
                "link_class": "direct_ethernet",
                "rtt_ms": 0.32,
                "goodput_mbps": 2380.0,
                "stage_index": 0,
                "layer_range": "0..18",
                "tokens_per_sec": 312.5,
                "healthy": true,
                "error": null
            },
            {
                "node_id": "worker-1",
                "hostname": "DESKTOP-UG77E1I",
                "role": "worker",
                "backend": "cuda",
                "device_name": "RTX 4070",
                "utilization_pct": 91.0,
                "mem_used_mb": 10600,
                "mem_total_mb": 12288,
                "temp_c": 64.0,
                "link_class": "direct_ethernet",
                "rtt_ms": 0.32,
                "goodput_mbps": 2380.0,
                "stage_index": 1,
                "layer_range": "18..32",
                "tokens_per_sec": 312.5,
                "healthy": true,
                "error": null
            }
        ],
        "cluster_error": null,
        "degraded_solo_reason": null,
        "host_pid": 7777
    });
    let snap2_err = serde_json::json!({
        "timestamp_utc": "2026-12-27T01:25:05Z",
        "run_id": "run-sse-1",
        "state": "failed",
        "parallelism_mode": "pipeline_1f1b",
        "workload": "grpo",
        "trainer_backend": "native",
        "step": 4,
        "total_steps": 20,
        "loss": 1.42,
        "tokens_per_sec": 0.0,
        "nodes": [],
        "cluster_error": "Worker DESKTOP-UG77E1I preflight VRAM blocked by PID 9912 (rpc-server.exe)",
        "degraded_solo_reason": null,
        "host_pid": 7777
    });

    let app = Router::new()
        .route(
            "/api/v1/events",
            get({
                let s1 = snap1.to_string();
                let s2 = snap2_err.to_string();
                move || {
                    let s1c = s1.clone();
                    let s2c = s2.clone();
                    async move {
                        let stream = futures_util::stream::iter(vec![
                            Ok::<Event, Infallible>(Event::default().id("1").event("status").data(s1c)),
                            Ok::<Event, Infallible>(Event::default().id("2").event("error").data(s2c)),
                        ]);
                        Sse::new(stream).keep_alive(KeepAlive::default())
                    }
                }
            }),
        )
        .route(
            "/api/v1/stop",
            post(|| async { Json(serde_json::json!({"ok": true, "stop_requested": true})) }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let received: Arc<Mutex<Vec<ContainerTelemetrySnapshot>>> =
        Arc::new(Mutex::new(Vec::new()));
    let rec_cb = Arc::clone(&received);
    let state_dir_cb = state_dir.clone();
    let (tx, rx) = watch::channel(false);
    let sub_handle = spawn_sse_telemetry_subscriber(
        format!("http://{addr}"),
        1,
        rx,
        Arc::new(move |_ep, snap| {
            let _ = write_training_status_from_telemetry(
                &state_dir_cb,
                &snap,
                "Qwen/Qwen2.5-14B",
                ContainerRuntimeMode::DockerNat,
                7777,
            );
            rec_cb.lock().unwrap().push(snap);
        }),
    );

    let _ = tokio::time::timeout(Duration::from_secs(3), sub_handle).await;
    let _ = tx.send(true);
    srv.abort();

    let recs = received.lock().unwrap();
    assert_eq!(recs.len(), 2, "Expected both status + terminal error SSE events");
    assert_eq!(recs[0].step, 4);
    assert_eq!(recs[0].nodes.len(), 2);
    assert_eq!(recs[1].state, "failed");

    let disk_raw = fs::read_to_string(state_dir.join("training-status.json")).unwrap();
    let disk_status: TrainingStatus = serde_json::from_str(&disk_raw).unwrap();
    assert_eq!(disk_status.state, "failed");
    assert_eq!(disk_status.pid, Some(7777));
    assert!(disk_status.container_engine);
    assert_eq!(disk_status.trainer_backend, "native");
    assert_eq!(disk_status.hardware_backend, "cuda");
    assert_eq!(disk_status.active_link_class.as_deref(), Some("direct_ethernet"));
    assert_eq!(disk_status.rtt_ms, Some(0.32));
    assert_eq!(disk_status.goodput_mbps, Some(2380.0));
    assert_eq!(disk_status.grpo_mean_reward, Some(0.78));
    assert_eq!(disk_status.grpo_pass_rate, Some(0.85));
    assert_eq!(disk_status.grpo_kl_divergence, Some(0.012));
    assert_eq!(disk_status.combined_vram_mb, 16384 + 12288);
    assert_eq!(disk_status.devices.len(), 2);
    assert!(
        disk_status
            .cluster_error
            .as_deref()
            .unwrap_or("")
            .contains("PID 9912")
    );
}

#[tokio::test]
async fn sse_handles_python_int_array_layer_range_and_compact_error_event_without_zeroing_step() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();

    // Exact Python schemas.py / telemetry.py wire format: layer_range is [0, 16] int array!
    let py_status = serde_json::json!({
        "timestamp_utc": "2026-12-27T01:40:00Z",
        "run_id": "run-py-wire",
        "state": "running",
        "parallelism_mode": "pipeline_1f1b",
        "workload": "sft",
        "trainer_backend": "native",
        "step": 7,
        "total_steps": 40,
        "loss": 1.15,
        "tokens_per_sec": 280.0,
        "nodes": [
            {
                "node_id": "coord-0",
                "hostname": "SERVER-PC",
                "role": "coordinator",
                "backend": "cuda",
                "device_name": "RTX 5080",
                "utilization_pct": 95.0,
                "mem_used_mb": 14200,
                "mem_total_mb": 16384,
                "stage_index": 0,
                "layer_range": [0, 16],
                "healthy": true
            },
            {
                "node_id": "worker-1",
                "hostname": "WORKER-PC",
                "role": "worker",
                "backend": "rocm",
                "device_name": "RX 7900 XTX",
                "utilization_pct": 92.0,
                "mem_used_mb": 20100,
                "mem_total_mb": 24576,
                "stage_index": 1,
                "layer_range": [16, 32],
                "healthy": true
            }
        ],
        "host_pid": 8888
    });
    // Exact Python TelemetryHub.emit_error format: no `state`, no `cluster_error`, no `step`!
    let py_compact_error = serde_json::json!({
        "timestamp_utc": "2026-12-27T01:40:05Z",
        "run_id": "run-py-wire",
        "code": "PREFLIGHT_VRAM",
        "message": "Worker GPU 0 blocked by PID 4321 (rpc-server.exe)"
    });

    let app = Router::new().route(
        "/api/v1/events",
        get({
            let s1 = py_status.to_string();
            let s2 = py_compact_error.to_string();
            move || {
                let s1c = s1.clone();
                let s2c = s2.clone();
                async move {
                    let stream = futures_util::stream::iter(vec![
                        Ok::<Event, Infallible>(Event::default().id("1").event("status").data(s1c)),
                        Ok::<Event, Infallible>(Event::default().id("2").event("error").data(s2c)),
                    ]);
                    Sse::new(stream).keep_alive(KeepAlive::default())
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (tx, rx) = watch::channel(false);
    let state_dir_cb = state_dir.clone();
    let sub = spawn_sse_telemetry_subscriber(
        format!("http://{addr}"),
        1,
        rx,
        Arc::new(move |_ep, snap| {
            let _ = write_training_status_from_telemetry(
                &state_dir_cb,
                &snap,
                "Qwen/Qwen2.5-14B",
                ContainerRuntimeMode::DockerNat,
                8888,
            );
        }),
    );
    let _ = tokio::time::timeout(Duration::from_secs(3), sub).await;
    let _ = tx.send(true);
    srv.abort();

    let disk_raw = fs::read_to_string(state_dir.join("training-status.json")).unwrap();
    let disk_status: TrainingStatus = serde_json::from_str(&disk_raw).unwrap();
    assert_eq!(disk_status.state, "failed");
    assert!(!disk_status.cluster_training_active);
    // Step & totalSteps from the prior running status frame MUST be preserved (not zeroed!)
    assert_eq!(disk_status.step, 7);
    assert_eq!(disk_status.total_steps, 40);
    // [0, 16] and [16, 32] int arrays MUST normalize cleanly to "0-16" and "16-32"
    assert_eq!(disk_status.devices.len(), 2);
    assert_eq!(disk_status.devices[0].layer_range.as_deref(), Some("0-16"));
    assert_eq!(disk_status.devices[1].layer_range.as_deref(), Some("16-32"));
    assert_eq!(
        disk_status.cluster_error.as_deref(),
        Some("[PREFLIGHT_VRAM] Worker GPU 0 blocked by PID 4321 (rpc-server.exe)")
    );

    // Also verify ContainerNodeTelemetryDto deserializes raw Python [0, 16] directly
    let raw_node = r#"{"nodeId":"n0","layerRange":[0,16]}"#;
    let dto: ContainerNodeTelemetryDto = serde_json::from_str(raw_node).unwrap();
    assert_eq!(dto.layer_range.as_deref(), Some("0-16"));
}

#[tokio::test]
async fn child_exit_watchdog_cleans_up_restores_inference_and_bubbles_stderr_on_crash() {
    use std::sync::atomic::AtomicUsize;

    let restores = Arc::new(AtomicUsize::new(0));
    struct WatchdogDrain {
        restores: Arc<AtomicUsize>,
    }
    impl InferenceDrainHooks for WatchdogDrain {
        fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
            Box::pin(async {
                InferenceDrainResult {
                    node_id: "coord-0".into(),
                    target_ip: Some("127.0.0.1".into()),
                    ok: true,
                    stopped_processes: vec!["ollama.exe".into()],
                    vram_free_mb_after: Some(15_000),
                    error: None,
                }
            })
        }
        fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
            Box::pin(async move {
                InferenceDrainResult {
                    node_id: t.node_id,
                    target_ip: Some(t.peer_ip),
                    ok: true,
                    stopped_processes: Vec::new(),
                    vram_free_mb_after: None,
                    error: None,
                }
            })
        }
        fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
            let r = Arc::clone(&self.restores);
            Box::pin(async move {
                r.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        }
        fn restore_remote_worker(&self, _: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async { Ok(()) })
        }
    }

    struct CrashingChildLauncher;
    impl ContainerProcessLauncher for CrashingChildLauncher {
        fn launch(
            &self,
            _spec: &ContainerLaunchSpec,
            log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            let crash_spec = if cfg!(windows) {
                ContainerLaunchSpec {
                    program: "cmd.exe".into(),
                    args: vec![
                        "/C".into(),
                        "echo FATAL_PRE_SSE_CRASH_12345 1>&2 & exit /B 1".into(),
                    ],
                    env: BTreeMap::new(),
                    container_name: None,
                    published_ports: Vec::new(),
                    token_env_file: PathBuf::new(),
                    runtime_mode: ContainerRuntimeMode::Native,
                    hardware_backend: HardwareBackend::Cpu,
                    working_dir: None,
                }
            } else {
                ContainerLaunchSpec {
                    program: "sh".into(),
                    args: vec![
                        "-c".into(),
                        "echo FATAL_PRE_SSE_CRASH_12345 >&2; exit 1".into(),
                    ],
                    env: BTreeMap::new(),
                    container_name: None,
                    published_ports: Vec::new(),
                    token_env_file: PathBuf::new(),
                    runtime_mode: ContainerRuntimeMode::Native,
                    hardware_backend: HardwareBackend::Cpu,
                    working_dir: None,
                }
            };
            spawn_launch_spec(&crash_spec, log_file).map(Some)
        }
        fn cleanup_container(&self, _name: &str) {}
    }

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let token_file = state_dir.join("crash-run.env");

    let orch = Arc::new(ContainerTrainOrchestrator::new(
        Arc::new(WatchdogDrain {
            restores: Arc::clone(&restores),
        }),
        Arc::new(CrashingChildLauncher),
        true,
    ));

    let sink_errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink_clone = Arc::clone(&sink_errors);

    let req = ContainerLaunchRequest {
        run_id: "run-crash-wd".into(),
        role: ContainerLaunchRole::Coordinator,
        node_id: "coord-0".into(),
        model_id: "Qwen/Qwen2.5-0.5B".into(),
        workload: "sft".into(),
        trainer_backend: "native".into(),
        parallelism_mode: "solo".into(),
        expected_nodes: 1,
        require_cluster: false,
        allow_degraded: true,
        advertise_ip: "127.0.0.1".into(),
        coordinator_endpoint: None,
        control_port: 29500,
        tensor_port: 29510,
        telemetry_port: 1, // Unreachable port -> simulates crash before :29520 ever starts!
        host_pid: std::process::id(),
        token_env_file: token_file.clone(),
        oflo_state_dir: state_dir.clone(),
        hf_cache_dir: tmp.path().join("hf"),
        output_dir: tmp.path().join("out"),
        dataset_path: None,
        reward_plugin: None,
        steps: Some(5),
        max_seq_len: None,
        diloco_sync_steps: None,
        hardware_backend: HardwareBackend::Cpu,
        runtime_mode: ContainerRuntimeMode::Native,
        image_tag: DEFAULT_IMAGE_CPU.into(),
        training_cluster_src_dir: None,
        native_python_exe: None,
        loop_config: ContainerTrainLaunchConfig::finite(),
    };

    orch.start_run(
        req,
        generate_cluster_token_hex(),
        Vec::new(),
        Some(Arc::new(move |_ep, snap| {
            if let Some(err) = snap.cluster_error {
                sink_clone.lock().unwrap().push(err);
            }
        })),
    )
    .await
    .expect("start_run spawns crashing child");

    // Wait up to 3s for watchdog to observe process exit, clean up, restore inference, and fail FSM
    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while std::time::Instant::now() < deadline {
        if orch.snapshot().state == ContainerTrainState::Failed {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    let snap = orch.snapshot();
    assert_eq!(snap.state, ContainerTrainState::Failed);
    assert!(
        snap.cluster_error
            .as_deref()
            .unwrap_or("")
            .contains("FATAL_PRE_SSE_CRASH_12345"),
        "Expected stderr crash tail in cluster_error, got: {:?}",
        snap.cluster_error
    );
    assert_eq!(restores.load(Ordering::SeqCst), 1, "Drained inference must be restored on crash!");
    assert!(!token_file.exists(), "Token env-file must be removed on crash");
    assert!(
        !state_dir.join("run-lock.json").exists(),
        "run-lock.json must be removed on crash"
    );
    assert!(
        sink_errors
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.contains("FATAL_PRE_SSE_CRASH_12345")),
        "Supervisor telemetry sink must receive crash error"
    );
    let disk_status: TrainingStatus =
        serde_json::from_str(&fs::read_to_string(state_dir.join("training-status.json")).unwrap())
            .unwrap();
    assert_eq!(disk_status.state, "failed");
    assert!(
        disk_status
            .cluster_error
            .as_deref()
            .unwrap_or("")
            .contains("FATAL_PRE_SSE_CRASH_12345")
    );
}

#[test]
fn continuous_launch_spec_and_backoff_schedule_match_python_contract() {
    use crate::cluster::models::{ClusterTrainingConfig, ClusterTrainingPlanRequest};

    // 1. Bounded exponential backoff schedule: 2s -> 4s -> 8s -> 16s -> 30s
    assert_eq!(compute_restart_backoff_ms(1, 2000, 30000), 2000);
    assert_eq!(compute_restart_backoff_ms(2, 2000, 30000), 4000);
    assert_eq!(compute_restart_backoff_ms(3, 2000, 30000), 8000);
    assert_eq!(compute_restart_backoff_ms(4, 2000, 30000), 16000);
    assert_eq!(compute_restart_backoff_ms(5, 2000, 30000), 30000);
    assert_eq!(compute_restart_backoff_ms(12, 2000, 30000), 30000);

    // 2. Backward-compatible serde defaults on ClusterTrainingConfig, PlanRequest, LaunchConfig
    let cfg: ClusterTrainingConfig = serde_json::from_str("{}").unwrap();
    assert!(cfg.continuous);
    assert_eq!(cfg.steps_per_round, 20);
    assert_eq!(cfg.max_rounds, 0);
    assert_eq!(cfg.max_consecutive_restarts, 5);
    assert_eq!(cfg.restart_backoff_base_ms, 2000);
    assert_eq!(cfg.restart_backoff_max_ms, 30000);
    assert!((cfg.rollback_eval_tolerance - 0.05).abs() < 1e-9);

    let plan_req: ClusterTrainingPlanRequest = serde_json::from_str("{}").unwrap();
    assert!(plan_req.continuous.is_none());
    assert!(plan_req.steps_per_round.is_none());
    assert!(plan_req.max_rounds.is_none());
    assert!(plan_req.max_consecutive_restarts.is_none());

    let launch_cfg: ContainerTrainLaunchConfig = serde_json::from_str("{}").unwrap();
    assert!(launch_cfg.continuous);
    assert_eq!(launch_cfg.steps_per_round, 20);
    assert_eq!(launch_cfg.max_rounds, 0);
    assert_eq!(launch_cfg.max_consecutive_restarts, 5);
    assert_eq!(launch_cfg.restart_backoff_base_ms, 2000);
    assert_eq!(launch_cfg.restart_backoff_max_ms, 30000);
    assert!((launch_cfg.rollback_eval_tolerance - 0.05).abs() < 1e-9);

    // 3. Coordinator + Worker continuous CLI args match Python oflo-train contract 1-to-1
    let tmp = TempDir::new().unwrap();
    let token_file = tmp.path().join("tok.env");
    write_private_token_env_file(&token_file, "0123456789abcdef0123456789abcdef").unwrap();

    let coord_req = ContainerLaunchRequest {
        run_id: "run-cont-1".into(),
        role: ContainerLaunchRole::Coordinator,
        node_id: "coord-0".into(),
        model_id: "Qwen/Qwen2.5-7B-Instruct".into(),
        workload: "sft".into(),
        trainer_backend: "native".into(),
        parallelism_mode: "pipeline_1f1b".into(),
        expected_nodes: 2,
        require_cluster: true,
        allow_degraded: false,
        advertise_ip: "169.254.42.10".into(),
        coordinator_endpoint: None,
        control_port: 29500,
        tensor_port: 29510,
        telemetry_port: 29520,
        host_pid: 5555,
        token_env_file: token_file.clone(),
        oflo_state_dir: tmp.path().join("state"),
        hf_cache_dir: tmp.path().join("hf"),
        output_dir: tmp.path().join("out"),
        dataset_path: None,
        reward_plugin: None,
        steps: None,
        max_seq_len: None,
        diloco_sync_steps: None,
        hardware_backend: HardwareBackend::Cuda,
        runtime_mode: ContainerRuntimeMode::DockerNat,
        image_tag: DEFAULT_IMAGE_CUDA.into(),
        training_cluster_src_dir: None,
        native_python_exe: None,
        loop_config: ContainerTrainLaunchConfig {
            continuous: true,
            steps_per_round: 25,
            max_rounds: 0,
            max_consecutive_restarts: 5,
            restart_backoff_base_ms: 2000,
            restart_backoff_max_ms: 30000,
            rollback_eval_tolerance: 0.05,
            eval_every_rounds: 1,
            resume_path: None,
            pause_file: None,
            stop_file: None,
            schedule_start: Some("22:00".into()),
            schedule_end: Some("07:00".into()),
            ..ContainerTrainLaunchConfig::default()
        },
    };
    let coord_spec = build_container_launch_spec(&coord_req);
    let has_pair = |args: &[String], flag: &str, val: &str| {
        args.windows(2).any(|w| w[0] == flag && w[1] == val)
    };
    assert!(coord_spec.args.contains(&"--continuous".to_string()));
    assert!(has_pair(&coord_spec.args, "--steps-per-round", "25"));
    assert!(has_pair(&coord_spec.args, "--max-rounds", "0"));
    assert!(has_pair(&coord_spec.args, "--max-consecutive-failures", "5"));
    assert!(has_pair(&coord_spec.args, "--rollback-eval-tolerance", "0.05"));
    assert!(has_pair(&coord_spec.args, "--retry-base-sec", "2"));
    assert!(has_pair(&coord_spec.args, "--retry-max-sec", "30"));
    assert!(has_pair(
        &coord_spec.args,
        "--resume",
        "/oflo/output/checkpoints/latest"
    ));
    assert!(has_pair(
        &coord_spec.args,
        "--pause-file",
        "/oflo/state/pause-for-query.json"
    ));
    assert!(has_pair(
        &coord_spec.args,
        "--stop-file",
        "/oflo/state/stop-requested.flag"
    ));
    assert!(has_pair(&coord_spec.args, "--schedule-start", "22:00"));
    assert!(has_pair(&coord_spec.args, "--schedule-end", "07:00"));

    // Worker native fallback also carries --continuous, --steps-per-round, --max-rounds, --resume, --pause-file, --stop-file
    let mut worker_req = coord_req;
    worker_req.role = ContainerLaunchRole::Worker;
    worker_req.runtime_mode = ContainerRuntimeMode::Native;
    worker_req.coordinator_endpoint = Some("169.254.42.10:29500".into());
    let w_spec = build_container_launch_spec(&worker_req);
    assert!(w_spec.args.contains(&"join".to_string()));
    assert!(w_spec.args.contains(&"--continuous".to_string()));
    assert!(has_pair(&w_spec.args, "--steps-per-round", "25"));
    assert!(has_pair(&w_spec.args, "--max-rounds", "0"));
    assert!(w_spec.args.contains(&"--resume".to_string()));
    assert!(w_spec.args.contains(&"--pause-file".to_string()));
    assert!(w_spec.args.contains(&"--stop-file".to_string()));
}

fn spawn_test_script_child(
    stderr_msg: &str,
    exit_code: i32,
    sleep_ms: u64,
    log_file: &Path,
) -> Result<Option<ZeroZombieChildGuard>, String> {
    let spec = if cfg!(windows) {
        let cmd_line = if sleep_ms > 0 {
            // `ping -n` or powershell sleep; powershell Start-Sleep is exact in ms
            format!(
                "Start-Sleep -Milliseconds {sleep_ms}; [Console]::Error.WriteLine('{stderr_msg}'); exit {exit_code}"
            )
        } else {
            format!("[Console]::Error.WriteLine('{stderr_msg}'); exit {exit_code}")
        };
        if sleep_ms == 0 {
            ContainerLaunchSpec {
                program: "cmd.exe".into(),
                args: vec![
                    "/C".into(),
                    format!("echo {stderr_msg} 1>&2 & exit /B {exit_code}"),
                ],
                env: BTreeMap::new(),
                container_name: None,
                published_ports: Vec::new(),
                token_env_file: PathBuf::new(),
                runtime_mode: ContainerRuntimeMode::Native,
                hardware_backend: HardwareBackend::Cpu,
                working_dir: None,
            }
        } else {
            ContainerLaunchSpec {
                program: "powershell.exe".into(),
                args: vec![
                    "-NoProfile".into(),
                    "-NonInteractive".into(),
                    "-Command".into(),
                    cmd_line,
                ],
                env: BTreeMap::new(),
                container_name: None,
                published_ports: Vec::new(),
                token_env_file: PathBuf::new(),
                runtime_mode: ContainerRuntimeMode::Native,
                hardware_backend: HardwareBackend::Cpu,
                working_dir: None,
            }
        }
    } else {
        let script = if sleep_ms > 0 {
            format!(
                "sleep {:.3}; echo '{stderr_msg}' >&2; exit {exit_code}",
                (sleep_ms as f64) / 1000.0
            )
        } else {
            format!("echo '{stderr_msg}' >&2; exit {exit_code}")
        };
        ContainerLaunchSpec {
            program: "sh".into(),
            args: vec!["-c".into(), script],
            env: BTreeMap::new(),
            container_name: None,
            published_ports: Vec::new(),
            token_env_file: PathBuf::new(),
            runtime_mode: ContainerRuntimeMode::Native,
            hardware_backend: HardwareBackend::Cpu,
            working_dir: None,
        }
    };
    spawn_launch_spec(&spec, log_file).map(Some)
}

#[tokio::test]
async fn continuous_supervisor_crash_restart_backoff_with_resume_and_worker_rewake() {
    use std::sync::atomic::AtomicUsize;

    struct CrashThenStayAliveLauncher {
        launches: Arc<AtomicUsize>,
        recorded_specs: Arc<Mutex<Vec<ContainerLaunchSpec>>>,
        launch_times: Arc<Mutex<Vec<std::time::Instant>>>,
        crash_count: usize,
    }
    impl ContainerProcessLauncher for CrashThenStayAliveLauncher {
        fn launch(
            &self,
            spec: &ContainerLaunchSpec,
            log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            let idx = self.launches.fetch_add(1, Ordering::SeqCst);
            self.recorded_specs.lock().unwrap().push(spec.clone());
            self.launch_times
                .lock()
                .unwrap()
                .push(std::time::Instant::now());
            if idx < self.crash_count {
                spawn_test_script_child(&format!("TRANSIENT_CRASH_{idx}"), 1, 0, log_file)
            } else {
                // Stay alive long enough for assertions + stop_run()
                spawn_test_script_child("HEALTHY_RECOVERED", 0, 15_000, log_file)
            }
        }
        fn cleanup_container(&self, _name: &str) {}
    }

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let out_dir = tmp.path().join("out");
    let ckpt_dir = out_dir.join("checkpoints");
    fs::create_dir_all(&ckpt_dir).unwrap();

    let launches = Arc::new(AtomicUsize::new(0));
    let recorded_specs = Arc::new(Mutex::new(Vec::new()));
    let launch_times = Arc::new(Mutex::new(Vec::new()));
    let rewake_epochs: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
    let rewake_clone = Arc::clone(&rewake_epochs);

    let orch = Arc::new(ContainerTrainOrchestrator::new(
        Arc::new(NoopInferenceDrainHooks),
        Arc::new(CrashThenStayAliveLauncher {
            launches: Arc::clone(&launches),
            recorded_specs: Arc::clone(&recorded_specs),
            launch_times: Arc::clone(&launch_times),
            crash_count: 2,
        }),
        true,
    ));

    let req = ContainerLaunchRequest {
        run_id: "run-recover-1".into(),
        role: ContainerLaunchRole::Coordinator,
        node_id: "coord-0".into(),
        model_id: "Qwen/Qwen2.5-0.5B".into(),
        workload: "sft".into(),
        trainer_backend: "native".into(),
        parallelism_mode: "weighted_diloco".into(),
        expected_nodes: 2,
        require_cluster: false,
        allow_degraded: true,
        advertise_ip: "127.0.0.1".into(),
        coordinator_endpoint: None,
        control_port: 29500,
        tensor_port: 29510,
        telemetry_port: 1,
        host_pid: std::process::id(),
        token_env_file: state_dir.join("recover.env"),
        oflo_state_dir: state_dir.clone(),
        hf_cache_dir: tmp.path().join("hf"),
        output_dir: out_dir.clone(),
        dataset_path: None,
        reward_plugin: None,
        steps: None,
        max_seq_len: None,
        diloco_sync_steps: None,
        hardware_backend: HardwareBackend::Cpu,
        runtime_mode: ContainerRuntimeMode::Native,
        image_tag: DEFAULT_IMAGE_CPU.into(),
        training_cluster_src_dir: None,
        native_python_exe: None,
        loop_config: ContainerTrainLaunchConfig {
            continuous: true,
            steps_per_round: 10,
            max_rounds: 0,
            max_consecutive_restarts: 5,
            restart_backoff_base_ms: 80,
            restart_backoff_max_ms: 320,
            rollback_eval_tolerance: 0.05,
            eval_every_rounds: 1,
            resume_path: None,
            pause_file: None,
            stop_file: None,
            schedule_start: None,
            schedule_end: None,
            ..ContainerTrainLaunchConfig::default()
        },
    };

    orch.start_run_with_hooks(
        req,
        generate_cluster_token_hex(),
        Vec::new(),
        None,
        Some(Arc::new(move |_rid: &str, ep: u32| {
            rewake_clone.lock().unwrap().push(ep);
        })),
        None,
    )
    .await
    .expect("start continuous run");

    // Wait until launch #3 (index 2) is running after 2 transient crashes
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        if launches.load(Ordering::SeqCst) >= 3
            && orch.snapshot().state == ContainerTrainState::Running
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    assert_eq!(launches.load(Ordering::SeqCst), 3);
    let snap = orch.snapshot();
    assert_eq!(snap.state, ContainerTrainState::Running);
    assert_eq!(snap.restart_count, 2);
    assert_eq!(snap.consecutive_failures, 2);
    assert!(
        snap.cluster_error
            .as_deref()
            .unwrap_or("")
            .contains("TRANSIENT_CRASH_1"),
        "Expected stderr tail from crash #2, got: {:?}",
        snap.cluster_error
    );
    assert_eq!(rewake_epochs.lock().unwrap().as_slice(), &[1, 2]);

    // Verify exponential backoff timing (gap #2 >= gap #1 and >= 120ms for 160ms target)
    {
        let times = launch_times.lock().unwrap();
        assert_eq!(times.len(), 3);
        let gap1 = times[1].saturating_duration_since(times[0]).as_millis();
        let gap2 = times[2].saturating_duration_since(times[1]).as_millis();
        assert!(gap1 >= 60, "expected >=60ms backoff for attempt 1, got {gap1}ms");
        assert!(
            gap2 >= 120,
            "expected >=120ms exponential backoff for attempt 2, got {gap2}ms"
        );
    }

    // Verify relaunches explicitly pass --resume targeting checkpoints/latest
    {
        let specs = recorded_specs.lock().unwrap();
        assert_eq!(specs.len(), 3);
        let expected_resume = out_dir
            .join("checkpoints")
            .join("latest")
            .to_string_lossy()
            .into_owned();
        for s in specs.iter() {
            assert!(s.args.contains(&"--continuous".to_string()));
            assert!(
                s.args
                    .windows(2)
                    .any(|w| w[0] == "--resume" && w[1] == expected_resume),
                "Expected --resume {expected_resume} in {:?}",
                s.args
            );
        }
    }

    // Clean stop tears down child, run-lock.json, and token file cleanly
    let (stopped, _) = orch.stop_run("test_done").await;
    assert!(stopped);
    assert!(!state_dir.join("run-lock.json").exists());
    assert!(!state_dir.join("recover.env").exists());
}

#[tokio::test]
async fn continuous_supervisor_resets_consecutive_failures_after_healthy_round() {
    use std::sync::atomic::AtomicUsize;

    struct StagedCrashLauncher {
        launches: Arc<AtomicUsize>,
    }
    impl ContainerProcessLauncher for StagedCrashLauncher {
        fn launch(
            &self,
            _spec: &ContainerLaunchSpec,
            log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            let idx = self.launches.fetch_add(1, Ordering::SeqCst);
            if idx == 2 {
                // 3rd launch stays alive long enough for us to report a healthy completed round,
                // then crashes to prove consecutive_failures was reset to 0!
                spawn_test_script_child("POST_ROUND_CRASH", 1, 500, log_file)
            } else {
                spawn_test_script_child(&format!("CRASH_{idx}"), 1, 0, log_file)
            }
        }
        fn cleanup_container(&self, _name: &str) {}
    }

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let launches = Arc::new(AtomicUsize::new(0));
    let orch = Arc::new(ContainerTrainOrchestrator::new(
        Arc::new(NoopInferenceDrainHooks),
        Arc::new(StagedCrashLauncher {
            launches: Arc::clone(&launches),
        }),
        true,
    ));

    let req = ContainerLaunchRequest {
        run_id: "run-reset-1".into(),
        role: ContainerLaunchRole::Coordinator,
        node_id: "coord-0".into(),
        model_id: "Qwen/Qwen2.5-0.5B".into(),
        workload: "sft".into(),
        trainer_backend: "native".into(),
        parallelism_mode: "solo".into(),
        expected_nodes: 1,
        require_cluster: false,
        allow_degraded: true,
        advertise_ip: "127.0.0.1".into(),
        coordinator_endpoint: None,
        control_port: 29500,
        tensor_port: 29510,
        telemetry_port: 1,
        host_pid: std::process::id(),
        token_env_file: state_dir.join("reset.env"),
        oflo_state_dir: state_dir.clone(),
        hf_cache_dir: tmp.path().join("hf"),
        output_dir: tmp.path().join("out"),
        dataset_path: None,
        reward_plugin: None,
        steps: None,
        max_seq_len: None,
        diloco_sync_steps: None,
        hardware_backend: HardwareBackend::Cpu,
        runtime_mode: ContainerRuntimeMode::Native,
        image_tag: DEFAULT_IMAGE_CPU.into(),
        training_cluster_src_dir: None,
        native_python_exe: None,
        loop_config: ContainerTrainLaunchConfig {
            continuous: true,
            steps_per_round: 10,
            max_rounds: 0,
            max_consecutive_restarts: 3, // Would trip on 3rd crash WITHOUT reset!
            restart_backoff_base_ms: 40,
            restart_backoff_max_ms: 120,
            rollback_eval_tolerance: 0.05,
            eval_every_rounds: 1,
            resume_path: None,
            pause_file: None,
            stop_file: None,
            schedule_start: None,
            schedule_end: None,
            ..ContainerTrainLaunchConfig::default()
        },
    };

    orch.start_run(req, generate_cluster_token_hex(), Vec::new(), None)
        .await
        .expect("start reset test");

    // Wait until launch #3 (index 2) is running after 2 crashes
    let deadline = std::time::Instant::now() + Duration::from_secs(4);
    while std::time::Instant::now() < deadline {
        if launches.load(Ordering::SeqCst) >= 3
            && orch.snapshot().state == ContainerTrainState::Running
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(launches.load(Ordering::SeqCst), 3);
    let ep = orch.snapshot().run_epoch;
    assert_eq!(orch.snapshot().consecutive_failures, 2);

    // Deliver healthy completed round telemetry -> MUST reset consecutive_failures = 0 and loop_health = "healthy"!
    orch.record_telemetry(
        ep,
        ContainerTelemetrySnapshot {
            run_id: "run-reset-1".into(),
            state: "running".into(),
            continuous_enabled: true,
            round: 1,
            completed_rounds: 1,
            loop_health: "healthy".into(),
            best_eval_loss: Some(1.05),
            best_adapter_version: Some("round_1".into()),
            ..ContainerTelemetrySnapshot::default()
        },
    )
    .unwrap();
    let after_healthy = orch.snapshot();
    assert_eq!(after_healthy.consecutive_failures, 0);
    assert_eq!(after_healthy.loop_health, "healthy");
    assert_eq!(after_healthy.completed_rounds, 1);

    // Now let launch #3 crash after 500ms, followed by launches #4 and #5 -> circuit breaker opens AFTER 3 new consecutive crashes (5 total launches, not 3)!
    let cb_deadline = std::time::Instant::now() + Duration::from_secs(6);
    while std::time::Instant::now() < cb_deadline {
        if orch.snapshot().state == ContainerTrainState::Failed {
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }

    let final_snap = orch.snapshot();
    assert_eq!(final_snap.state, ContainerTrainState::Failed);
    assert_eq!(final_snap.loop_health, "circuit_open");
    assert_eq!(final_snap.consecutive_failures, 3);
    assert_eq!(
        launches.load(Ordering::SeqCst),
        5,
        "Healthy round reset must allow 3 fresh crashes (5 total launches) before circuit opens"
    );
}

#[tokio::test]
async fn continuous_supervisor_circuit_breaker_trips_and_guarantees_raii_drain_restore() {
    use std::sync::atomic::AtomicUsize;

    let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    struct CircuitDrainHooks {
        events: Arc<Mutex<Vec<String>>>,
    }
    impl InferenceDrainHooks for CircuitDrainHooks {
        fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push("drain:coordinator".into());
                InferenceDrainResult {
                    node_id: "coord-0".into(),
                    target_ip: Some("127.0.0.1".into()),
                    ok: true,
                    stopped_processes: vec!["ollama.exe".into()],
                    vram_free_mb_after: Some(16_000),
                    error: None,
                }
            })
        }
        fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push(format!("drain:{}", t.node_id));
                InferenceDrainResult {
                    node_id: t.node_id,
                    target_ip: Some(t.peer_ip),
                    ok: true,
                    stopped_processes: vec!["rpc-server.exe".into()],
                    vram_free_mb_after: Some(12_000),
                    error: None,
                }
            })
        }
        fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push("restore:coordinator".into());
                Ok(())
            })
        }
        fn restore_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push(format!("restore:{}", t.node_id));
                Ok(())
            })
        }
    }

    struct PermanentCrashLauncher {
        launches: Arc<AtomicUsize>,
    }
    impl ContainerProcessLauncher for PermanentCrashLauncher {
        fn launch(
            &self,
            _spec: &ContainerLaunchSpec,
            log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            self.launches.fetch_add(1, Ordering::SeqCst);
            spawn_test_script_child("PERMANENT_CUDA_FATAL_999", 1, 0, log_file)
        }
        fn cleanup_container(&self, _name: &str) {}
    }

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let token_file = state_dir.join("cb.env");
    let launches = Arc::new(AtomicUsize::new(0));
    let terminal_called = Arc::new(AtomicUsize::new(0));
    let term_clone = Arc::clone(&terminal_called);

    let orch = Arc::new(ContainerTrainOrchestrator::new(
        Arc::new(CircuitDrainHooks {
            events: Arc::clone(&events),
        }),
        Arc::new(PermanentCrashLauncher {
            launches: Arc::clone(&launches),
        }),
        true,
    ));

    let workers = vec![WorkerDrainTarget {
        node_id: "worker-1".into(),
        peer_ip: "169.254.42.11".into(),
        port: 11438,
        bearer_token: "tok".into(),
    }];
    let req = ContainerLaunchRequest {
        run_id: "run-cb-1".into(),
        role: ContainerLaunchRole::Coordinator,
        node_id: "coord-0".into(),
        model_id: "Qwen/Qwen2.5-7B".into(),
        workload: "sft".into(),
        trainer_backend: "native".into(),
        parallelism_mode: "pipeline_1f1b".into(),
        expected_nodes: 2,
        require_cluster: true,
        allow_degraded: false,
        advertise_ip: "169.254.42.10".into(),
        coordinator_endpoint: None,
        control_port: 29500,
        tensor_port: 29510,
        telemetry_port: 1,
        host_pid: std::process::id(),
        token_env_file: token_file.clone(),
        oflo_state_dir: state_dir.clone(),
        hf_cache_dir: tmp.path().join("hf"),
        output_dir: tmp.path().join("out"),
        dataset_path: None,
        reward_plugin: None,
        steps: None,
        max_seq_len: None,
        diloco_sync_steps: None,
        hardware_backend: HardwareBackend::Cuda,
        runtime_mode: ContainerRuntimeMode::Native,
        image_tag: DEFAULT_IMAGE_CUDA.into(),
        training_cluster_src_dir: None,
        native_python_exe: None,
        loop_config: ContainerTrainLaunchConfig {
            continuous: true,
            steps_per_round: 10,
            max_rounds: 0,
            max_consecutive_restarts: 3,
            restart_backoff_base_ms: 40,
            restart_backoff_max_ms: 160,
            rollback_eval_tolerance: 0.05,
            eval_every_rounds: 1,
            resume_path: None,
            pause_file: None,
            stop_file: None,
            schedule_start: None,
            schedule_end: None,
            ..ContainerTrainLaunchConfig::default()
        },
    };

    orch.start_run_with_hooks(
        req,
        generate_cluster_token_hex(),
        workers,
        None,
        None,
        Some(Arc::new(move |_ep, st, _err| {
            if st == ContainerTrainState::Failed {
                term_clone.fetch_add(1, Ordering::SeqCst);
            }
        })),
    )
    .await
    .expect("start cb test");

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        if orch.snapshot().state == ContainerTrainState::Failed {
            break;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    // Sleep briefly to ensure supervisor stopped retrying completely
    tokio::time::sleep(Duration::from_millis(150)).await;

    let snap = orch.snapshot();
    assert_eq!(snap.state, ContainerTrainState::Failed);
    assert_eq!(snap.loop_health, "circuit_open");
    assert_eq!(snap.consecutive_failures, 3);
    assert_eq!(launches.load(Ordering::SeqCst), 3);
    assert_eq!(terminal_called.load(Ordering::SeqCst), 1);
    assert!(snap
        .cluster_error
        .as_deref()
        .unwrap_or("")
        .contains("Circuit breaker OPEN"));
    assert!(snap
        .cluster_error
        .as_deref()
        .unwrap_or("")
        .contains("PERMANENT_CUDA_FATAL_999"));
    assert!(!token_file.exists());
    assert!(!state_dir.join("run-lock.json").exists());

    // Guaranteed RAII InferenceDrainGuard restore on BOTH Coordinator AND Worker!
    {
        let ev = events.lock().unwrap();
        assert!(ev.iter().any(|e| e == "restore:coordinator"), "events={ev:?}");
        assert!(ev.iter().any(|e| e == "restore:worker-1"), "events={ev:?}");
    }

    // training-status.json carries loud circuit_open error
    let disk: TrainingStatus = serde_json::from_str(
        &fs::read_to_string(state_dir.join("training-status.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(disk.state, "failed");
    assert_eq!(disk.loop_health, "circuit_open");
    assert_eq!(disk.consecutive_failures, 3);
    assert!(disk
        .cluster_error
        .as_deref()
        .unwrap_or("")
        .contains("PERMANENT_CUDA_FATAL_999"));
}

#[tokio::test]
async fn continuous_supervisor_pause_for_query_restores_and_redrains_gpu_cleanly() {
    let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    struct PauseDrainHooks {
        events: Arc<Mutex<Vec<String>>>,
    }
    impl InferenceDrainHooks for PauseDrainHooks {
        fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push("drain:coordinator".into());
                InferenceDrainResult {
                    node_id: "coord-0".into(),
                    target_ip: Some("127.0.0.1".into()),
                    ok: true,
                    stopped_processes: vec!["llama-server.exe".into()],
                    vram_free_mb_after: Some(15_900),
                    error: None,
                }
            })
        }
        fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push(format!("drain:{}", t.node_id));
                InferenceDrainResult {
                    node_id: t.node_id,
                    target_ip: Some(t.peer_ip),
                    ok: true,
                    stopped_processes: vec!["rpc-server.exe".into()],
                    vram_free_mb_after: Some(11_900),
                    error: None,
                }
            })
        }
        fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push("restore:coordinator".into());
                Ok(())
            })
        }
        fn restore_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push(format!("restore:{}", t.node_id));
                Ok(())
            })
        }
    }

    struct NoopAliveLauncher;
    impl ContainerProcessLauncher for NoopAliveLauncher {
        fn launch(
            &self,
            _spec: &ContainerLaunchSpec,
            _log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            Ok(None)
        }
        fn cleanup_container(&self, _name: &str) {}
    }

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let pause_path = state_dir.join("pause-for-query.json");
    let rewake_calls: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
    let rewake_cb = Arc::clone(&rewake_calls);

    let orch = Arc::new(ContainerTrainOrchestrator::new(
        Arc::new(PauseDrainHooks {
            events: Arc::clone(&events),
        }),
        Arc::new(NoopAliveLauncher),
        true,
    ));
    let workers = vec![WorkerDrainTarget {
        node_id: "worker-1".into(),
        peer_ip: "169.254.42.11".into(),
        port: 11438,
        bearer_token: "tok".into(),
    }];
    let req = ContainerLaunchRequest {
        run_id: "run-pause-1".into(),
        role: ContainerLaunchRole::Coordinator,
        node_id: "coord-0".into(),
        model_id: "Qwen/Qwen2.5-7B".into(),
        workload: "sft".into(),
        trainer_backend: "native".into(),
        parallelism_mode: "weighted_diloco".into(),
        expected_nodes: 2,
        require_cluster: true,
        allow_degraded: false,
        advertise_ip: "169.254.42.10".into(),
        coordinator_endpoint: None,
        control_port: 29500,
        tensor_port: 29510,
        telemetry_port: 1,
        host_pid: std::process::id(),
        token_env_file: state_dir.join("pause.env"),
        oflo_state_dir: state_dir.clone(),
        hf_cache_dir: tmp.path().join("hf"),
        output_dir: tmp.path().join("out"),
        dataset_path: None,
        reward_plugin: None,
        steps: None,
        max_seq_len: None,
        diloco_sync_steps: None,
        hardware_backend: HardwareBackend::Cuda,
        runtime_mode: ContainerRuntimeMode::Native,
        image_tag: DEFAULT_IMAGE_CUDA.into(),
        training_cluster_src_dir: None,
        native_python_exe: None,
        loop_config: ContainerTrainLaunchConfig::default(),
    };

    orch.start_run_with_hooks(
        req,
        generate_cluster_token_hex(),
        workers,
        None,
        Some(Arc::new(move |_rid: &str, ep: u32| {
            rewake_cb.lock().unwrap().push(ep);
        })),
        None,
    )
    .await
    .expect("start pause test");
    assert_eq!(orch.snapshot().state, ContainerTrainState::Running);

    // 1. Live Oflo query writes pause-for-query.json -> supervisor pauses & restores GPU!
    write_atomic(
        &pause_path,
        r#"{"reason":"live_user_chat","idleResumeSecs":120}"#,
    )
    .unwrap();
    orch.notify_pause_file_changed();

    let pause_deadline = std::time::Instant::now() + Duration::from_secs(3);
    while std::time::Instant::now() < pause_deadline {
        if orch.is_paused() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let paused_snap = orch.snapshot();
    assert_eq!(paused_snap.state, ContainerTrainState::Paused);
    assert_eq!(paused_snap.loop_health, "paused");
    assert_eq!(paused_snap.pause_reason.as_deref(), Some("live_user_chat"));
    {
        let ev = events.lock().unwrap();
        assert_eq!(
            ev.iter().filter(|e| *e == "restore:coordinator").count(),
            1,
            "Inference must be restored on coordinator during pause: {ev:?}"
        );
        assert_eq!(
            ev.iter().filter(|e| *e == "restore:worker-1").count(),
            1,
            "Inference must be restored on worker during pause: {ev:?}"
        );
    }
    let disk_paused: TrainingStatus = serde_json::from_str(
        &fs::read_to_string(state_dir.join("training-status.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(disk_paused.state, "paused");
    assert_eq!(disk_paused.loop_health, "paused");
    assert_eq!(disk_paused.pause_reason.as_deref(), Some("live_user_chat"));

    // 2. Query finishes and clears pause-for-query.json -> re-drains GPU & resumes!
    fs::remove_file(&pause_path).unwrap();
    orch.notify_pause_file_changed();

    let resume_deadline = std::time::Instant::now() + Duration::from_secs(3);
    while std::time::Instant::now() < resume_deadline {
        if orch.snapshot().state == ContainerTrainState::Running {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let resumed_snap = orch.snapshot();
    assert_eq!(resumed_snap.state, ContainerTrainState::Running);
    assert_eq!(resumed_snap.loop_health, "healthy");
    assert!(resumed_snap.pause_reason.is_none());
    {
        let ev = events.lock().unwrap();
        assert_eq!(
            ev.iter().filter(|e| *e == "drain:coordinator").count(),
            2,
            "Coordinator must be re-drained on unpause: {ev:?}"
        );
        assert_eq!(
            ev.iter().filter(|e| *e == "drain:worker-1").count(),
            2,
            "Worker must be re-drained on unpause: {ev:?}"
        );
    }
    assert_eq!(
        rewake_calls.lock().unwrap().as_slice(),
        &[0],
        "In-place unpause must preserve worker restart_epoch=0 so live paused workers are not killed"
    );

    let disk_resumed: TrainingStatus = serde_json::from_str(
        &fs::read_to_string(state_dir.join("training-status.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(disk_resumed.state, "running");
    assert_eq!(disk_resumed.loop_health, "healthy");
    assert!(disk_resumed.pause_reason.is_none());

    // 3. Final stop restores the re-acquired InferenceDrainGuard cleanly
    let (stopped, _) = orch.stop_run("test_stop").await;
    assert!(stopped);
    {
        let ev = events.lock().unwrap();
        assert_eq!(ev.iter().filter(|e| *e == "restore:coordinator").count(), 2);
        assert_eq!(ev.iter().filter(|e| *e == "restore:worker-1").count(), 2);
    }
}

#[tokio::test]
async fn sse_loop_telemetry_projects_all_fields_to_training_status_and_cluster_snapshot() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();

    let loop_sse = serde_json::json!({
        "timestamp_utc": "2026-12-27T02:15:00Z",
        "run_id": "run-loop-sse",
        "state": "running",
        "parallelism_mode": "pipeline_1f1b",
        "workload": "dpo",
        "trainer_backend": "native",
        "step": 45,
        "total_steps": 60,
        "loss": 0.94,
        "eval_loss": 0.91,
        "tokens_per_sec": 420.0,
        "continuous_enabled": true,
        "round": 3,
        "completed_rounds": 2,
        "loop_health": "healthy",
        "pause_reason": null,
        "best_eval_loss": 0.89,
        "best_adapter_version": "round_2",
        "rollback_count": 1,
        "consecutive_failures": 0,
        "consecutive_rejections": 1,
        "promoted_count": 2,
        "nodes": [],
        "host_pid": 9090
    });

    let app = Router::new().route(
        "/api/v1/events",
        get({
            let payload = loop_sse.to_string();
            move || {
                let p = payload.clone();
                async move {
                    let stream = futures_util::stream::iter(vec![Ok::<Event, Infallible>(
                        Event::default().id("1").event("status").data(p),
                    )]);
                    Sse::new(stream).keep_alive(KeepAlive::default())
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let orch = Arc::new(ContainerTrainOrchestrator::new(
        Arc::new(NoopInferenceDrainHooks),
        Arc::new(LiveContainerProcessLauncher),
        false,
    ));
    let ep = orch.fsm.lock().unwrap().begin_run("run-loop-sse").unwrap();
    orch.fsm
        .lock()
        .unwrap()
        .transition(ep, ContainerTrainState::DrainingInference, "d")
        .unwrap();
    orch.fsm
        .lock()
        .unwrap()
        .transition(ep, ContainerTrainState::Launching, "l")
        .unwrap();
    orch.fsm
        .lock()
        .unwrap()
        .transition(ep, ContainerTrainState::Running, "r")
        .unwrap();

    let (tx, rx) = watch::channel(false);
    let orch_cb = Arc::clone(&orch);
    let state_dir_cb = state_dir.clone();
    let sub = spawn_sse_telemetry_subscriber(
        format!("http://{addr}"),
        ep,
        rx,
        Arc::new(move |epoch, snap| {
            let _ = orch_cb.record_telemetry(epoch, snap.clone());
            let _ = write_training_status_from_telemetry(
                &state_dir_cb,
                &snap,
                "Qwen/Qwen2.5-14B",
                ContainerRuntimeMode::DockerNat,
                9090,
            );
        }),
    );

    let deadline = std::time::Instant::now() + Duration::from_secs(3);
    while std::time::Instant::now() < deadline {
        if orch.snapshot().round == 3 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let _ = tx.send(true);
    sub.abort();
    srv.abort();

    let orch_snap = orch.snapshot();
    assert!(orch_snap.continuous_enabled);
    assert_eq!(orch_snap.round, 3);
    assert_eq!(orch_snap.completed_rounds, 2);
    assert_eq!(orch_snap.loop_health, "healthy");
    assert!(orch_snap.pause_reason.is_none());
    assert_eq!(orch_snap.best_eval_loss, Some(0.89));
    assert_eq!(orch_snap.best_adapter_version.as_deref(), Some("round_2"));
    assert_eq!(orch_snap.rollback_count, 1);
    assert_eq!(orch_snap.consecutive_failures, 0);
    assert_eq!(orch_snap.consecutive_rejections, 1);

    let disk_raw = fs::read_to_string(state_dir.join("training-status.json")).unwrap();
    let disk_val: serde_json::Value = serde_json::from_str(&disk_raw).unwrap();
    assert_eq!(disk_val["continuousEnabled"], true);
    assert_eq!(disk_val["round"], 3);
    assert_eq!(disk_val["completedRounds"], 2);
    assert_eq!(disk_val["loopHealth"], "healthy");
    assert!(disk_val.get("pauseReason").is_none() || disk_val["pauseReason"].is_null());
    assert_eq!(disk_val["bestEvalLoss"], 0.89);
    assert_eq!(disk_val["bestTestingLoss"], 0.89);
    assert_eq!(disk_val["bestAdapterVersion"], "round_2");
    assert_eq!(disk_val["rollbackCount"], 1);
    assert_eq!(disk_val["consecutiveFailures"], 0);
    assert_eq!(disk_val["consecutiveRejections"], 1);
    assert_eq!(disk_val["promotedCount"], 2);
}

#[tokio::test]
async fn continuous_sse_subscriber_stays_connected_across_transient_error_and_stops_on_circuit_open() {
    let round1 = serde_json::json!({
        "timestamp_utc": "2026-12-27T02:20:00Z",
        "run_id": "run-cont-sse",
        "state": "running",
        "continuous_enabled": true,
        "round": 1,
        "completed_rounds": 1,
        "loop_health": "healthy"
    });
    // Transient error frame (`event: error` maps to state="failed" without circuit_open!)
    let transient_err = serde_json::json!({
        "timestamp_utc": "2026-12-27T02:20:02Z",
        "run_id": "run-cont-sse",
        "code": "TRANSIENT_STEP_RETRY",
        "message": "Simulated Wi-Fi TCP RST; recovering in-process"
    });
    let round2_recovered = serde_json::json!({
        "timestamp_utc": "2026-12-27T02:20:05Z",
        "run_id": "run-cont-sse",
        "state": "running",
        "continuous_enabled": true,
        "round": 2,
        "completed_rounds": 2,
        "loop_health": "healthy",
        "best_eval_loss": 0.84,
        "best_adapter_version": "round_2"
    });
    let circuit_open = serde_json::json!({
        "timestamp_utc": "2026-12-27T02:20:10Z",
        "run_id": "run-cont-sse",
        "state": "failed",
        "continuous_enabled": true,
        "round": 3,
        "completed_rounds": 2,
        "loop_health": "circuit_open",
        "consecutive_failures": 5,
        "cluster_error": "Circuit breaker open after 5 consecutive failures"
    });

    let app = Router::new().route(
        "/api/v1/events",
        get({
            let f1 = round1.to_string();
            let f2 = transient_err.to_string();
            let f3 = round2_recovered.to_string();
            let f4 = circuit_open.to_string();
            move || {
                let s1 = f1.clone();
                let s2 = f2.clone();
                let s3 = f3.clone();
                let s4 = f4.clone();
                async move {
                    let stream = futures_util::stream::iter(vec![
                        Ok::<Event, Infallible>(Event::default().id("1").event("status").data(s1)),
                        Ok::<Event, Infallible>(Event::default().id("2").event("error").data(s2)),
                        Ok::<Event, Infallible>(Event::default().id("3").event("status").data(s3)),
                        Ok::<Event, Infallible>(Event::default().id("4").event("status").data(s4)),
                    ]);
                    Sse::new(stream).keep_alive(KeepAlive::default())
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let seen: Arc<Mutex<Vec<ContainerTelemetrySnapshot>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = Arc::clone(&seen);
    let (tx, rx) = watch::channel(false);
    let sub = spawn_sse_telemetry_subscriber_with_options(
        format!("http://{addr}"),
        1,
        rx,
        Arc::new(move |_ep, snap| {
            seen_cb.lock().unwrap().push(snap);
        }),
        true,
    );

    let completed_in_time = tokio::time::timeout(Duration::from_secs(3), sub).await;
    let _ = tx.send(true);
    srv.abort();

    assert!(
        completed_in_time.is_ok(),
        "Continuous SSE subscriber must exit cleanly once circuit_open arrives"
    );
    let frames = seen.lock().unwrap();
    assert_eq!(
        frames.len(),
        4,
        "Must receive round 1, transient error, post-recovery round 2, AND terminal circuit_open without disconnecting early"
    );
    assert_eq!(frames[0].round, 1);
    assert_eq!(frames[1].state, "failed");
    assert!(frames[1]
        .cluster_error
        .as_deref()
        .unwrap_or("")
        .contains("TRANSIENT_STEP_RETRY"));
    assert_eq!(frames[2].round, 2);
    assert_eq!(frames[2].completed_rounds, 2);
    assert_eq!(frames[2].best_adapter_version.as_deref(), Some("round_2"));
    assert_eq!(frames[3].loop_health, "circuit_open");
}
