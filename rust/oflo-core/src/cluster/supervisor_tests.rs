use super::*;
use crate::cluster::profiler::probe_peer_link;
use crate::cluster::staging::fetch_artifact_from_coordinator;
use std::net::Ipv4Addr;
use std::process::Stdio;
use tempfile::TempDir;

fn make_test_supervisor(
    tmp: &TempDir,
    wired_ll_override: Option<bool>,
    training_locked: bool,
) -> Arc<ClusterSupervisorState> {
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let _ = store.ensure_host_auth_token();
    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let sm = Arc::new(ServerModeController::new(None, Some(state_dir)));
    let mut sup = ClusterSupervisorState::new(store, pairing, sm);
    sup.wired_link_local_nic_override = wired_ll_override;
    if training_locked {
        sup.training_lock_override = Some(Arc::new(|| TrainingLockState {
            active_locked: true,
            pid_alive: true,
            live_pid: 42424,
            paused_for_query: false,
            reason: "training_pid_alive".to_string(),
        }));
    }
    Arc::new(sup)
}

#[test]
fn cluster_security_boundary_enforces_ethernet_direct_vs_tailscale_403_and_unauth_401() {
    let token = "a".repeat(64);
    let empty_headers = HeaderMap::new();
    let mut valid_headers = HeaderMap::new();
    valid_headers.insert(
        "authorization",
        format!("Bearer {token}").parse().unwrap(),
    );

    let ll_ip: IpAddr = "169.254.42.9".parse().unwrap();
    let rfc_ip: IpAddr = "192.168.1.25".parse().unwrap();
    let ts_ip: IpAddr = "100.64.0.1".parse().unwrap();
    let pub_ip: IpAddr = "8.8.8.8".parse().unwrap();

    // 1. Tailscale & public IPs -> 403 even with valid Bearer token and wired link-local enabled
    assert_eq!(
        check_cluster_auth(ts_ip, &valid_headers, Some(&token), true, true)
            .unwrap_err()
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        check_cluster_auth(pub_ip, &valid_headers, Some(&token), true, true)
            .unwrap_err()
            .status(),
        StatusCode::FORBIDDEN
    );

    // 2. Direct Ethernet 169.254.0.0/16 allowed ONLY when allow_wired_ll && has_wired_ll_nic
    assert!(check_cluster_auth(ll_ip, &valid_headers, Some(&token), true, true).is_ok());
    assert_eq!(
        check_cluster_auth(ll_ip, &valid_headers, Some(&token), true, false)
            .unwrap_err()
            .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        check_cluster_auth(ll_ip, &valid_headers, Some(&token), false, true)
            .unwrap_err()
            .status(),
        StatusCode::FORBIDDEN
    );

    // 3. Valid LAN IP missing Bearer token -> 401 Unauthorized
    assert_eq!(
        check_cluster_auth(rfc_ip, &empty_headers, Some(&token), true, true)
            .unwrap_err()
            .status(),
        StatusCode::UNAUTHORIZED
    );
    assert!(check_cluster_auth(rfc_ip, &valid_headers, Some(&token), true, true).is_ok());
}

#[tokio::test]
async fn supervisor_epoch_fencing_409_training_lock_409_relay_and_active_probe() {
    // 1. Training lock active -> POST /oflo/cluster/start returns 409 Conflict
    let tmp_locked = TempDir::new().unwrap();
    let sup_locked = make_test_supervisor(&tmp_locked, Some(true), true);
    let (addr_l, tx_l, h_l) =
        start_cluster_daemon(Arc::clone(&sup_locked), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();
    let http = reqwest::Client::new();
    let r_lock = http
        .post(format!("http://{addr_l}/oflo/cluster/start"))
        .send()
        .await
        .unwrap();
    assert_eq!(r_lock.status(), reqwest::StatusCode::CONFLICT);
    let _ = tx_l.send(());
    let _ = h_l.await;

    // 2. Full live supervisor: start, stale epoch 409, peer RTT/2MiB goodput probe, SHA-256 relay, OfloNode status
    let tmp = TempDir::new().unwrap();
    let sup = make_test_supervisor(&tmp, Some(true), false);
    let payload = b"oflo-b13642-verified-relay-archive-content-0123456789";
    let (sha, _) = sup.artifact_relay.register_bytes(payload).unwrap();

    let (addr, tx, handle) =
        start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();

    // Start cluster (bumps epoch -> 1)
    let r_start = http
        .post(format!("http://{addr}/oflo/cluster/start"))
        .json(&ClusterPlanRequest {
            model_id: Some("glm-4.5-air".into()),
            model_path: None,
            alpha: None,
        })
        .send()
        .await
        .unwrap();
    assert_eq!(r_start.status(), reqwest::StatusCode::OK);
    let started: ClusterActionResponse = r_start.json().await.unwrap();
    assert!(started.ok);
    assert_eq!(started.status.as_ref().unwrap().cluster_epoch, 1);

    // Worker lease at epoch 5 succeeds, then stale epoch 4 returns 409 Conflict!
    let r_l5 = http
        .post(format!("http://{addr}/oflo/cluster/worker/lease"))
        .json(&WorkerLeaseRequest {
            lease_id: None,
            node_id: "worker-1".into(),
            coordinator_ip: "127.0.0.1".into(),
            cluster_epoch: 5,
            ttl_ms: 5000,
            role: "Backbone".into(),
            model_tag: "glm-4.5-air".into(),
            layer_start: 0,
            layer_end: 20,
            rpc_port: 50052,
            draft_port: 11440,
        })
        .send()
        .await
        .unwrap();
    assert_eq!(r_l5.status(), reqwest::StatusCode::OK);

    let r_stale = http
        .post(format!("http://{addr}/oflo/cluster/worker/lease"))
        .json(&WorkerLeaseRequest {
            lease_id: None,
            node_id: "worker-1".into(),
            coordinator_ip: "127.0.0.1".into(),
            cluster_epoch: 4, // Stale epoch!
            ttl_ms: 5000,
            role: "Backbone".into(),
            model_tag: "glm-4.5-air".into(),
            layer_start: 0,
            layer_end: 20,
            rpc_port: 50052,
            draft_port: 11440,
        })
        .send()
        .await
        .unwrap();
    assert_eq!(r_stale.status(), reqwest::StatusCode::CONFLICT);

    // Active peer RTT p50/p95 + 2 MiB TCP goodput probe over live loopback
    let metrics = probe_peer_link(
        "coord",
        "worker-1",
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        addr.port(),
        LinkClass::Loopback,
        10_000,
        None,
        3,
    )
    .await
    .expect("live peer probe must succeed");
    assert!(metrics.goodput_mbps > 10.0);
    assert!(metrics.rtt_ms_p95 >= metrics.rtt_ms_p50);

    // Coordinator-to-Peer SHA-256 LAN binary relay downloads & verifies exact SHA-256
    let dl_path = tmp.path().join("relayed.bin");
    let got_sha = fetch_artifact_from_coordinator(
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        addr.port(),
        LinkClass::Loopback,
        None,
        &sha,
        &dl_path,
    )
    .await
    .expect("SHA-256 artifact relay must succeed");
    assert_eq!(got_sha, sha);
    assert_eq!(fs::read(&dl_path).unwrap(), payload);

    // OfloNode standalone local control endpoint returns exact camelCase NodeApplianceStatusDto
    let r_node = http
        .get(format!("http://{addr}/oflo/node/status"))
        .send()
        .await
        .unwrap();
    assert_eq!(r_node.status(), reqwest::StatusCode::OK);
    let node_status: NodeApplianceStatusDto = r_node.json().await.unwrap();
    assert!(node_status.daemon_online);
    assert_eq!(node_status.operating_state, "ActiveBackbone");
    assert!(node_status.active_lease.is_some());

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn zero_zombie_job_object_deadman_reaper_kills_child_process_on_lease_expiry() {
    let tmp = TempDir::new().unwrap();
    let sup = make_test_supervisor(&tmp, Some(true), false);

    // Grant a short 250ms worker lease
    let now = Utc::now();
    *sup.worker_runtime.lock().unwrap() = Some(ActiveWorkerRuntime {
        lease: WorkerLease {
            lease_id: "deadman-test".into(),
            node_id: "worker-z".into(),
            coordinator_ip: "127.0.0.1".into(),
            cluster_epoch: 1,
            ttl_ms: 250,
            issued_at_utc: now,
            expires_at_utc: now + ChronoDuration::milliseconds(250),
        },
        role: "Backbone".into(),
        model_tag: "test".into(),
        layer_start: 0,
        layer_end: 8,
        rpc_port: 50052,
        draft_port: 11440,
        child: None,
        rpc_guard: None,
    });

    // Spawn a real long-lived OS child process bound to Windows Job Object / Unix PDEATHSIG
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("powershell.exe");
        c.args(["-NoProfile", "-NonInteractive", "-Command", "Start-Sleep -Seconds 30"]);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("sleep");
        c.arg("30");
        c
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    let child_guard = ZeroZombieChildGuard::spawn(cmd).expect("spawn child");
    let child_pid = child_guard.pid();
    assert!(is_process_alive(child_pid), "Child PID {child_pid} should be alive");
    sup.attach_worker_child(child_guard).unwrap();

    // Wait past deadman lease expiry and run reaper
    tokio::time::sleep(Duration::from_millis(320)).await;
    let reaped = sup.reap_expired_worker_lease(Utc::now()).await;
    assert!(reaped, "Expired worker lease must be reaped");
    assert!(sup.active_worker_lease().is_none());

    // Give OS a brief moment to finalize process table entry, then assert ZERO zombies!
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        !is_process_alive(child_pid),
        "Zero-zombie invariant violated: child PID {child_pid} still alive after deadman reap!"
    );
}

#[tokio::test]
async fn node_join_performs_real_coordinator_pin_claim_and_rejects_bad_pin_and_tailscale() {
    use crate::lan_server::{start_lan_server, LanServerState};
    use crate::models::OfloRole;
    use crate::ollama::OllamaCatalogService;
    use crate::telemetry::TelemetryStore;

    // 1. Start a live Coordinator LAN server (:11435 mock on ephemeral loopback port)
    let coord_tmp = TempDir::new().unwrap();
    let coord_state_dir = coord_tmp.path().join("state");
    fs::create_dir_all(&coord_state_dir).unwrap();
    let coord_cfg_store = Arc::new(OfloConfigStore::new(&coord_state_dir, None));
    let mut coord_cfg = OfloConfig {
        role: OfloRole::Cluster,
        machine_name: "MAIN-CLUSTER-SERVER".into(),
        ..OfloConfig::default()
    };
    coord_cfg.cluster.enabled = true;
    coord_cfg.cluster.is_coordinator = true;
    coord_cfg_store.save(coord_cfg, false).unwrap();

    let coord_pairing = Arc::new(LanPairingManager::new(Arc::clone(&coord_cfg_store)));
    let pin_info = coord_pairing.start_pairing(11434, 11435);
    let valid_pin = pin_info.pin.clone();

    let coord_lan = Arc::new(LanServerState::new(
        Arc::new(TelemetryStore::new(&coord_state_dir, None)),
        Arc::clone(&coord_cfg_store),
        Arc::clone(&coord_pairing),
        Arc::new(OllamaCatalogService::new(Arc::clone(&coord_cfg_store))),
        Arc::new(ServerModeController::new(None, Some(coord_state_dir))),
    ));
    let (coord_addr, coord_tx, coord_handle) = start_lan_server(coord_lan, 0).await.unwrap();

    // 2. Start a live Worker OfloNode supervisor (:11438 mock on ephemeral loopback port)
    let node_tmp = TempDir::new().unwrap();
    let node_sup = make_test_supervisor(&node_tmp, Some(true), false);
    let (node_addr, node_tx, node_handle) =
        start_cluster_daemon(Arc::clone(&node_sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();

    let http = reqwest::Client::new();

    // a) Empty / malformed PIN -> 400 Bad Request, not paired
    let r_bad_pin = http
        .post(format!("http://{node_addr}/oflo/node/join"))
        .json(&json!({
            "ip": "127.0.0.1",
            "pin": "12",
            "monitorPort": coord_addr.port(),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_bad_pin.status(), reqwest::StatusCode::BAD_REQUEST);
    assert!(!node_sup.build_node_appliance_status().coordinator.paired);

    // b) Tailscale CGNAT IP -> 403 Forbidden
    let r_ts = http
        .post(format!("http://{node_addr}/oflo/node/join"))
        .json(&json!({
            "ip": "100.64.0.1",
            "pin": valid_pin,
            "monitorPort": coord_addr.port(),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ts.status(), reqwest::StatusCode::FORBIDDEN);

    // c) Wrong 6-digit PIN -> 401 Unauthorized, does NOT persist token or set paired=true
    let wrong_pin = if valid_pin == "000000" { "111111" } else { "000000" };
    let r_wrong = http
        .post(format!("http://{node_addr}/oflo/node/join"))
        .json(&json!({
            "ip": "127.0.0.1",
            "pin": wrong_pin,
            "monitorPort": coord_addr.port(),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_wrong.status(), reqwest::StatusCode::UNAUTHORIZED);
    assert!(!node_sup.build_node_appliance_status().coordinator.paired);
    assert!(node_sup.config_store.load_secrets().paired_host_token.is_empty());

    // d) Valid 6-digit PIN -> 200 OK, persists paired_host_token, lan_host, & OfloRole::Cluster!
    let r_ok = http
        .post(format!("http://{node_addr}/oflo/node/join"))
        .json(&json!({
            "ip": "127.0.0.1",
            "pin": valid_pin,
            "transportMode": "EthernetDirect",
            "monitorPort": coord_addr.port(),
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(r_ok.status(), reqwest::StatusCode::OK);
    let cmd_res: NodeCommandResultDto = r_ok.json().await.unwrap();
    assert!(cmd_res.ok);
    let st = cmd_res.updated_status.expect("updated status");
    assert!(st.coordinator.paired);
    assert_eq!(st.coordinator.host_name, "MAIN-CLUSTER-SERVER");

    let persisted_cfg = node_sup.config_store.load();
    assert_eq!(persisted_cfg.role, OfloRole::Cluster);
    assert!(persisted_cfg.cluster.enabled);
    assert!(!persisted_cfg.cluster.is_coordinator);
    assert_eq!(
        persisted_cfg.lan_host.as_ref().map(|h| h.ip.as_str()),
        Some("127.0.0.1")
    );
    let persisted_token = node_sup.config_store.load_secrets().paired_host_token;
    assert!(
        persisted_token.len() >= 32,
        "Real claimed bearer token must be persisted"
    );

    let _ = node_tx.send(());
    let _ = node_handle.await;
    let _ = coord_tx.send(());
    let _ = coord_handle.await;
}

#[test]
fn base64_codec_round_trips_all_padding_lengths_and_rejects_corrupt_input() {
    for len in [0usize, 1, 2, 3, 4, 5, 17, 63, 64, 255] {
        let src: Vec<u8> = (0..len).map(|i| (i * 37 + 13) as u8).collect();
        let enc = encode_base64(&src);
        let dec = decode_base64(&enc).expect("valid base64");
        assert_eq!(dec, src, "Mismatch at len {len}");
    }
    assert!(decode_base64("abc").is_err());
    assert!(decode_base64("@@@@").is_err());
    assert!(decode_base64("====").is_err());
}

#[tokio::test]
async fn cluster_train_http_lifecycle_delta_sha256_tamper_checkpoint_stop_and_lan_server_mount()
{
    use crate::cluster::models::{ClusterTrainSyncStrategy, StorageBusType};
    use crate::lan_server::{start_lan_server, LanServerState};
    use crate::ollama::OllamaCatalogService;
    use crate::telemetry::TelemetryStore;
    use std::process::Stdio;

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let _ = store.ensure_host_auth_token();
    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let sm = Arc::new(ServerModeController::new(None, Some(state_dir.clone())));

    let lan_state = Arc::new(LanServerState::new(
        Arc::new(TelemetryStore::new(&state_dir, None)),
        Arc::clone(&store),
        Arc::clone(&pairing),
        Arc::new(OllamaCatalogService::new(Arc::clone(&store))),
        Arc::clone(&sm),
    ));
    let sup = Arc::clone(&lan_state.cluster_supervisor);

    // Configure Server PC local profile with a 24GB GPU
    {
        let mut local = sup.local_profile.lock().unwrap();
        local.node_id = "server-main".into();
        local.host_name = "SERVER-PC".into();
        local.lan_ip = "192.168.1.10".into();
        local.is_coordinator = true;
        local.node_mode = ClusterMachineRole::Server;
        local.contribute_host_hardware = true;
        local.link_class = LinkClass::WiredEthernet;
        local.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 4090".into(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_000,
            mem_bw_gbps: 1008.0,
            compute_tflops_fp16: 165.0,
            pcie_gen: 4,
            pcie_lanes: 16,
            bw_provenance: "measured".into(),
        }];
        local.storage_drives = vec![StorageDriveProfile {
            drive_root: "C:\\".into(),
            volume_label: "NVME".into(),
            bus_type: StorageBusType::Nvme,
            seq_read_mbps: 7000.0,
            rand4k_iops: 900_000.0,
            total_bytes: 2_000_000_000_000,
            free_bytes: 1_000_000_000_000,
            is_selected_fastest: true,
            provenance: "measured".into(),
        }];
    }

    // Register a non-contributing Host PC + a contributing OfloNode PC
    sup.register_peer(NodeHardwareProfile {
        node_id: "host-workstation".into(),
        host_name: "HOST-WORKSTATION".into(),
        lan_ip: "192.168.1.20".into(),
        is_coordinator: false,
        node_mode: ClusterMachineRole::Host,
        contribute_host_hardware: false,
        link_class: LinkClass::WiredEthernet,
        link_speed_mbps: 2500,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 4080".into(),
            vram_total_mb: 16_384,
            vram_free_mb: 15_000,
            mem_bw_gbps: 716.0,
            compute_tflops_fp16: 97.0,
            pcie_gen: 4,
            pcie_lanes: 16,
            bw_provenance: "measured".into(),
        }],
        ram_total_mb: 65_536,
        ram_free_mb: 48_000,
        online: true,
        ..NodeHardwareProfile::default()
    });
    sup.register_peer(NodeHardwareProfile {
        node_id: "oflo-node-rig".into(),
        host_name: "OFLO-NODE-1".into(),
        lan_ip: "192.168.1.30".into(),
        is_coordinator: false,
        node_mode: ClusterMachineRole::Host,
        contribute_host_hardware: true,
        link_class: LinkClass::WiredEthernet,
        link_speed_mbps: 2500,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 4070".into(),
            vram_total_mb: 12_288,
            vram_free_mb: 11_500,
            mem_bw_gbps: 504.0,
            compute_tflops_fp16: 58.0,
            pcie_gen: 4,
            pcie_lanes: 16,
            bw_provenance: "measured".into(),
        }],
        ram_total_mb: 32_768,
        ram_free_mb: 24_000,
        online: true,
        ..NodeHardwareProfile::default()
    });

    // Start live LAN server (:11435 mock) which mounts /oflo/cluster/train/* via build_cluster_router
    let (lan_addr, lan_tx, lan_handle) = start_lan_server(Arc::clone(&lan_state), 0)
        .await
        .unwrap();
    let client = OfloControlClient::new(Some(Arc::clone(&store)));

    // 1. Plan: non-contributing Host MUST be excluded; Server + OfloNode included
    let plan_res = client
        .post_cluster_train_plan(
            &ClusterTrainingPlanRequest {
                base_model: Some("qwen3-coder:30b".into()),
                method: Some("sft".into()),
                sync_strategy: Some(ClusterTrainSyncStrategy::DiLoCo),
                sync_every_steps: Some(8),
                total_rounds: Some(4),
                include_contributing_host: Some(true),
                nodes: None,
                ..ClusterTrainingPlanRequest::default()
            },
            "127.0.0.1",
            Some(lan_addr.port()),
            None,
            true,
        )
        .await;
    assert!(plan_res.ok, "plan failed: {}", plan_res.error);
    let plan = plan_res.data.unwrap();
    assert_eq!(plan.participants.len(), 2);
    assert!(plan.participants.iter().all(|p| p.node_id != "host-workstation"));
    assert!(plan.excluded_nodes.iter().any(|p| p.node_id == "host-workstation"));
    assert_eq!(plan.combined_vram_mb, 24_576 + 12_288);

    // 1b. Toggle Host contribute_host_hardware = true -> Host IS included in /oflo/cluster/train/plan!
    sup.peers
        .lock()
        .unwrap()
        .get_mut("host-workstation")
        .unwrap()
        .contribute_host_hardware = true;
    let plan_inc = client
        .post_cluster_train_plan(
            &ClusterTrainingPlanRequest {
                base_model: Some("qwen3-coder:30b".into()),
                method: Some("sft".into()),
                sync_strategy: Some(ClusterTrainSyncStrategy::DiLoCo),
                sync_every_steps: Some(8),
                total_rounds: Some(4),
                include_contributing_host: Some(true),
                nodes: None,
                ..ClusterTrainingPlanRequest::default()
            },
            "127.0.0.1",
            Some(lan_addr.port()),
            None,
            true,
        )
        .await
        .data
        .unwrap();
    assert_eq!(plan_inc.participants.len(), 3);
    assert!(plan_inc
        .participants
        .iter()
        .any(|p| p.node_id == "host-workstation" && p.shard_percent > 0.0));
    assert_eq!(plan_inc.combined_vram_mb, 24_576 + 16_384 + 12_288);

    // Reset Host back to non-contributing for the training run check below
    sup.peers
        .lock()
        .unwrap()
        .get_mut("host-workstation")
        .unwrap()
        .contribute_host_hardware = false;

    // 2. Activate cluster inference first, then verify /oflo/cluster/train/start pauses inference cleanly
    *sup.active.lock().unwrap() = true;
    let start_res = client
        .post_cluster_train_start(
            &ClusterTrainingPlanRequest {
                base_model: Some("qwen3-coder:30b".into()),
                method: Some("sft".into()),
                sync_strategy: Some(ClusterTrainSyncStrategy::DiLoCo),
                sync_every_steps: Some(8),
                total_rounds: Some(4),
                include_contributing_host: Some(true),
                nodes: None,
                ..ClusterTrainingPlanRequest::default()
            },
            "127.0.0.1",
            Some(lan_addr.port()),
            None,
            true,
        )
        .await;
    assert!(start_res.ok, "start failed: {}", start_res.error);
    assert!(
        !*sup.active.lock().unwrap(),
        "Cluster inference must be paused when cluster training starts"
    );
    let st_running = client
        .get_cluster_train_status("127.0.0.1", Some(lan_addr.port()), None, true)
        .await
        .data
        .unwrap();
    assert!(st_running.active);
    assert_eq!(st_running.base_model, "qwen3-coder:30b");
    assert_eq!(st_running.participants.len(), 2);

    // Verify /oflo/node/status reflects trainingCapable: true and active training participation
    let node_status = sup.build_node_appliance_status();
    assert!(node_status.training_capable);
    assert!(node_status.training_active);
    assert_eq!(
        node_status.training_base_model.as_deref(),
        Some("qwen3-coder:30b")
    );

    // 3. Migrate legacy v2.4 upload-delta/checkpoint test to canonical v2.5 round endpoints
    let req_client = reqwest::Client::new();
    let begin_resp = req_client
        .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/begin", lan_addr.port()))
        .json(&json!({
            "sessionId": "sess-v25-test",
            "round": 1,
            "baseModelTag": "qwen3-coder:30b",
            "baseModelDigest": "d30b",
            "totalSamples": 400
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(begin_resp.status(), StatusCode::OK);

    // Legacy v2.4 routes MUST be deleted (404 Not Found)!
    let legacy_up = req_client
        .post(format!("http://127.0.0.1:{}/oflo/cluster/train/upload-delta", lan_addr.port()))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(legacy_up.status(), StatusCode::NOT_FOUND);
    let legacy_cp = req_client
        .get(format!("http://127.0.0.1:{}/oflo/cluster/train/checkpoint/1", lan_addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(legacy_cp.status(), StatusCode::NOT_FOUND);

    // Tampered SHA-256 on v2.5 delta route MUST be rejected with HTTP 400!
    let d1_bytes = br#"{"tensors":{"lora_A":[1.0,2.0],"lora_B":[3.0,4.0]}}"#;
    let d1_sha = hex::encode(Sha256::digest(d1_bytes));
    let tamper_resp = req_client
        .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/delta", lan_addr.port()))
        .header("X-Oflo-Node-Id", "server-main")
        .header("X-Oflo-Sample-Count", "100")
        .header("X-Oflo-Sha256", "0".repeat(64))
        .body(d1_bytes.to_vec())
        .send()
        .await
        .unwrap();
    assert_eq!(tamper_resp.status(), StatusCode::BAD_REQUEST);

    // Valid binary delta upload #1 and #2
    let up1 = req_client
        .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/delta", lan_addr.port()))
        .header("X-Oflo-Node-Id", "server-main")
        .header("X-Oflo-Sample-Count", "300")
        .header("X-Oflo-Actual-Trained-Samples", "300")
        .header("X-Oflo-Steps-Completed", "10")
        .header("X-Oflo-Samples-Per-Sec", "3.0")
        .header("X-Oflo-Sha256", &d1_sha)
        .body(d1_bytes.to_vec())
        .send()
        .await
        .unwrap();
    assert_eq!(up1.status(), StatusCode::OK);

    let d2_bytes = br#"{"tensors":{"lora_A":[5.0,6.0],"lora_B":[7.0,8.0]}}"#;
    let d2_sha = hex::encode(Sha256::digest(d2_bytes));
    let up2 = req_client
        .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/delta", lan_addr.port()))
        .header("X-Oflo-Node-Id", "oflo-node-rig")
        .header("X-Oflo-Sample-Count", "100")
        .header("X-Oflo-Sha256", &d2_sha)
        .body(d2_bytes.to_vec())
        .send()
        .await
        .unwrap();
    assert_eq!(up2.status(), StatusCode::OK);

    // 4. Upload & fetch merged checkpoint with X-Oflo-Sha256 + If-None-Match 304 Not Modified!
    let cp_payload = br#"{"tensors":{"lora_A":[2.0,3.0]}}"#;
    let cp_up = req_client
        .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/checkpoint", lan_addr.port()))
        .body(cp_payload.to_vec())
        .send()
        .await
        .unwrap();
    assert_eq!(cp_up.status(), StatusCode::OK);
    let cp_sha = cp_up.headers().get("x-oflo-sha256").unwrap().to_str().unwrap().to_string();

    let cp_get = req_client
        .get(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/checkpoint", lan_addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(cp_get.status(), StatusCode::OK);
    assert_eq!(cp_get.headers().get("x-oflo-sha256").unwrap().to_str().unwrap(), cp_sha);
    assert_eq!(cp_get.bytes().await.unwrap().as_ref(), cp_payload);

    let cp_304 = req_client
        .get(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/checkpoint", lan_addr.port()))
        .header("If-None-Match", format!("\"{cp_sha}\""))
        .send()
        .await
        .unwrap();
    assert_eq!(cp_304.status(), StatusCode::NOT_MODIFIED);

    let cp_missing = req_client
        .get(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/99/checkpoint", lan_addr.port()))
        .send()
        .await
        .unwrap();
    assert_eq!(cp_missing.status(), StatusCode::NOT_FOUND);

    // 5. Attach a live child process and verify /oflo/cluster/train/stop reaps it via ZeroZombieChildGuard!
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("powershell.exe");
        c.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Start-Sleep -Seconds 30",
        ]);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = {
        let mut c = Command::new("sleep");
        c.arg("30");
        c
    };
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let child = ZeroZombieChildGuard::spawn(cmd).unwrap();
    let train_pid = child.pid();
    assert!(is_process_alive(train_pid));
    sup.attach_training_child(child).unwrap();

    let stop_res = client
        .post_cluster_train_stop("127.0.0.1", Some(lan_addr.port()), None, true)
        .await;
    assert!(stop_res.ok, "stop failed: {}", stop_res.error);
    assert!(!stop_res.data.unwrap().status.unwrap().active);
    tokio::time::sleep(Duration::from_millis(120)).await;
    assert!(
        !is_process_alive(train_pid),
        "Training worker PID {train_pid} must be reaped by ZeroZombieChildGuard on stop!"
    );

    // 6. Client-side Tailscale IP rejection returns 403 before touching the network
    let ts_res = client
        .get_cluster_train_status("100.64.0.99", Some(lan_addr.port()), None, true)
        .await;
    assert!(!ts_res.ok);
    assert_eq!(ts_res.status_code, 403);

    // 7. Handler-level RFC1918 / wired 169.254.0.0/16 / Tailscale 403 / unauth 401 checks on /oflo/cluster/train/*
    let host_token = store.ensure_host_auth_token().unwrap();
    let empty_hdrs = HeaderMap::new();
    let mut valid_hdrs = HeaderMap::new();
    valid_hdrs.insert(
        "authorization",
        format!("Bearer {host_token}").parse().unwrap(),
    );
    let mut bad_hdrs = HeaderMap::new();
    bad_hdrs.insert("authorization", "Bearer wrong-token".parse().unwrap());

    let sup_wired = make_test_supervisor(&tmp, Some(true), false);
    let ts_addr = SocketAddr::new("100.64.0.1".parse().unwrap(), 51000);
    let pub_addr = SocketAddr::new("8.8.8.8".parse().unwrap(), 51001);
    let rfc_addr = SocketAddr::new("192.168.1.42".parse().unwrap(), 51002);
    let ll_addr = SocketAddr::new("169.254.42.9".parse().unwrap(), 51003);

    // Tailscale & public IP -> 403 even with valid Bearer token
    assert_eq!(
        handle_cluster_train_status(
            ConnectInfo(ts_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup_wired)),
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        handle_cluster_train_plan(
            ConnectInfo(pub_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup_wired)),
            None,
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );

    // RFC1918 without Bearer token or with wrong Bearer token -> 401 Unauthorized
    assert_eq!(
        handle_cluster_train_status(
            ConnectInfo(rfc_addr),
            empty_hdrs.clone(),
            State(Arc::clone(&sup_wired)),
        )
        .await
        .status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        handle_cluster_train_stop(
            ConnectInfo(rfc_addr),
            bad_hdrs,
            State(Arc::clone(&sup_wired)),
            None,
        )
        .await
        .status(),
        StatusCode::UNAUTHORIZED
    );

    // RFC1918 and wired 169.254.0.0/16 with valid Bearer token -> 200 OK
    assert_eq!(
        handle_cluster_train_status(
            ConnectInfo(rfc_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup_wired)),
        )
        .await
        .status(),
        StatusCode::OK
    );
    assert_eq!(
        handle_cluster_train_status(
            ConnectInfo(ll_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup_wired)),
        )
        .await
        .status(),
        StatusCode::OK
    );

    // 169.254.0.0/16 WITHOUT physical wired link-local NIC -> 403 Forbidden
    let sup_no_wired_ll = make_test_supervisor(&tmp, Some(false), false);
    assert_eq!(
        handle_cluster_train_status(
            ConnectInfo(ll_addr),
            valid_hdrs,
            State(sup_no_wired_ll),
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );

    let _ = lan_tx.send(());
    let _ = lan_handle.await;
}

#[tokio::test]
async fn host_contribution_endpoint_upsert_remove_ttl_pooled_metrics_and_security_boundaries() {
    use crate::lan_server::{start_lan_server, LanServerState};
    use crate::models::OfloRole;
    use crate::ollama::OllamaCatalogService;
    use crate::telemetry::TelemetryStore;

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let host_token = store.ensure_host_auth_token().unwrap();

    let mut server_cfg = OfloConfig {
        role: OfloRole::Cluster,
        machine_name: "MAIN-SERVER".into(),
        ..OfloConfig::default()
    };
    server_cfg.cluster.enabled = true;
    server_cfg.cluster.set_node_mode(ClusterMachineRole::Server);
    server_cfg
        .cluster
        .set_transport_mode(ClusterTransportMode::EthernetDirect);
    store.save(server_cfg, false).unwrap();

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let sm = Arc::new(ServerModeController::new(None, Some(state_dir.clone())));
    let mut lan_state_inner = LanServerState::new(
        Arc::new(TelemetryStore::new(&state_dir, None)),
        Arc::clone(&store),
        Arc::clone(&pairing),
        Arc::new(OllamaCatalogService::new(Arc::clone(&store))),
        Arc::clone(&sm),
    );
    // Set live Server PC GPU info
    *lan_state_inner.latest_gpu.lock().unwrap() = GpuInfo {
        available: true,
        name: "RTX 5080".into(),
        utilization_pct: 20,
        vram_used_mb: 4_096,
        vram_total_mb: 16_384,
        temp_c: 55.0,
    };
    // Set wired NIC override for cluster supervisor
    let mut sup_inner = ClusterSupervisorState::new(
        Arc::clone(&store),
        Arc::clone(&pairing),
        Arc::clone(&sm),
    );
    sup_inner.wired_link_local_nic_override = Some(true);
    {
        let mut local = sup_inner.local_profile.lock().unwrap();
        local.node_id = "server-main".into();
        local.host_name = "MAIN-SERVER".into();
        local.lan_ip = "192.168.1.10".into();
        local.is_coordinator = true;
        local.node_mode = ClusterMachineRole::Server;
        local.contribute_host_hardware = true;
        local.ram_total_mb = 65_536;
        local.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 5080".into(),
            vram_total_mb: 16_384,
            vram_free_mb: 12_288,
            mem_bw_gbps: 960.0,
            compute_tflops_fp16: 120.0,
            pcie_gen: 5,
            pcie_lanes: 16,
            bw_provenance: "measured".into(),
        }];
    }
    // Register an active cluster-only OfloNode peer + an opted-out Host peer
    sup_inner.register_peer(NodeHardwareProfile {
        node_id: "oflo-node-1".into(),
        host_name: "OFLO-NODE-1".into(),
        lan_ip: "192.168.1.30".into(),
        is_coordinator: false,
        node_mode: ClusterMachineRole::Host,
        contribute_host_hardware: true,
        link_class: LinkClass::WiredEthernet,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 4070".into(),
            vram_total_mb: 12_288,
            vram_free_mb: 10_240,
            ..GpuDeviceSpec::default()
        }],
        ram_total_mb: 32_768,
        online: true,
        ..NodeHardwareProfile::default()
    });
    sup_inner.register_peer(NodeHardwareProfile {
        node_id: "host-opted-out".into(),
        host_name: "OPTED-OUT-HOST".into(),
        lan_ip: "192.168.1.40".into(),
        is_coordinator: false,
        node_mode: ClusterMachineRole::Host,
        contribute_host_hardware: false,
        link_class: LinkClass::WiredEthernet,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 4060".into(),
            vram_total_mb: 8_192,
            vram_free_mb: 8_000,
            ..GpuDeviceSpec::default()
        }],
        ram_total_mb: 32_768,
        online: true,
        ..NodeHardwareProfile::default()
    });
    // Register active lease for oflo-node-1 (Shared Contract B: contributingNodes strictly reflects active leases).
    sup_inner.lease_registry.upsert_heartbeat(
        Utc::now(),
        ClusterNodeCapability {
            node_id: "oflo-node-1".into(),
            host_name: "NODE-PC".into(),
            role: "node".into(),
            contribute_hardware: true,
            online: true,
            gpu_name: "RTX 4070".into(),
            vram_total_mb: 12_288,
            vram_free_mb: 10_240,
            ram_total_mb: 32_768,
            preferred_ip: "192.168.1.30".into(),
            ..ClusterNodeCapability::default()
        },
        None,
        Some(12),
    ).unwrap();
    lan_state_inner.cluster_supervisor = Arc::new(sup_inner);
    let lan_state = Arc::new(lan_state_inner);
    let sup = Arc::clone(&lan_state.cluster_supervisor);

    // Start BOTH :11435 mounted LAN server AND :11438 cluster daemon
    let (lan_addr, lan_tx, lan_handle) = start_lan_server(Arc::clone(&lan_state), 0)
        .await
        .unwrap();
    let (daemon_addr, daemon_tx, daemon_handle) =
        start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();

    let client = OfloControlClient::new(Some(Arc::clone(&store)));

    // 1. Baseline: ONLY Server PC + active OfloNode PC appear (opted-out Host strictly excluded!)
    let status0 = client
        .get_cluster_status("127.0.0.1", Some(daemon_addr.port()), None, true)
        .await
        .data
        .unwrap();
    assert_eq!(status0.contributing_nodes.len(), 2);
    assert!(status0
        .contributing_nodes
        .iter()
        .any(|n| n.node_id == "server-main" && n.role == "server" && n.is_local_machine));
    assert!(status0
        .contributing_nodes
        .iter()
        .any(|n| n.node_id == "oflo-node-1" && n.role == "node" && !n.is_local_machine));
    assert!(status0
        .contributing_nodes
        .iter()
        .all(|n| n.node_id != "host-opted-out"));

    // 2. Host PC reports contributeHostHardware == true via mounted :11435 route
    let host_report_on = HostContributionReport {
        node_id: "host-workstation".into(),
        machine_name: "WORKSTATION-PC".into(),
        lan_ip: "192.168.1.25".into(),
        contribute_host_hardware: true,
        gpu_name: "RTX 5070 Ti".into(),
        vram_total_mb: 16_384,
        vram_used_mb: 2_048,
        ram_total_mb: 65_536,
        util_pct: 40.0,
    };
    let up_res = client
        .report_host_contribution(
            &host_report_on,
            Some("127.0.0.1"),
            Some(lan_addr.port()),
            Some(&host_token),
            Some(true),
        )
        .await;
    assert!(up_res.ok, "contribute ON failed: {}", up_res.error);
    let up_body = up_res.data.unwrap();
    assert!(up_body.ok);
    assert!(up_body.contributing);
    assert_eq!(up_body.contributing_nodes.len(), 3);
    assert!(up_body
        .contributing_nodes
        .iter()
        .any(|n| n.node_id == "host-workstation"
            && n.role == "host"
            && n.vram_total_mb == 16_384));

    // Repeat heartbeat updates in-place with ZERO double-counting!
    let mut host_report_update = host_report_on.clone();
    host_report_update.vram_used_mb = 3_072;
    let up_res2 = client
        .report_host_contribution(
            &host_report_update,
            Some("127.0.0.1"),
            Some(daemon_addr.port()),
            Some(&host_token),
            Some(true),
        )
        .await
        .data
        .unwrap();
    assert_eq!(up_res2.contributing_nodes.len(), 3);
    assert_eq!(
        up_res2
            .contributing_nodes
            .iter()
            .find(|n| n.node_id == "host-workstation")
            .unwrap()
            .vram_used_mb,
        3_072
    );

    // /stats on :11435 reflects pooled VRAM (16384 + 12288 + 16384 = 45056) & contributingNodes
    let http = reqwest::Client::new();
    let stats_val: Value = http
        .get(format!("http://127.0.0.1:{}/stats", lan_addr.port()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stats_val["gpu"]["vramTotalMb"].as_i64(), Some(45_056));
    assert_eq!(
        stats_val["contributingNodes"].as_array().map(Vec::len),
        Some(3)
    );

    // /oflo/models and shared effective_vram_total_mb (used by /oflo/model & /oflo/slots) report exact pooled VRAM
    let loaded_server_cfg = store.load();
    assert_eq!(lan_state.effective_vram_total_mb(&loaded_server_cfg, true), 45_056);
    let models_res = client
        .get_models(Some("127.0.0.1"), Some(lan_addr.port()), Some(&host_token))
        .await;
    assert!(models_res.ok, "get_models failed: {}", models_res.error);
    assert_eq!(models_res.data.unwrap().gpu_vram_total_mb, 45_056);

    // 3. Host PC toggles contributeHostHardware == false -> IMMEDIATELY removed!
    let mut host_report_off = host_report_on.clone();
    host_report_off.contribute_host_hardware = false;
    let off_res = client
        .report_host_contribution(
            &host_report_off,
            Some("127.0.0.1"),
            Some(lan_addr.port()),
            Some(&host_token),
            Some(true),
        )
        .await;
    assert!(off_res.ok, "contribute OFF failed: {}", off_res.error);
    let off_body = off_res.data.unwrap();
    assert!(off_body.ok);
    assert!(!off_body.contributing);
    assert_eq!(off_body.contributing_nodes.len(), 2);
    assert!(off_body
        .contributing_nodes
        .iter()
        .all(|n| n.node_id != "host-workstation"));
    assert_eq!(lan_state.effective_vram_total_mb(&loaded_server_cfg, true), 28_672);

    // Verify /stats immediately reverted to Server + OfloNode ONLY (16384 + 12288 = 28672)
    let stats_after_off: Value = http
        .get(format!("http://127.0.0.1:{}/stats", lan_addr.port()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stats_after_off["gpu"]["vramTotalMb"].as_i64(), Some(28_672));
    assert_eq!(
        stats_after_off["contributingNodes"].as_array().map(Vec::len),
        Some(2)
    );

    // 4. Deterministic 30s TTL expiry verification
    let t0 = Utc::now();
    sup.record_host_contribution_at(
        &host_report_on,
        IpAddr::V4(Ipv4Addr::new(192, 168, 1, 25)),
        t0,
    )
    .unwrap();
    let before_expiry =
        sup.build_contributing_nodes_with_local_gpu(None, t0 + ChronoDuration::seconds(29));
    assert!(before_expiry
        .iter()
        .any(|n| n.node_id == "host-workstation"));
    let after_expiry =
        sup.build_contributing_nodes_with_local_gpu(None, t0 + ChronoDuration::seconds(31));
    assert!(after_expiry
        .iter()
        .all(|n| n.node_id != "host-workstation"));

    // 5. Security boundary checks on handle_cluster_peer_contribute:
    //    Tailscale 100.64.0.1 -> 403, public 8.8.8.8 -> 403, unauth RFC1918 -> 401,
    //    RFC1918 + Bearer -> 200, wired 169.254/16 + Bearer -> 200, non-wired 169.254/16 -> 403
    let empty_hdrs = HeaderMap::new();
    let mut valid_hdrs = HeaderMap::new();
    valid_hdrs.insert(
        "authorization",
        format!("Bearer {host_token}").parse().unwrap(),
    );
    let ts_addr = SocketAddr::new("100.64.0.1".parse().unwrap(), 52000);
    let pub_addr = SocketAddr::new("8.8.8.8".parse().unwrap(), 52001);
    let rfc_addr = SocketAddr::new("192.168.1.25".parse().unwrap(), 52002);
    let ll_addr = SocketAddr::new("169.254.42.9".parse().unwrap(), 52003);

    assert_eq!(
        handle_cluster_peer_contribute(
            ConnectInfo(ts_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup)),
            Json(host_report_on.clone()),
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        handle_cluster_peer_contribute(
            ConnectInfo(pub_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup)),
            Json(host_report_on.clone()),
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );
    assert_eq!(
        handle_cluster_peer_contribute(
            ConnectInfo(rfc_addr),
            empty_hdrs,
            State(Arc::clone(&sup)),
            Json(host_report_on.clone()),
        )
        .await
        .status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        handle_cluster_peer_contribute(
            ConnectInfo(rfc_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup)),
            Json(host_report_on.clone()),
        )
        .await
        .status(),
        StatusCode::OK
    );

    let mut ll_report = host_report_on.clone();
    ll_report.lan_ip = "169.254.42.9".into();
    assert_eq!(
        handle_cluster_peer_contribute(
            ConnectInfo(ll_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup)),
            Json(ll_report.clone()),
        )
        .await
        .status(),
        StatusCode::OK
    );

    // Tailscale IP inside JSON body -> 403 Forbidden
    let mut bad_body = host_report_on.clone();
    bad_body.lan_ip = "100.64.5.5".into();
    assert_eq!(
        handle_cluster_peer_contribute(
            ConnectInfo(rfc_addr),
            valid_hdrs.clone(),
            State(Arc::clone(&sup)),
            Json(bad_body),
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );

    // 169.254.0.0/16 WITHOUT physical wired link-local NIC -> 403 Forbidden
    let sup_no_ll = make_test_supervisor(&tmp, Some(false), false);
    assert_eq!(
        handle_cluster_peer_contribute(
            ConnectInfo(ll_addr),
            valid_hdrs,
            State(sup_no_ll),
            Json(ll_report),
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );

    // Client-side Tailscale rejection returns 403 before touching network
    let ts_client_res = client
        .report_host_contribution(
            &host_report_on,
            Some("100.64.0.9"),
            Some(lan_addr.port()),
            Some(&host_token),
            Some(true),
        )
        .await;
    assert!(!ts_client_res.ok);
    assert_eq!(ts_client_res.status_code, 403);

    let _ = daemon_tx.send(());
    let _ = daemon_handle.await;
    let _ = lan_tx.send(());
    let _ = lan_handle.await;
}

#[test]
fn mismatched_peer_node_id_vs_host_report_deduplicates_with_zero_double_counting_and_nonlocal_single_node_gpu()
{
    use crate::models::OfloRole;

    let tmp = TempDir::new().unwrap();
    let sup = make_test_supervisor(&tmp, Some(true), false);

    // Configure Server PC
    {
        let mut cfg = sup.config_store.load();
        cfg.role = OfloRole::Cluster;
        cfg.machine_name = "MAIN-SERVER".into();
        cfg.cluster.enabled = true;
        cfg.cluster.set_node_mode(ClusterMachineRole::Server);
        sup.config_store.save(cfg, false).unwrap();

        let mut local = sup.local_profile.lock().unwrap();
        local.node_id = "server-main".into();
        local.host_name = "MAIN-SERVER".into();
        local.lan_ip = "192.168.1.10".into();
        local.is_coordinator = true;
        local.node_mode = ClusterMachineRole::Server;
        local.contribute_host_hardware = true;
        local.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 5080".into(),
            vram_total_mb: 16_384,
            vram_free_mb: 12_288,
            ..GpuDeviceSpec::default()
        }];
    }

    // Register paired Host PC in `self.peers` under `node_id = "pc-workstation"`
    sup.register_peer(NodeHardwareProfile {
        node_id: "pc-workstation".into(),
        host_name: "WORKSTATION".into(),
        lan_ip: "192.168.1.25".into(),
        is_coordinator: false,
        node_mode: ClusterMachineRole::Host,
        contribute_host_hardware: false,
        link_class: LinkClass::WiredEthernet,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 5070 Ti".into(),
            vram_total_mb: 16_384,
            vram_free_mb: 14_336,
            ..GpuDeviceSpec::default()
        }],
        ram_total_mb: 65_536,
        online: true,
        ..NodeHardwareProfile::default()
    });

    let t0 = Utc::now();
    let server_gpu = GpuInfo {
        available: true,
        name: "RTX 5080".into(),
        utilization_pct: 10,
        vram_used_mb: 4_096,
        vram_total_mb: 16_384,
        temp_c: 52.0,
    };

    // C# StatsPoller posts contribute=true with a DIFFERENT nodeId ("host-workstation") but matching IP & machineName
    let report_on = HostContributionReport {
        node_id: "host-workstation".into(),
        machine_name: "WORKSTATION".into(),
        lan_ip: "192.168.1.25".into(),
        contribute_host_hardware: true,
        gpu_name: "RTX 5070 Ti".into(),
        vram_total_mb: 16_384,
        vram_used_mb: 2_048,
        ram_total_mb: 65_536,
        util_pct: 30.0,
    };
    sup.record_host_contribution_at(
        &report_on,
        IpAddr::V4(Ipv4Addr::new(192, 168, 1, 25)),
        t0,
    )
    .unwrap();

    let (pooled_on, nodes_on) = sup.build_pooled_gpu_summary(&server_gpu, t0);
    // Strictly 2 nodes (Server + Workstation ONCE), ZERO double-counting!
    assert_eq!(nodes_on.len(), 2, "Expected 2 unique nodes, got {nodes_on:?}");
    assert_eq!(pooled_on.vram_total_mb, 32_768);
    assert_eq!(pooled_on.vram_used_mb, 6_144);
    assert!(pooled_on.name.starts_with("2 GPUs pooled"));

    // Toggling OFF with mismatched nodeId immediately removes BOTH host_contributions AND peer flag
    let mut report_off = report_on.clone();
    report_off.contribute_host_hardware = false;
    sup.record_host_contribution_at(
        &report_off,
        IpAddr::V4(Ipv4Addr::new(192, 168, 1, 25)),
        t0 + ChronoDuration::seconds(1),
    )
    .unwrap();
    let (pooled_off, nodes_off) =
        sup.build_pooled_gpu_summary(&server_gpu, t0 + ChronoDuration::seconds(1));
    assert_eq!(nodes_off.len(), 1);
    assert_eq!(nodes_off[0].node_id, "server-main");
    assert_eq!(pooled_off.vram_total_mb, 16_384);
    assert_eq!(pooled_off.name, "RTX 5080");

    // Verify single-node non-local branch in build_pooled_gpu_summary never returns local_gpu
    let tmp_host = TempDir::new().unwrap();
    let sup_host = make_test_supervisor(&tmp_host, Some(true), false);
    {
        let mut cfg = sup_host.config_store.load();
        cfg.role = OfloRole::Cluster;
        cfg.machine_name = "OPTED-OUT-HOST".into();
        cfg.cluster.enabled = true;
        cfg.cluster.set_node_mode(ClusterMachineRole::Host);
        cfg.cluster.contribute_host_hardware = false;
        sup_host.config_store.save(cfg, false).unwrap();

        let mut local = sup_host.local_profile.lock().unwrap();
        local.node_id = "host-local".into();
        local.host_name = "OPTED-OUT-HOST".into();
        local.lan_ip = "192.168.1.25".into();
        local.is_coordinator = false;
        local.node_mode = ClusterMachineRole::Host;
        local.contribute_host_hardware = false;
    }
    sup_host.register_peer(NodeHardwareProfile {
        node_id: "server-remote".into(),
        host_name: "REMOTE-SERVER".into(),
        lan_ip: "192.168.1.10".into(),
        is_coordinator: true,
        node_mode: ClusterMachineRole::Server,
        contribute_host_hardware: true,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 5090".into(),
            vram_total_mb: 32_768,
            vram_free_mb: 28_000,
            ..GpuDeviceSpec::default()
        }],
        online: true,
        ..NodeHardwareProfile::default()
    });
    let local_host_gpu = GpuInfo {
        available: true,
        name: "RTX 4060".into(),
        utilization_pct: 80,
        vram_used_mb: 4_000,
        vram_total_mb: 8_192,
        temp_c: 70.0,
    };
    let (remote_only_gpu, remote_only_nodes) =
        sup_host.build_pooled_gpu_summary(&local_host_gpu, t0);
    assert_eq!(remote_only_nodes.len(), 1);
    assert!(!remote_only_nodes[0].is_local_machine);
    assert_eq!(remote_only_gpu.name, "RTX 5090");
    assert_eq!(remote_only_gpu.vram_total_mb, 32_768);
}

#[tokio::test]
async fn unified_control_plane_routes_heartbeat_range_relay_and_train_barrier() {
    let tmp = TempDir::new().unwrap();
    let sup = make_test_supervisor(&tmp, Some(true), false);
    *sup.router_push_url.lock().unwrap() = String::new();

    // Prepare a training bundle & a registered model file
    let staging = tmp.path().join("staging");
    fs::create_dir_all(&staging).unwrap();
    fs::write(staging.join("train_lora.py"), b"print('train')").unwrap();
    let bundle = sup.register_training_bundle_dir(&staging).unwrap();
    assert_eq!(bundle.file_count, 1);

    let model_blob = tmp.path().join("demo.gguf");
    let model_bytes: Vec<u8> = (0..131_072).map(|i| (i % 251) as u8).collect();
    fs::write(&model_blob, &model_bytes).unwrap();
    let manifest = sup
        .model_relay
        .register_model_paths(
            "demo:q4",
            Some("demo-digest"),
            "gguf",
            &[("demo.gguf".into(), model_blob)],
        )
        .unwrap();
    assert_eq!(manifest.files.len(), 1);

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 1) POST /oflo/cluster/config (loopback) + /oflo/cluster/worker/phase
    let cfg_resp = client
        .post(format!("{base}/oflo/cluster/config"))
        .json(&json!({ "leaseTtlSec": 10, "modelCacheCapGb": 80, "contributeHostHardware": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(cfg_resp.status(), StatusCode::OK);

    let phase_resp = client
        .post(format!("{base}/oflo/cluster/worker/phase"))
        .json(&json!({ "phase": "ready" }))
        .send()
        .await
        .unwrap();
    assert_eq!(phase_resp.status(), StatusCode::OK);

    // 2) POST /oflo/cluster/heartbeat + stale epoch 409 fencing
    let hb_resp = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({
            "leaseTtlSec": 10,
            "capability": {
                "nodeId": "host-1",
                "hostName": "HOST-1",
                "role": "host",
                "contributeHardware": true,
                "online": true,
                "vramTotalMb": 16303,
                "vramFreeMb": 15600,
                "ramTotalMb": 65536,
                "ramFreeMb": 48000,
                "linkClass": "ethernetDirect",
                "preferredIp": "192.168.137.2",
                "trainingVenvReady": true,
                "unslothAvailable": true,
                "llamaCppReady": true,
                "workerPhase": "ready"
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(hb_resp.status(), StatusCode::OK);

    sup.lease_registry.advance_epoch();
    let stale_resp = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({
            "clusterEpoch": 1,
            "capability": { "nodeId": "host-1", "contributeHardware": true, "online": true }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stale_resp.status(), StatusCode::CONFLICT);

    // 3) GET /oflo/cluster/status exposes leases, inferencePoolMode, clusterErrors
    let status_json: Value = client
        .get(format!("{base}/oflo/cluster/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status_json.get("leases").and_then(Value::as_array).is_some_and(|a| !a.is_empty()));
    assert!(status_json.get("inferencePoolMode").is_some());
    assert!(status_json.get("clusterErrors").is_some());

    // 4) Streaming HTTP Range (206 Partial Content) + X-Oflo-Sha256 on model file & bundle archive
    let range_resp = client
        .get(format!("{base}/oflo/cluster/models/demo-digest/files/0"))
        .header(header::RANGE, "bytes=1024-2047")
        .send()
        .await
        .unwrap();
    assert_eq!(range_resp.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        range_resp.headers().get("X-Oflo-Sha256").and_then(|v| v.to_str().ok()),
        Some(manifest.files[0].sha256.as_str())
    );
    let slice = range_resp.bytes().await.unwrap();
    assert_eq!(slice.as_ref(), &model_bytes[1024..2048]);

    let bm_resp = client
        .get(format!("{base}/oflo/cluster/training-bundle/manifest"))
        .send()
        .await
        .unwrap();
    assert_eq!(bm_resp.status(), StatusCode::OK);

    // 5) Training rounds begin -> shard -> delta -> barrier -> checkpoint -> workunits
    let begin_resp: Value = client
        .post(format!("{base}/oflo/cluster/train/rounds/begin"))
        .json(&json!({
            "sessionId": "s1",
            "round": 1,
            "totalSamples": 100,
            "model": {
                "modelTag": "demo:q4",
                "paramCountB": 7.0,
                "activeParamCountB": 7.0,
                "numLayers": 28,
                "hiddenSize": 3584,
                "intermediateSize": 18944,
                "numExperts": 1,
                "activeExperts": 1,
                "vocabSize": 151936,
                "quantBits": 4.0,
                "ggufSizeMb": 4300
            },
            "tier3Workunits": [{ "id": "t3-1", "taskKind": "blind_audit", "payload": {"k": 1} }]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(begin_resp["ok"], true);

    let shard_resp = client
        .get(format!("{base}/oflo/cluster/train/rounds/1/shard/host-1"))
        .send()
        .await
        .unwrap();
    assert_eq!(shard_resp.status(), StatusCode::OK);

    let wu_claim: Value = client
        .post(format!("{base}/oflo/cluster/train/workunits/claim"))
        .json(&json!({ "nodeId": "host-1" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(wu_claim["workUnit"]["id"], "t3-1");

    let wu_done = client
        .post(format!("{base}/oflo/cluster/train/workunits/t3-1/complete"))
        .json(&json!({ "nodeId": "host-1", "result": { "score": 0.99 } }))
        .send()
        .await
        .unwrap();
    assert_eq!(wu_done.status(), StatusCode::OK);

    // Release host-1 -> barrier unblocks cleanly for solo coordinator!
    let rel_resp = client
        .post(format!("{base}/oflo/cluster/lease/release"))
        .json(&json!({ "nodeId": "host-1", "reason": "toggle_off" }))
        .send()
        .await
        .unwrap();
    assert_eq!(rel_resp.status(), StatusCode::OK);

    let wake_resp = client
        .post(format!("{base}/oflo/cluster/worker/wake"))
        .json(&json!({ "reason": "test_wake" }))
        .send()
        .await
        .unwrap();
    assert_eq!(wake_resp.status(), StatusCode::OK);

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn train_round_begin_prevents_heartbeat_overwrite_and_session_end_resets_state() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let mut cfg = store.load();
    cfg.machine_name = "ServerPC".to_string();
    cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".to_string();
    cfg.active_model.digest = "sha256:abc123".to_string();
    cfg.active_model.size_bytes = 32_034_705_728;
    let train_dir = tmp.path().join("training");
    fs::create_dir_all(train_dir.join("logs")).unwrap();
    fs::create_dir_all(train_dir.join("state")).unwrap();
    fs::write(
        train_dir.join("logs").join("continuous-trainer-test.log"),
        "line-1\nline-2\nline-3\n",
    )
    .unwrap();
    fs::write(
        train_dir.join("state").join("run-lock.json"),
        r#"{"pid": 99999999}"#,
    )
    .unwrap();
    cfg.training_dir = train_dir.to_string_lossy().to_string();
    store.save(cfg, false).unwrap();

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
    let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
    sup.router_push_url.lock().unwrap().clear();

    // Give local coordinator 24 GB VRAM / 64 GB RAM profile for deterministic test
    {
        let mut lp = sup.local_profile.lock().unwrap();
        lp.ram_total_mb = 65_536;
        lp.ram_free_mb = 50_000;
        lp.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "Test-24GB".into(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            ..GpuDeviceSpec::default()
        }];
    }
    *sup.local_capability_override.lock().unwrap() = Some(ClusterNodeCapability {
        node_id: sup.node_id.clone(),
        host_name: "TestServerPC".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "Test-24GB".into(),
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        gpu_bw_gbps: Some(1008.0),
        link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        ..ClusterNodeCapability::default()
    });

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Register remote DESKTOP-UG77E1I worker via heartbeat
    let host_cap = json!({
        "nodeId": "node-desktop-ug77e1i",
        "hostName": "DESKTOP-UG77E1I",
        "role": "host",
        "contributeHardware": true,
        "online": true,
        "gpuName": "NVIDIA GeForce RTX 5080",
        "vramTotalMb": 16303,
        "vramFreeMb": 15600,
        "ramTotalMb": 31860,
        "ramFreeMb": 17200,
        "gpuBwGbps": 960.0,
        "linkClass": "ethernetSwitch",
        "preferredIp": "192.168.1.99",
        "trainingVenvReady": true,
        "unslothAvailable": true,
        "llamaCppReady": true,
        "workerPhase": "ready"
    });
    let hb1 = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
        .send()
        .await
        .unwrap();
    assert_eq!(hb1.status(), StatusCode::OK);
    assert!(!sup.is_cluster_training_active());

    // Begin training round 4 WITHOUT passing explicit model (tests tag+inflated bytes inference!)
    let begin_resp: Value = client
        .post(format!("{base}/oflo/cluster/train/rounds/begin"))
        .json(&json!({
            "sessionId": "sess-r4",
            "round": 4,
            "baseModelTag": "qwen4-35b-a3b:iq4xs",
            "baseModelDigest": "sha256:abc123",
            "parallelismMode": "data_parallel",
            "totalSamples": 100
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(begin_resp["ok"], true);
    assert!(
        sup.is_cluster_training_active(),
        "handle_train_round_begin MUST set is_cluster_training_active() == true"
    );
    assert!(sup.train_coordinator.has_active_round());

    // Verify remote worker lease has TrainShard assigned
    let lease_after_begin = sup
        .lease_registry
        .get_lease("node-desktop-ug77e1i")
        .expect("remote lease exists");
    assert!(
        matches!(lease_after_begin.assigned_work_unit, WorkUnitSpec::TrainShard { .. }),
        "Expected TrainShard after begin_round, got {:?}",
        lease_after_begin.assigned_work_unit
    );
    assert_eq!(lease_after_begin.assigned_training_tier, TrainingTier::CpuOffload);

    // Now trigger recompute_inference_pool_payload AND another heartbeat (3s later in live bug!)
    let _ = sup.recompute_inference_pool_payload(Utc::now());
    let hb2_json: Value = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hb2_json["workUnit"]["kind"], "trainShard");
    assert_eq!(hb2_json["assignedTrainingTier"], "cpu_offload");
    let lease_after_hb = sup
        .lease_registry
        .get_lease("node-desktop-ug77e1i")
        .unwrap();
    assert!(
        matches!(lease_after_hb.assigned_work_unit, WorkUnitSpec::TrainShard { .. }),
        "recompute_inference_pool_payload MUST NEVER overwrite TrainShard with RpcBackbone!"
    );

    // Verify GET /oflo/cluster/train/status enriches participants with live lease telemetry
    let train_status: Value = client
        .get(format!("{base}/oflo/cluster/train/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(train_status["active"], true);
    assert_eq!(train_status["currentRound"], 4);
    let p_host = train_status["participants"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["nodeId"] == "node-desktop-ug77e1i")
        .expect("host participant present");
    assert_eq!(p_host["workerPhase"], "ready");
    assert_eq!(p_host["assignedTrainingTier"], "cpu_offload");

    // Verify shared worker snapshot contract + /oflo/cluster/worker/status + /oflo/cluster/status
    sup.set_local_worker_snapshot(
        WorkerPhase::Training,
        None,
        Some(42.5),
        Some(1.85),
        Some(WorkUnitSpec::Standby),
    );
    let worker_st: Value = client
        .get(format!("{base}/oflo/cluster/worker/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(worker_st["ok"], true);
    assert_eq!(worker_st["phase"], "training");
    assert_eq!(worker_st["throughputMetric"], 1.85);

    let cluster_st: Value = client
        .get(format!("{base}/oflo/cluster/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cluster_st["localWorkerPhase"], "training");
    assert_eq!(cluster_st["localWorkerThroughput"], 1.85);
    assert!(cluster_st.get("localWorkerWorkUnit").is_some());

    // Verify empty-body POST /oflo/cluster/worker/wake succeeds with 200 OK
    let wake_empty = client
        .post(format!("{base}/oflo/cluster/worker/wake"))
        .send()
        .await
        .unwrap();
    assert_eq!(wake_empty.status(), StatusCode::OK);

    // Verify native Rust backend endpoints (/oflo/backend/telemetry & /oflo/backend/training/logs)
    let logs_json: Value = client
        .get(format!("{base}/oflo/backend/training/logs?tail=2"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(logs_json["ok"], true);
    assert_eq!(logs_json["totalLines"], 3);
    assert_eq!(logs_json["lines"], json!(["line-2", "line-3"]));

    let telem_json: Value = client
        .get(format!("{base}/oflo/backend/telemetry"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(telem_json["ok"], true);
    assert_eq!(telem_json["clusterTrainingActive"], true);
    assert!(telem_json.get("gpus").and_then(Value::as_array).is_some());

    // Verify stale dead-PID lockfile cleanup helper
    let cleaned = clean_stale_training_lockfiles(&train_dir.join("state")).unwrap();
    assert_eq!(cleaned, vec!["run-lock.json".to_string()]);

    // Verify POST /oflo/cluster/train/session/end restores is_cluster_training_active() == false
    let end_resp: Value = client
        .post(format!("{base}/oflo/cluster/train/session/end"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(end_resp["ok"], true);
    assert_eq!(end_resp["wasActive"], true);
    assert_eq!(end_resp["active"], false);
    assert!(!sup.is_cluster_training_active());
    assert!(!sup.train_coordinator.has_active_round());

    let lease_after_end = sup
        .lease_registry
        .get_lease("node-desktop-ug77e1i")
        .unwrap();
    assert!(
        !matches!(lease_after_end.assigned_work_unit, WorkUnitSpec::TrainShard { .. }),
        "Session end must clear TrainShard from remote worker lease"
    );

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn engine_bundle_endpoints_heartbeat_version_and_local_capability() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    let engine_dir = tmp.path().join("engine");
    let engine_bin = engine_dir.join("bin");
    fs::create_dir_all(&state_dir).unwrap();
    fs::create_dir_all(&engine_bin).unwrap();

    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let mut cfg = store.load();
    cfg.machine_name = "ServerPC".to_string();
    store.save(cfg, false).unwrap();

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
    let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
    sup.router_push_url.lock().unwrap().clear();

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 1) Before engine bundle is built -> 404 on manifest and archive, heartbeat omits engineBundleVersion
    let pre_manifest = client
        .get(format!("{base}/oflo/cluster/engine-bundle/manifest"))
        .send()
        .await
        .unwrap();
    assert_eq!(pre_manifest.status(), StatusCode::NOT_FOUND);

    let pre_archive = client
        .get(format!("{base}/oflo/cluster/engine-bundle/archive"))
        .send()
        .await
        .unwrap();
    assert_eq!(pre_archive.status(), StatusCode::NOT_FOUND);

    let pre_hb: Value = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({
            "leaseTtlSec": 12,
            "capability": {
                "nodeId": "node-worker-a",
                "hostName": "WORKER-A",
                "role": "host",
                "contributeHardware": true,
                "online": true,
                "preferredIp": "192.168.1.55"
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(pre_hb.get("engineBundleVersion").is_none());

    // 2) Populate engine binaries and build bundle
    fs::write(engine_bin.join("ggml-rpc-server.exe"), b"MZ-FAKE-RPC-SERVER-BINARY").unwrap();
    fs::write(engine_bin.join("llama-server.exe"), b"MZ-FAKE-LLAMA-SERVER-BINARY").unwrap();
    fs::write(engine_bin.join("ggml-cuda.dll"), b"MZ-FAKE-CUDA-DLL-PAYLOAD-0123456789").unwrap();

    let built = sup
        .model_relay
        .build_or_refresh_engine_bundle(std::slice::from_ref(&engine_dir))
        .expect("engine bundle should build");
    assert!(built.has_rpc_server);
    assert!(built.has_llama_server);

    let local_cap = sup.local_coordinator_capability();
    assert!(local_cap.rpc_server_ready);
    assert!(local_cap.llama_cpp_ready);

    // 3) Manifest endpoint returns built EngineBundleManifest
    let manifest_resp = client
        .get(format!("{base}/oflo/cluster/engine-bundle/manifest"))
        .send()
        .await
        .unwrap();
    assert_eq!(manifest_resp.status(), StatusCode::OK);
    let manifest_json: Value = manifest_resp.json().await.unwrap();
    assert_eq!(manifest_json["versionSha256"], built.version_sha256);
    assert_eq!(manifest_json["hasRpcServer"], true);
    assert_eq!(manifest_json["hasLlamaServer"], true);

    // 4) Archive endpoint streams full tar + SHA-256 ETag, 206 Range, and 304 If-None-Match
    let expected_etag = format!("\"{}\"", built.version_sha256);
    let full_resp = client
        .get(format!("{base}/oflo/cluster/engine-bundle/archive"))
        .send()
        .await
        .unwrap();
    assert_eq!(full_resp.status(), StatusCode::OK);
    assert_eq!(
        full_resp.headers().get(header::ETAG).and_then(|v| v.to_str().ok()),
        Some(expected_etag.as_str())
    );
    assert_eq!(
        full_resp.headers().get("X-Oflo-Sha256").and_then(|v| v.to_str().ok()),
        Some(built.version_sha256.as_str())
    );
    let full_bytes = full_resp.bytes().await.unwrap();
    assert_eq!(full_bytes.len() as u64, built.byte_length);

    let range_resp = client
        .get(format!("{base}/oflo/cluster/engine-bundle/archive"))
        .header(header::RANGE, "bytes=0-63")
        .send()
        .await
        .unwrap();
    assert_eq!(range_resp.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        range_resp.headers().get(header::ETAG).and_then(|v| v.to_str().ok()),
        Some(expected_etag.as_str())
    );
    let slice = range_resp.bytes().await.unwrap();
    assert_eq!(slice.as_ref(), &full_bytes[0..64]);

    let not_mod = client
        .get(format!("{base}/oflo/cluster/engine-bundle/archive"))
        .header(header::IF_NONE_MATCH, &expected_etag)
        .send()
        .await
        .unwrap();
    assert_eq!(not_mod.status(), StatusCode::NOT_MODIFIED);

    // 5) Heartbeat directive carries engineBundleVersion matching built manifest SHA-256
    let post_hb: Value = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({
            "leaseTtlSec": 12,
            "capability": {
                "nodeId": "node-worker-a",
                "hostName": "WORKER-A",
                "role": "host",
                "contributeHardware": true,
                "online": true,
                "preferredIp": "192.168.1.55"
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(post_hb["engineBundleVersion"], built.version_sha256);

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn cluster_status_deduplicates_host_entries_and_watchdog_clears_stale_training() {
    let tmp = TempDir::new().unwrap();
    let sup = make_test_supervisor(&tmp, Some(true), false);
    sup.router_push_url.lock().unwrap().clear();

    {
        let mut cfg = sup.config_store.load();
        cfg.machine_name = "MAIN-SERVER".to_string();
        cfg.cluster.set_node_mode(ClusterMachineRole::Server);
        sup.config_store.save(cfg, false).unwrap();

        let mut local = sup.local_profile.lock().unwrap();
        local.node_id = "node-main-server".to_string();
        local.host_name = "MAIN-SERVER".to_string();
        local.lan_ip = "192.168.1.10".to_string();
        local.is_coordinator = true;
        local.node_mode = ClusterMachineRole::Server;
        local.contribute_host_hardware = true;
        local.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 5090".into(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_000,
            ..GpuDeviceSpec::default()
        }];
    }

    // Inject duplicate Host PC entries directly into `peers` (simulating stale + reconnected IDs)
    {
        let mut peers = sup.peers.lock().unwrap();
        peers.insert(
            "DESKTOP-UG77E1I".to_string(),
            NodeHardwareProfile {
                node_id: "DESKTOP-UG77E1I".into(),
                host_name: "DESKTOP-UG77E1I".into(),
                lan_ip: "192.168.1.99".into(),
                is_coordinator: false,
                node_mode: ClusterMachineRole::Host,
                contribute_host_hardware: true,
                online: false,
                ..NodeHardwareProfile::default()
            },
        );
        peers.insert(
            "node-desktop-ug77e1i".to_string(),
            NodeHardwareProfile {
                node_id: "node-desktop-ug77e1i".into(),
                host_name: "DESKTOP-UG77E1I".into(),
                lan_ip: "192.168.1.99".into(),
                is_coordinator: false,
                node_mode: ClusterMachineRole::Host,
                contribute_host_hardware: true,
                online: true,
                gpus: vec![GpuDeviceSpec {
                    index: 0,
                    name: "RTX 5080".into(),
                    vram_total_mb: 16_384,
                    vram_free_mb: 15_000,
                    ..GpuDeviceSpec::default()
                }],
                ..NodeHardwareProfile::default()
            },
        );
    }

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Send heartbeats from both IDs for the same Host PC + a host contribution report under a 3rd ID
    for nid in ["DESKTOP-UG77E1I", "node-desktop-ug77e1i"] {
        let resp = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({
                "leaseTtlSec": 15,
                "capability": {
                    "nodeId": nid,
                    "hostName": "DESKTOP-UG77E1I",
                    "role": "host",
                    "contributeHardware": true,
                    "online": true,
                    "preferredIp": "192.168.1.99",
                    "vramTotalMb": 16384,
                    "vramFreeMb": 15000
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    let _ = sup.record_host_contribution_at(
        &HostContributionReport {
            node_id: "host-desktop-ug77e1i".into(),
            machine_name: "DESKTOP-UG77E1I".into(),
            lan_ip: "192.168.1.99".into(),
            contribute_host_hardware: true,
            gpu_name: "RTX 5080".into(),
            vram_total_mb: 16_384,
            vram_used_mb: 1_384,
            ram_total_mb: 32_768,
            util_pct: 12.0,
        },
        IpAddr::V4(Ipv4Addr::new(192, 168, 1, 99)),
        Utc::now(),
    );

    let status: Value = client
        .get(format!("{base}/oflo/cluster/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    let leases = status["leases"].as_array().unwrap();
    assert_eq!(leases.len(), 1, "expected 1 deduped lease, got {leases:?}");
    assert_eq!(leases[0]["nodeId"], "node-desktop-ug77e1i");

    let peers = status["peers"].as_array().unwrap();
    assert_eq!(peers.len(), 2, "expected server + 1 deduped host peer, got {peers:?}");

    let contrib = status["contributingNodes"].as_array().unwrap();
    assert_eq!(
        contrib.len(),
        2,
        "expected server + 1 deduped contributing host, got {contrib:?}"
    );

    // Staleness watchdog: active=true with updated_utc older than 20 min and no active round auto-clears!
    {
        let mut guard = sup.cluster_training.lock().unwrap();
        guard.status.active = true;
        guard.status.updated_utc = Some((Utc::now() - ChronoDuration::minutes(25)).to_rfc3339());
    }
    assert!(
        !sup.is_cluster_training_active(),
        "stale training flag (>20m without active round) must auto-clear"
    );
    assert!(!sup.cluster_training_status_snapshot().active);

    // Fresh active=true (<20 min) remains active
    {
        let mut guard = sup.cluster_training.lock().unwrap();
        guard.status.active = true;
        guard.status.updated_utc = Some((Utc::now() - ChronoDuration::minutes(5)).to_rfc3339());
    }
    assert!(sup.is_cluster_training_active());

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn cluster_router_accepts_3mib_round_delta_without_http_413() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let mut cfg = store.load();
    cfg.machine_name = "TestServerPC".into();
    cfg.cluster.set_node_mode(ClusterMachineRole::Server);
    cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".into();
    cfg.active_model.digest = "sha256:delta413test".into();
    store.save(cfg, false).unwrap();

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
    let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
    sup.router_push_url.lock().unwrap().clear();

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Initialize round 4 first
    let begin_resp = client
        .post(format!("{base}/oflo/cluster/train/rounds/begin"))
        .json(&json!({
            "sessionId": "sess-delta-3mib",
            "round": 4,
            "baseModelTag": "qwen4-35b-a3b:iq4xs",
            "baseModelDigest": "sha256:delta413test",
            "totalSamples": 100
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(begin_resp.status(), StatusCode::OK);

    // Upload a 3 MiB raw safetensors delta (> Axum's 2 MiB default limit!)
    let payload = vec![0x5Au8; 3 * 1024 * 1024];
    let payload_sha = hex::encode(Sha256::digest(&payload));
    let delta_resp = client
        .post(format!("{base}/oflo/cluster/train/rounds/4/delta"))
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .header("X-Oflo-Node-Id", sup.node_id.clone())
        .header("X-Oflo-Sample-Count", "64")
        .header("X-Oflo-Sha256", &payload_sha)
        .header("X-Oflo-Format", "safetensors")
        .body(payload.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(
        delta_resp.status(),
        StatusCode::OK,
        "3 MiB POST /oflo/cluster/train/rounds/4/delta MUST return HTTP 200 (NEVER 413!)"
    );
    let delta_json: Value = delta_resp.json().await.unwrap();
    assert_eq!(delta_json["ok"], true);
    assert_eq!(delta_json["bytesStored"], 3 * 1024 * 1024);
    assert_eq!(delta_json["sha256"], payload_sha);

    // Also verify 3 MiB merged checkpoint upload succeeds without 413
    let cp_resp = client
        .post(format!("{base}/oflo/cluster/train/rounds/4/checkpoint"))
        .header(header::CONTENT_TYPE, "application/octet-stream")
        .body(payload)
        .send()
        .await
        .unwrap();
    assert_eq!(cp_resp.status(), StatusCode::OK);

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn train_prewarm_activates_training_assigns_train_shard_and_survives_heartbeats() {
    use crate::cluster::worker_agent::is_same_warm_training_session;

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let mut cfg = store.load();
    cfg.machine_name = "TestServerPC".into();
    cfg.cluster.set_node_mode(ClusterMachineRole::Server);
    cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".into();
    cfg.active_model.digest = "sha256:prewarm35b".into();
    cfg.active_model.size_bytes = 19_400 * 1024 * 1024;
    store.save(cfg, false).unwrap();

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
    let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
    sup.router_push_url.lock().unwrap().clear();

    {
        let mut lp = sup.local_profile.lock().unwrap();
        lp.ram_total_mb = 65_536;
        lp.ram_free_mb = 50_000;
        lp.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "Test-24GB".into(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            ..GpuDeviceSpec::default()
        }];
    }
    *sup.local_capability_override.lock().unwrap() = Some(ClusterNodeCapability {
        node_id: sup.node_id.clone(),
        host_name: "TestServerPC".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "Test-24GB".into(),
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        gpu_bw_gbps: Some(1008.0),
        link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        ..ClusterNodeCapability::default()
    });

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Register remote RTX 5080 Host PC via heartbeat
    let host_cap = json!({
        "nodeId": "node-desktop-ug77e1i",
        "hostName": "DESKTOP-UG77E1I",
        "role": "host",
        "contributeHardware": true,
        "online": true,
        "gpuName": "NVIDIA GeForce RTX 5080",
        "vramTotalMb": 16303,
        "vramFreeMb": 15600,
        "ramTotalMb": 31860,
        "ramFreeMb": 17200,
        "gpuBwGbps": 960.0,
        "linkClass": "ethernetSwitch",
        "preferredIp": "192.168.1.99",
        "trainingVenvReady": true,
        "unslothAvailable": true,
        "llamaCppReady": true,
        "workerPhase": "ready"
    });
    let hb1 = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
        .send()
        .await
        .unwrap();
    assert_eq!(hb1.status(), StatusCode::OK);
    assert!(!sup.is_cluster_training_active());

    // Fire POST /oflo/cluster/train/prewarm at t=0s
    let prewarm_resp = client
        .post(format!("{base}/oflo/cluster/train/prewarm"))
        .json(&json!({
            "sessionId": "sess-parallel-prewarm",
            "baseModelTag": "qwen4-35b-a3b:iq4xs",
            "baseModelDigest": "sha256:prewarm35b",
            "loraR": 32,
            "loraAlpha": 64,
            "maxSeqLen": 2048,
            "syncEverySteps": 20,
            "parallelismMode": "data_parallel",
            "startRound": 0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(prewarm_resp.status(), StatusCode::OK);
    let prewarm_json: Value = prewarm_resp.json().await.unwrap();
    assert_eq!(prewarm_json["ok"], true);
    assert_eq!(prewarm_json["sessionId"], "sess-parallel-prewarm");
    let expected_combined: u64 = prewarm_json["participants"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["included"] == true)
        .map(|p| p["vramTotalMb"].as_u64().unwrap_or(0))
        .sum();
    assert!(expected_combined >= 16_303, "included participants must include RTX 5080: {prewarm_json}");
    assert_eq!(
        prewarm_json["combinedVramMb"].as_u64().unwrap_or(0),
        expected_combined
    );
    let prewarmed_nodes = prewarm_json["prewarmedRemoteNodes"].as_array().unwrap();
    assert!(
        prewarmed_nodes.iter().any(|v| v == "node-desktop-ug77e1i"),
        "RTX 5080 host must be in prewarmedRemoteNodes: {prewarmed_nodes:?}"
    );
    assert!(
        sup.is_cluster_training_active(),
        "POST /oflo/cluster/train/prewarm MUST set is_cluster_training_active() == true"
    );

    let lease_after_prewarm = sup
        .lease_registry
        .get_lease("node-desktop-ug77e1i")
        .expect("remote lease exists");
    assert!(
        matches!(
            lease_after_prewarm.assigned_work_unit,
            WorkUnitSpec::TrainShard { round: 0, .. }
                | WorkUnitSpec::TrainPipelineStage { round: 0, .. }
        ),
        "Expected TrainShard or TrainPipelineStage(round=0) after prewarm, got {:?}",
        lease_after_prewarm.assigned_work_unit
    );
    let prewarm_unit = lease_after_prewarm.assigned_work_unit.clone();

    // Subsequent inference recompute + heartbeats MUST NOT revert active training work unit to RpcBackbone!
    let _ = sup.recompute_inference_pool_payload(Utc::now());
    let hb2_json: Value = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        hb2_json["workUnit"]["kind"] == "trainShard"
            || hb2_json["workUnit"]["kind"] == "trainPipelineStage",
        "got {:?}",
        hb2_json["workUnit"]
    );
    assert_eq!(hb2_json["workUnit"]["round"], 0);
    let lease_after_hb = sup.lease_registry.get_lease("node-desktop-ug77e1i").unwrap();
    assert!(
        matches!(
            lease_after_hb.assigned_work_unit,
            WorkUnitSpec::TrainShard { .. } | WorkUnitSpec::TrainPipelineStage { .. }
        ),
        "Heartbeats after prewarm MUST NEVER revert training work unit to RpcBackbone!"
    );

    // Transition seamlessly from prewarm round 0 into real round 4
    let begin_resp = client
        .post(format!("{base}/oflo/cluster/train/rounds/begin"))
        .json(&json!({
            "sessionId": "sess-parallel-prewarm",
            "round": 4,
            "baseModelTag": "qwen4-35b-a3b:iq4xs",
            "baseModelDigest": "sha256:prewarm35b",
            "parallelismMode": "data_parallel",
            "loraR": 32,
            "loraAlpha": 64,
            "maxSeqLen": 2048,
            "syncEverySteps": 20,
            "totalSamples": 100
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(begin_resp.status(), StatusCode::OK);
    let round4_unit = sup
        .lease_registry
        .get_lease("node-desktop-ug77e1i")
        .unwrap()
        .assigned_work_unit;
    assert!(
        matches!(round4_unit, WorkUnitSpec::TrainShard { round: 4, .. }),
        "Expected TrainShard(round=4) after begin_round, got {:?}",
        round4_unit
    );
    assert!(
        is_same_warm_training_session(&prewarm_unit, &round4_unit),
        "is_same_warm_training_session MUST preserve warm worker from prewarm round 0 -> round 4!"
    );

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn train_prewarm_pipeline_stage0_supported_returns_two_stages_and_preserves_master_addr() {
    use crate::cluster::worker_agent::is_same_warm_training_session;

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let mut cfg = store.load();
    cfg.machine_name = "TestServerPC".into();
    cfg.cluster.set_node_mode(ClusterMachineRole::Server);
    cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".into();
    cfg.active_model.digest = "sha256:prewarmpp35b".into();
    cfg.active_model.size_bytes = 19_400 * 1024 * 1024;
    store.save(cfg, false).unwrap();

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
    let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
    sup.router_push_url.lock().unwrap().clear();

    {
        let mut lp = sup.local_profile.lock().unwrap();
        lp.ram_total_mb = 65_536;
        lp.ram_free_mb = 50_000;
        lp.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "Test-24GB".into(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            ..GpuDeviceSpec::default()
        }];
    }
    *sup.local_capability_override.lock().unwrap() = Some(ClusterNodeCapability {
        node_id: sup.node_id.clone(),
        host_name: "TestServerPC".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "Test-24GB".into(),
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        gpu_bw_gbps: Some(1008.0),
        link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        ..ClusterNodeCapability::default()
    });

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Register remote 16GB RTX 5080 Host PC over Direct Ethernet
    let host_cap = json!({
        "nodeId": "node-desktop-ug77e1i",
        "hostName": "DESKTOP-UG77E1I",
        "role": "host",
        "contributeHardware": true,
        "online": true,
        "gpuName": "NVIDIA GeForce RTX 5080",
        "vramTotalMb": 16303,
        "vramFreeMb": 15600,
        "ramTotalMb": 31860,
        "ramFreeMb": 17200,
        "gpuBwGbps": 960.0,
        "linkClass": "ethernetDirect",
        "preferredIp": "192.168.137.2",
        "trainingVenvReady": true,
        "unslothAvailable": true,
        "llamaCppReady": true,
        "workerPhase": "ready"
    });
    let hb1 = client
        .post(format!("{base}/oflo/cluster/heartbeat"))
        .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
        .send()
        .await
        .unwrap();
    assert_eq!(hb1.status(), StatusCode::OK);

    // Prewarm with pipelineStage0Supported=true + masterAddr + masterPort
    let prewarm_resp = client
        .post(format!("{base}/oflo/cluster/train/prewarm"))
        .json(&json!({
            "sessionId": "sess-pp-prewarm",
            "baseModelTag": "qwen4-35b-a3b:iq4xs",
            "baseModelDigest": "sha256:prewarmpp35b",
            "loraR": 32,
            "loraAlpha": 64,
            "maxSeqLen": 2048,
            "syncEverySteps": 20,
            "parallelismMode": "auto",
            "pipelineStage0Supported": true,
            "masterAddr": "192.168.137.1",
            "masterPort": 29512,
            "startRound": 0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(prewarm_resp.status(), StatusCode::OK);
    let prewarm_json: Value = prewarm_resp.json().await.unwrap();
    assert_eq!(prewarm_json["ok"], true);
    assert_eq!(
        prewarm_json["plan"]["parallelismMode"],
        "pipeline_model_parallel",
        "Expected auto pipeline selection in plan: {prewarm_json}"
    );
    let stages = prewarm_json["plan"]["pipelineStages"]
        .as_array()
        .expect("plan.pipelineStages must be present");
    assert_eq!(stages.len(), 2, "Expected 2 pipeline stages: {stages:?}");
    let s0_start = stages[0]["layerStart"].as_u64().unwrap();
    let s0_end = stages[0]["layerEnd"].as_u64().unwrap();
    let s1_start = stages[1]["layerStart"].as_u64().unwrap();
    let s1_end = stages[1]["layerEnd"].as_u64().unwrap();
    assert_eq!(s0_start, 0);
    assert_eq!(s0_end, s1_start);
    assert_eq!(s1_end, 40, "Stages must sum to num_layers (40): {stages:?}");
    assert_eq!((s0_end - s0_start) + (s1_end - s1_start), 40);
    assert_eq!(stages[0]["masterAddr"], "192.168.137.1");
    assert_eq!(stages[1]["masterAddr"], "192.168.137.1");
    assert_eq!(stages[0]["masterPort"], 29512);
    assert_eq!(stages[1]["masterPort"], 29512);

    let prewarm_unit = sup
        .lease_registry
        .get_lease("node-desktop-ug77e1i")
        .expect("remote lease exists")
        .assigned_work_unit;
    match &prewarm_unit {
        WorkUnitSpec::TrainPipelineStage {
            round: 0,
            stage_plan,
            ..
        } => {
            assert_eq!(stage_plan.stage_index, 1);
            assert_eq!(stage_plan.master_addr, "192.168.137.1");
            assert_eq!(stage_plan.master_port, 29512);
        }
        other => panic!("Expected TrainPipelineStage(round=0) on remote lease, got {other:?}"),
    }

    // Transition into Round 1 with pipelineStage0Supported=true preserves warm pipeline session
    let begin_resp = client
        .post(format!("{base}/oflo/cluster/train/rounds/begin"))
        .json(&json!({
            "sessionId": "sess-pp-prewarm",
            "round": 1,
            "baseModelTag": "qwen4-35b-a3b:iq4xs",
            "baseModelDigest": "sha256:prewarmpp35b",
            "parallelismMode": "auto",
            "pipelineStage0Supported": true,
            "masterAddr": "192.168.137.1",
            "masterPort": 29512,
            "loraR": 32,
            "loraAlpha": 64,
            "maxSeqLen": 2048,
            "syncEverySteps": 20,
            "totalSamples": 100
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(begin_resp.status(), StatusCode::OK);
    let begin_json: Value = begin_resp.json().await.unwrap();
    assert_eq!(begin_json["plan"]["parallelismMode"], "pipeline_model_parallel");
    let round1_unit = sup
        .lease_registry
        .get_lease("node-desktop-ug77e1i")
        .unwrap()
        .assigned_work_unit;
    assert!(matches!(
        round1_unit,
        WorkUnitSpec::TrainPipelineStage { round: 1, .. }
    ));
    assert!(is_same_warm_training_session(&prewarm_unit, &round1_unit));

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn worker_wake_accepts_paired_token_and_new_contract_a_routes_work() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Arc::new(OfloConfigStore::new(tmp.path(), None));
    let mut sec = store.load_secrets();
    sec.host_auth_token = "local-node-token-11111111111111111111111111111111".into();
    sec.paired_host_token = "coord-paired-tok-22222222222222222222222222222222".into();
    store.save_secrets(&sec).unwrap();

    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let sm = Arc::new(ServerModeController::new(None, None));
    let sup = Arc::new(ClusterSupervisorState::new(Arc::clone(&store), pairing, sm));

    let rfc_addr: SocketAddr = "192.168.1.55:50000".parse().unwrap();
    let mut paired_hdrs = HeaderMap::new();
    paired_hdrs.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer coord-paired-tok-22222222222222222222222222222222"),
    );
    // CoordinatorIngress MUST reject paired_host_token (only local host_auth_token allowed)
    assert!(guard_cluster_req_scoped(&sup, rfc_addr.ip(), &paired_hdrs, AuthScope::CoordinatorIngress).is_err());
    // WorkerWake MUST accept paired_host_token (NET-6 fix!)
    assert!(guard_cluster_req_scoped(&sup, rfc_addr.ip(), &paired_hdrs, AuthScope::WorkerWake).is_ok());

    let (addr, tx, handle) = start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
        .await
        .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Workunit enqueue -> list -> claim -> complete roundtrip + 409 stale SHA
    let enq = client
        .post(format!("{base}/oflo/cluster/train/workunits/enqueue"))
        .json(&json!({
            "round": 7,
            "workunits": [{
                "id": "wu-r7-1",
                "taskKind": "fresh_eval",
                "checkpointRound": 6,
                "checkpointSha256": "abc123",
                "baseModelDigest": "d35b",
                "payload": { "items": 10 }
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(enq.status(), StatusCode::OK);

    let list: Value = client
        .get(format!("{base}/oflo/cluster/train/rounds/7/workunits?waitSec=0"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list["workunits"].as_array().unwrap().len(), 1);

    let stale = client
        .post(format!("{base}/oflo/cluster/train/workunits/wu-r7-1/complete"))
        .json(&json!({
            "nodeId": "eval-1",
            "checkpointSha256": "wrong-sha",
            "result": { "loss": 0.5 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stale.status(), StatusCode::CONFLICT);

    let ok_done = client
        .post(format!("{base}/oflo/cluster/train/workunits/wu-r7-1/complete"))
        .json(&json!({
            "nodeId": "eval-1",
            "checkpointSha256": "abc123",
            "result": { "loss": 0.5 }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok_done.status(), StatusCode::OK);

    // Demote endpoint records model-scoped demotion
    let dem = client
        .post(format!("{base}/oflo/cluster/train/rounds/7/demote"))
        .json(&json!({
            "nodeId": "host-1",
            "modelDigest": "d35b",
            "fromTier": "cpu_offload",
            "toTier": "eval_offload",
            "maxSeqLenCap": 768,
            "reason": "cuda_oom"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(dem.status(), StatusCode::OK);
    assert!(sup.train_coordinator.demotions_snapshot().contains_key("host-1"));

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn train_plan_includes_active_contributing_host_lease() {
    let tmp = tempfile::tempdir().unwrap();
    let sup = make_test_supervisor(&tmp, Some(true), false);
    {
        let mut local = sup.local_profile.lock().unwrap();
        local.node_id = "node-serverpc".into();
        local.host_name = "SERVERPC".into();
        local.lan_ip = "192.168.137.1".into();
        local.is_coordinator = true;
        local.node_mode = ClusterMachineRole::Server;
        local.contribute_host_hardware = true;
        local.link_class = LinkClass::WiredEthernet;
        local.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "RTX PRO 4000".into(),
            vram_total_mb: 24_467,
            vram_free_mb: 23_800,
            mem_bw_gbps: 1008.0,
            compute_tflops_fp16: 120.0,
            ..GpuDeviceSpec::default()
        }];
        local.ram_total_mb = 65_536;
        local.ram_free_mb = 50_000;
    }
    // Only registered via active lease heartbeat (NOT in `sup.peers`).
    sup.lease_registry
        .upsert_heartbeat_with_route(
            Utc::now(),
            ClusterNodeCapability {
                node_id: "node-desktop-ug77e1i".into(),
                host_name: "DESKTOP-UG77E1I".into(),
                role: "host".into(),
                contribute_hardware: true,
                online: true,
                gpu_name: "RTX 5080".into(),
                vram_total_mb: 16_303,
                vram_free_mb: 15_600,
                ram_total_mb: 31_860,
                ram_free_mb: 17_200,
                gpu_bw_gbps: Some(960.0),
                preferred_ip: "192.168.137.2".into(),
                link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
                ..ClusterNodeCapability::default()
            },
            None,
            Some(60),
            Some("192.168.137.2".into()),
            Some("192.168.137.1".into()),
            Some(12.0),
        )
        .unwrap();

    let (addr, tx, handle) =
        start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();
    let client = reqwest::Client::new();
    let plan: ClusterTrainingPlan = client
        .post(format!("http://{addr}/oflo/cluster/train/plan"))
        .json(&json!({}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();

    assert!(
        plan.active_gpu_count >= 2,
        "expected >=2 active GPUs, got {}",
        plan.active_gpu_count
    );
    assert_eq!(plan.combined_vram_mb, 40_770);
    assert!(plan
        .participants
        .iter()
        .any(|p| p.node_id == "node-desktop-ug77e1i" && p.included));

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn multi_nic_bound_listener_meta_routes_per_peer_url_and_conservatively_downgrades_link_class() {
    let tmp = tempfile::tempdir().unwrap();
    let sup = make_test_supervisor(&tmp, Some(true), false);

    // Listener 1: Wired Direct Ethernet (192.168.137.1)
    let wired_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let wired_port = wired_listener.local_addr().unwrap().port();
    let wired_meta = BoundListenerMeta {
        local_ip: IpAddr::V4(Ipv4Addr::new(192, 168, 137, 1)),
        port: wired_port,
        link_class: LinkClass::WiredEthernet,
        wire_link_class: WireLinkClass::EthernetDirect,
        adapter_name: "Ethernet".into(),
        is_link_local: false,
    };
    let wired_app = build_cluster_router(Arc::clone(&sup)).layer(Extension(wired_meta.clone()));
    let wired_srv = tokio::spawn(async move {
        let _ = axum::serve(
            wired_listener,
            wired_app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    // Listener 2: Home Wi-Fi LAN (192.168.1.10)
    let wifi_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let wifi_port = wifi_listener.local_addr().unwrap().port();
    let wifi_meta = BoundListenerMeta {
        local_ip: IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)),
        port: wifi_port,
        link_class: LinkClass::Wifi,
        wire_link_class: WireLinkClass::LanWifi,
        adapter_name: "Wi-Fi".into(),
        is_link_local: false,
    };
    let wifi_app = build_cluster_router(Arc::clone(&sup)).layer(Extension(wifi_meta.clone()));
    let wifi_srv = tokio::spawn(async move {
        let _ = axum::serve(
            wifi_listener,
            wifi_app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    *sup.bound_endpoints.lock().unwrap() = vec![wired_meta, wifi_meta];

    let client = reqwest::Client::new();

    // Case 1: Wired-claiming peer hitting Wi-Fi listener -> downgraded to LanWifi, 25s TTL, Wi-Fi URL!
    let mut peer_claims_wired = ClusterNodeCapability {
        node_id: "peer-over-wifi".into(),
        host_name: "LAPTOP-WIFI".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.1.44".into(),
        supported_delta_formats: vec!["safetensors+zstd".into(), "safetensors".into()],
        ..ClusterNodeCapability::default()
    };
    let dir_wifi: crate::cluster::HeartbeatDirective = client
        .post(format!("http://127.0.0.1:{wifi_port}/oflo/cluster/heartbeat"))
        .json(&json!({ "capability": peer_claims_wired, "leaseTtlSec": 12 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(dir_wifi.effective_link_class, Some(WireLinkClass::LanWifi));
    assert_eq!(dir_wifi.lease_ttl_sec, 25);
    assert_eq!(
        dir_wifi.coordinator_base_url.as_deref(),
        Some(format!("http://192.168.1.10:{wifi_port}").as_str())
    );
    assert_eq!(dir_wifi.preferred_delta_format.as_deref(), Some("safetensors+zstd"));

    // Case 2: Wired peer hitting wired listener -> keeps EthernetDirect, 12s TTL, Wired URL!
    peer_claims_wired.node_id = "peer-over-eth".into();
    peer_claims_wired.host_name = "RIG-ETH".into();
    peer_claims_wired.preferred_ip = "192.168.137.2".into();
    let dir_eth: crate::cluster::HeartbeatDirective = client
        .post(format!("http://127.0.0.1:{wired_port}/oflo/cluster/heartbeat"))
        .json(&json!({ "capability": peer_claims_wired, "leaseTtlSec": 12 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(dir_eth.effective_link_class, Some(WireLinkClass::EthernetDirect));
    assert_eq!(dir_eth.lease_ttl_sec, 12);
    assert_eq!(
        dir_eth.coordinator_base_url.as_deref(),
        Some(format!("http://192.168.137.1:{wired_port}").as_str())
    );

    // Case 3: Wi-Fi peer hitting wired listener -> conservative min(EthernetDirect, LanWifi) == LanWifi (25s)!
    let mut wifi_peer_on_eth = peer_claims_wired;
    wifi_peer_on_eth.node_id = "peer-wifi-on-eth".into();
    wifi_peer_on_eth.host_name = "WIFI-ON-ETH".into();
    wifi_peer_on_eth.preferred_ip = "192.168.137.9".into();
    wifi_peer_on_eth.link_class = WireLinkClass::LanWifi;
    let dir_mixed: crate::cluster::HeartbeatDirective = client
        .post(format!("http://127.0.0.1:{wired_port}/oflo/cluster/heartbeat"))
        .json(&json!({ "capability": wifi_peer_on_eth, "leaseTtlSec": 12 }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(dir_mixed.effective_link_class, Some(WireLinkClass::LanWifi));
    assert_eq!(dir_mixed.lease_ttl_sec, 25);

    wired_srv.abort();
    wifi_srv.abort();
}

#[tokio::test]
async fn http_v28_zstd_delta_409_hint_sidecar_negotiation_and_status_telemetry() {
    let tmp = tempfile::tempdir().unwrap();
    let sup = make_test_supervisor(&tmp, Some(true), false);
    let (addr, tx, handle) =
        start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // Register a Wi-Fi worker lease
    let wifi_cap = ClusterNodeCapability {
        node_id: "wifi-http".into(),
        host_name: "WIFI-HTTP".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 16_384,
        vram_free_mb: 15_000,
        ram_total_mb: 32_768,
        ram_free_mb: 24_000,
        link_class: WireLinkClass::LanWifi,
        preferred_ip: "192.168.1.60".into(),
        estimated_bandwidth_mbps: 200.0,
        supported_delta_formats: vec!["safetensors+zstd".into(), "safetensors".into()],
        ..ClusterNodeCapability::default()
    };
    sup.lease_registry
        .upsert_heartbeat(Utc::now(), wifi_cap, None, Some(25))
        .unwrap();

    // Seed checkpoints for rounds 0..=3 and begin round 4
    let cp0 = sup.train_coordinator.store_checkpoint(0, vec![sup.node_id.clone()], 8, b"c0").unwrap();
    let cp2 = sup.train_coordinator.store_checkpoint(2, vec![sup.node_id.clone()], 8, b"c2").unwrap();
    let cp3 = sup.train_coordinator.store_checkpoint(3, vec![sup.node_id.clone()], 8, b"c3").unwrap();

    let begin_resp = client
        .post(format!("{base}/oflo/cluster/train/rounds/begin"))
        .json(&json!({
            "sessionId": "sess-http-v28",
            "round": 4,
            "totalSamples": 32,
            "parallelismMode": "data_parallel"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(begin_resp.status(), StatusCode::OK);

    let mut zstd_delta = crate::cluster::train_coordinator::ZSTD_FRAME_MAGIC.to_vec();
    zstd_delta.extend_from_slice(b"fake-zstd-lora-delta-payload");
    let zstd_sha = hex::encode(Sha256::digest(&zstd_delta));
    let raw_sha = hex::encode(Sha256::digest(b"raw-uncompressed-lora-delta"));

    // 1. tau = 3 -> HTTP 409 JSON with resyncRequired + latestCheckpointRound/Sha256
    let r_stale = client
        .post(format!("{base}/oflo/cluster/train/rounds/1/delta"))
        .header("Content-Type", "application/octet-stream")
        .header("X-Oflo-Node-Id", "wifi-http")
        .header("X-Oflo-Sample-Count", "8")
        .header("X-Oflo-Sha256", &zstd_sha)
        .header("X-Oflo-Raw-Sha256", &raw_sha)
        .header("X-Oflo-Raw-Bytes", "256")
        .header("X-Oflo-Delta-Format", "safetensors+zstd")
        .header("X-Oflo-Payload-Kind", "delta")
        .header("X-Oflo-Wire-Dtype", "bf16")
        .header("X-Oflo-Base-Checkpoint-Round", "0")
        .header("X-Oflo-Base-Checkpoint-Sha256", &cp0.sha256)
        .header("X-Oflo-Sync-Mode", "async_bounded")
        .body(zstd_delta.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(r_stale.status(), StatusCode::CONFLICT);
    let stale_body: serde_json::Value = r_stale.json().await.unwrap();
    assert_eq!(stale_body["resyncRequired"], true);
    assert_eq!(stale_body["stalenessTau"], 3);
    assert_eq!(stale_body["latestCheckpointRound"], 3);
    assert_eq!(stale_body["latestCheckpointSha256"], cp3.sha256);

    // 2. tau = 1 (cp2 vs cp3) -> HTTP 200 OK accepted into async queue
    let r_ok = client
        .post(format!("{base}/oflo/cluster/train/rounds/3/delta"))
        .header("Content-Type", "application/octet-stream")
        .header("X-Oflo-Node-Id", "wifi-http")
        .header("X-Oflo-Sample-Count", "8")
        .header("X-Oflo-Sha256", &zstd_sha)
        .header("X-Oflo-Raw-Sha256", &raw_sha)
        .header("X-Oflo-Raw-Bytes", "256")
        .header("X-Oflo-Delta-Format", "safetensors+zstd")
        .header("X-Oflo-Payload-Kind", "delta")
        .header("X-Oflo-Wire-Dtype", "bf16")
        .header("X-Oflo-Base-Checkpoint-Round", "2")
        .header("X-Oflo-Base-Checkpoint-Sha256", &cp2.sha256)
        .header("X-Oflo-Sync-Mode", "async_bounded")
        .body(zstd_delta)
        .send()
        .await
        .unwrap();
    assert_eq!(r_ok.status(), StatusCode::OK);
    let ok_body: serde_json::Value = r_ok.json().await.unwrap();
    assert_eq!(ok_body["isAsync"], true);
    assert_eq!(ok_body["stalenessTau"], 1);

    // 3. Commit round 4 canonical checkpoint with X-Oflo-Consumed-Async-Keys & X-Oflo-Async-Telemetry
    let canonical_bytes = b"canonical-uncompressed-checkpoint-round-4".to_vec();
    let canonical_sha = hex::encode(Sha256::digest(&canonical_bytes));
    let telem_hdr = json!({
        "asyncAcceptedCount": 1,
        "asyncRejectedStaleCount": 1,
        "asyncRejectedCosineCount": 0,
        "lastStalenessTau": 1,
        "deltaCompressionRatio": 1.9,
        "baselineStackSps": 10.0,
        "currentStackSps": 14.5
    })
    .to_string();
    let cp_up = client
        .post(format!("{base}/oflo/cluster/train/rounds/4/checkpoint"))
        .header("Content-Type", "application/octet-stream")
        .header("X-Oflo-Consumed-Async-Keys", "wifi-http:3")
        .header("X-Oflo-Async-Telemetry", telem_hdr)
        .body(canonical_bytes.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(cp_up.status(), StatusCode::OK);

    // 4. Upload optional .bin.zst sidecar (`?sidecar=zstd`)
    let mut sc_bytes = crate::cluster::train_coordinator::ZSTD_FRAME_MAGIC.to_vec();
    sc_bytes.extend_from_slice(b"compressed-r4-sidecar");
    let sc_sha = hex::encode(Sha256::digest(&sc_bytes));
    let sc_up = client
        .post(format!("{base}/oflo/cluster/train/rounds/4/checkpoint?sidecar=zstd"))
        .header("Content-Type", "application/octet-stream")
        .header("X-Oflo-Sha256", &sc_sha)
        .header("X-Oflo-Raw-Sha256", &canonical_sha)
        .body(sc_bytes.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(sc_up.status(), StatusCode::OK);

    // 5. GET /checkpoint with X-Oflo-Accept-Formats: safetensors+zstd,safetensors -> serves sidecar WITHOUT Content-Encoding: zstd!
    let dl_zstd = client
        .get(format!("{base}/oflo/cluster/train/rounds/4/checkpoint"))
        .header("X-Oflo-Accept-Formats", "safetensors+zstd,safetensors")
        .send()
        .await
        .unwrap();
    assert_eq!(dl_zstd.status(), StatusCode::OK);
    assert!(
        dl_zstd.headers().get(header::CONTENT_ENCODING).is_none(),
        "MUST NEVER set Content-Encoding: zstd"
    );
    assert_eq!(
        dl_zstd.headers().get("x-oflo-format").and_then(|v| v.to_str().ok()),
        Some("safetensors+zstd")
    );
    assert_eq!(
        dl_zstd.headers().get("x-oflo-sha256").and_then(|v| v.to_str().ok()),
        Some(sc_sha.as_str())
    );
    assert_eq!(
        dl_zstd.headers().get("x-oflo-raw-sha256").and_then(|v| v.to_str().ok()),
        Some(canonical_sha.as_str())
    );
    assert_eq!(dl_zstd.bytes().await.unwrap().as_ref(), sc_bytes.as_slice());

    // 6. GET /checkpoint with X-Oflo-Accept-Formats: safetensors -> serves canonical .bin!
    let dl_raw = client
        .get(format!("{base}/oflo/cluster/train/rounds/4/checkpoint"))
        .header("X-Oflo-Accept-Formats", "safetensors")
        .send()
        .await
        .unwrap();
    assert_eq!(dl_raw.status(), StatusCode::OK);
    assert_eq!(
        dl_raw.headers().get("x-oflo-format").and_then(|v| v.to_str().ok()),
        Some("safetensors")
    );
    assert_eq!(
        dl_raw.headers().get("x-oflo-sha256").and_then(|v| v.to_str().ok()),
        Some(canonical_sha.as_str())
    );
    assert_eq!(
        dl_raw.headers().get("x-oflo-raw-sha256").and_then(|v| v.to_str().ok()),
        Some(canonical_sha.as_str())
    );
    assert_eq!(dl_raw.bytes().await.unwrap().as_ref(), canonical_bytes.as_slice());

    // 7. GET /oflo/cluster/status exposes boundCoordinatorEndpoints & async/monotonic telemetry
    let status_json: serde_json::Value = client
        .get(format!("{base}/oflo/cluster/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(status_json["boundCoordinatorEndpoints"].as_array().is_some_and(|a| !a.is_empty()));
    assert_eq!(status_json["training"]["asyncAcceptedCount"], 1);
    assert_eq!(status_json["training"]["asyncRejectedStaleCount"], 1);
    assert_eq!(status_json["training"]["lastStalenessTau"], 1);
    let ratio = status_json["training"]["deltaCompressionRatio"]
        .as_f64()
        .expect("deltaCompressionRatio");
    assert!(ratio > 1.5, "expected sidecar/delta compression ratio > 1.5, got {ratio}");

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn node_remote_update_status_and_push_validate_sha_and_empty_payload() {
    let dir = tempfile::tempdir().unwrap();
    let cfg_store = Arc::new(OfloConfigStore::new(dir.path(), None));
    std::fs::write(
        dir.path().join("oflo-config.json"),
        r#"{"schemaVersion":2,"role":"Node"}"#,
    )
    .unwrap();
    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&cfg_store)));
    let sm = Arc::new(ServerModeController::new(None, Some(dir.path().to_path_buf())));
    let sup = Arc::new(ClusterSupervisorState::new(cfg_store, pairing, sm));

    let (addr, tx, handle) =
        start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 1. GET /oflo/node/update/status returns standaloneNode=true & autoUpdateEnabled=true
    let st_resp: serde_json::Value = client
        .get(format!("{base}/oflo/node/update/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st_resp["ok"], true);
    assert_eq!(st_resp["app"], "OfloNode");
    assert_eq!(st_resp["standaloneNode"], true);
    assert_eq!(st_resp["autoUpdateEnabled"], true);

    // 2. POST /oflo/node/update/push with empty body -> 400 Bad Request
    let empty_resp = client
        .post(format!("{base}/oflo/node/update/push"))
        .header("X-Oflo-Update-Version", "5.0.0")
        .body(Vec::<u8>::new())
        .send()
        .await
        .unwrap();
    assert_eq!(empty_resp.status(), StatusCode::BAD_REQUEST);

    // 3. POST /oflo/node/update/push with SHA-256 mismatch -> 422 Unprocessable Entity
    let bad_sha_resp = client
        .post(format!("{base}/oflo/node/update/push"))
        .header("X-Oflo-Update-Version", "5.0.0")
        .header("X-Oflo-Update-Sha256", "0".repeat(64))
        .body(b"not-a-valid-zip-payload".to_vec())
        .send()
        .await
        .unwrap();
    assert_eq!(bad_sha_resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(!sup.node_update_in_progress.load(std::sync::atomic::Ordering::SeqCst));

    // 4. Training active without force defers cleanly with 200 OK { deferred: true }
    *sup.local_worker_phase.lock().unwrap() = (WorkerPhase::Training, None, None);
    let def_resp: serde_json::Value = client
        .post(format!("{base}/oflo/node/update/push"))
        .header("X-Oflo-Update-Version", "3.0.1")
        .body(b"payload".to_vec())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(def_resp["ok"], true);
    assert_eq!(def_resp["deferred"], true);
    assert_eq!(def_resp["restartInitiated"], false);

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn supervisor_container_train_start_dispatches_worker_directive_drains_and_stops_cleanly() {
    use crate::cluster::container_train::{
        BoxFuture, ContainerLaunchSpec, ContainerProcessLauncher, InferenceDrainHooks,
        InferenceDrainResult, WorkerDrainTarget,
    };
    use tempfile::TempDir;

    let drain_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    struct TestDrain {
        log: Arc<Mutex<Vec<String>>>,
    }
    impl InferenceDrainHooks for TestDrain {
        fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
            let l = Arc::clone(&self.log);
            Box::pin(async move {
                l.lock().unwrap().push("drain:local".into());
                InferenceDrainResult {
                    node_id: "coord".into(),
                    target_ip: Some("127.0.0.1".into()),
                    ok: true,
                    stopped_processes: vec!["ollama.exe".into()],
                    vram_free_mb_after: Some(15_000),
                    error: None,
                }
            })
        }
        fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
            let l = Arc::clone(&self.log);
            Box::pin(async move {
                l.lock().unwrap().push(format!("drain:{}", t.node_id));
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
            let l = Arc::clone(&self.log);
            Box::pin(async move {
                l.lock().unwrap().push("restore:local".into());
                Ok(())
            })
        }
        fn restore_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
            let l = Arc::clone(&self.log);
            Box::pin(async move {
                l.lock().unwrap().push(format!("restore:{}", t.node_id));
                Ok(())
            })
        }
    }
    struct TestLauncher {
        log: Arc<Mutex<Vec<String>>>,
    }
    impl ContainerProcessLauncher for TestLauncher {
        fn launch(
            &self,
            _spec: &ContainerLaunchSpec,
            _log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            self.log.lock().unwrap().push("launch:coord".into());
            Ok(None)
        }
        fn cleanup_container(&self, _name: &str) {}
    }

    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let mut cfg = store.load();
    cfg.training_dir = tmp.path().join("training").to_string_lossy().into_owned();
    store.save(cfg, false).unwrap();
    let _ = store.ensure_host_auth_token();
    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
    let sm = Arc::new(ServerModeController::new(None, Some(state_dir)));
    let sup = Arc::new(ClusterSupervisorState::new(store, pairing, sm));
    {
        let mut local = sup.local_profile.lock().unwrap();
        local.gpus = vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 5080".into(),
            vram_total_mb: 16_384,
            vram_free_mb: 15_500,
            mem_bw_gbps: 960.0,
            compute_tflops_fp16: 120.0,
            pcie_gen: 5,
            pcie_lanes: 16,
            bw_provenance: "measured".into(),
        }];
    }
    sup.container_orchestrator.set_drain_hooks(Arc::new(TestDrain {
        log: Arc::clone(&drain_log),
    }));
    sup.container_orchestrator.set_launcher(Arc::new(TestLauncher {
        log: Arc::clone(&drain_log),
    }));

    // Register a paired worker peer + active lease
    sup.register_peer(NodeHardwareProfile {
        node_id: "node-worker-1".into(),
        host_name: "DESKTOP-WORKER".into(),
        lan_ip: "169.254.42.11".into(),
        node_mode: ClusterMachineRole::Host,
        contribute_host_hardware: true,
        link_class: LinkClass::WiredEthernet,
        gpus: vec![GpuDeviceSpec {
            index: 0,
            name: "RTX 4070".into(),
            vram_total_mb: 12_288,
            vram_free_mb: 11_800,
            mem_bw_gbps: 504.0,
            compute_tflops_fp16: 65.0,
            pcie_gen: 4,
            pcie_lanes: 16,
            bw_provenance: "measured".into(),
        }],
        online: true,
        ..NodeHardwareProfile::default()
    });
    let _ = sup.lease_registry.upsert_heartbeat_with_route(
        Utc::now(),
        ClusterNodeCapability {
            node_id: "node-worker-1".into(),
            host_name: "DESKTOP-WORKER".into(),
            role: "node".into(),
            contribute_hardware: true,
            online: true,
            preferred_ip: "169.254.42.11".into(),
            vram_total_mb: 12_288,
            vram_free_mb: 11_800,
            ..ClusterNodeCapability::default()
        },
        None,
        Some(12),
        Some("169.254.42.11".into()),
        Some("169.254.42.10".into()),
        Some(0.3),
    );

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    let start_resp: ClusterTrainingActionResponse = client
        .post(format!("{base}/oflo/cluster/train/start"))
        .json(&serde_json::json!({
            "baseModel": "Qwen/Qwen2.5-7B-Instruct",
            "method": "dpo",
            "containerEngine": true,
            "trainerBackend": "trl",
            "parallelismMode": "pipeline_1f1b",
            "requireCluster": true
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(start_resp.ok, "start failed: {}", start_resp.message);
    let st = start_resp.status.unwrap();
    assert!(st.active);
    assert!(st.container_engine);
    assert_eq!(st.trainer_backend.as_deref(), Some("trl"));
    assert_eq!(st.parallelism_mode.as_deref(), Some("pipeline_1f1b"));

    // Verify worker received WorkUnitSpec::ContainerTrainWorker directive with image_tag: None (cross-vendor auto-match)!
    let worker_lease = sup.lease_registry.get_lease("node-worker-1").unwrap();
    assert!(matches!(
        worker_lease.assigned_work_unit,
        WorkUnitSpec::ContainerTrainWorker {
            drain_inference_before_launch: true,
            image_tag: None,
            continuous: true,
            ..
        }
    ));

    // Verify continuous loop telemetry projects 1-to-1 into GET /oflo/cluster/train/status
    let cur_epoch = sup.container_orchestrator.snapshot().run_epoch;
    sup.container_orchestrator
        .record_telemetry(
            cur_epoch,
            ContainerTelemetrySnapshot {
                state: "running".into(),
                continuous_enabled: true,
                round: 3,
                completed_rounds: 2,
                loop_health: "healthy".into(),
                pause_reason: None,
                best_eval_loss: Some(0.92),
                best_adapter_version: Some("round_2".into()),
                rollback_count: 1,
                consecutive_failures: 0,
                consecutive_rejections: 1,
                ..ContainerTelemetrySnapshot::default()
            },
        )
        .unwrap();
    let mid_run_json: serde_json::Value = client
        .get(format!("{base}/oflo/cluster/train/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(mid_run_json["continuousEnabled"], true);
    assert_eq!(mid_run_json["round"], 3);
    assert_eq!(mid_run_json["completedRounds"], 2);
    assert_eq!(mid_run_json["loopHealth"], "healthy");
    assert_eq!(mid_run_json["bestEvalLoss"], 0.92);
    assert_eq!(mid_run_json["bestAdapterVersion"], "round_2");
    assert_eq!(mid_run_json["rollbackCount"], 1);
    assert_eq!(mid_run_json["consecutiveFailures"], 0);
    assert_eq!(mid_run_json["consecutiveRejections"], 1);

    // Verify terminal SSE state flips GET /oflo/cluster/train/status active -> false immediately
    sup.container_orchestrator
        .record_telemetry(
            cur_epoch,
            ContainerTelemetrySnapshot {
                state: "completed".into(),
                ..ContainerTelemetrySnapshot::default()
            },
        )
        .unwrap();
    let after_done: ClusterTrainingStatusSnapshot = client
        .get(format!("{base}/oflo/cluster/train/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        !after_done.active,
        "GET /oflo/cluster/train/status must report active=false once orchestrator completes!"
    );

    // Verify POST /oflo/cluster/config preserves & updates allowDegradedSolo, containerEngine, trainerBackend, requireCluster, parallelismMode!
    let cfg_resp: serde_json::Value = client
        .post(format!("{base}/oflo/cluster/config"))
        .json(&serde_json::json!({
            "containerEngine": true,
            "trainerBackend": "unsloth",
            "requireCluster": false,
            "allowDegradedSolo": true,
            "parallelismMode": "pipeline_1f1b"
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cfg_resp["ok"], true);
    assert_eq!(cfg_resp["allowDegradedSolo"], true);
    assert_eq!(cfg_resp["trainerBackend"], "unsloth");
    let reloaded_cfg = sup.config_store.load();
    assert_eq!(reloaded_cfg.cluster.training.allow_degraded_solo, Some(true));
    assert_eq!(reloaded_cfg.cluster.training.trainer_backend, "unsloth");
    assert_eq!(
        reloaded_cfg.cluster.training.parallelism_mode,
        crate::cluster::models::ParallelismMode::PipelineModelParallel
    );

    // Verify drain executed BEFORE launch for BOTH coordinator and worker!
    {
        let ev = drain_log.lock().unwrap();
        let launch_idx = ev.iter().position(|e| e == "launch:coord").unwrap();
        assert!(ev.iter().position(|e| e == "drain:local").unwrap() < launch_idx);
        assert!(ev.iter().position(|e| e == "drain:node-worker-1").unwrap() < launch_idx);
    }

    // Stop restores drained inference & resets worker back to Standby
    let stop_resp: ClusterTrainingActionResponse = client
        .post(format!("{base}/oflo/cluster/train/stop"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(stop_resp.ok);
    assert!(!sup.is_cluster_training_active());
    assert_eq!(
        sup.lease_registry.get_lease("node-worker-1").unwrap().assigned_work_unit,
        WorkUnitSpec::Standby
    );
    {
        let ev = drain_log.lock().unwrap();
        assert!(ev.iter().any(|e| e == "restore:local"));
        assert!(ev.iter().any(|e| e == "restore:node-worker-1"));
    }

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn p0_cluster_training_stop_exited_child_telemetry_and_config_patch() {
    let tmp = TempDir::new().unwrap();
    let sup = make_test_supervisor(&tmp, None, false);

    // 1. Session-scoped stop MUST stop prewarm/manual training when train_coordinator has no rounds.
    {
        let mut guard = sup.cluster_training.lock().unwrap();
        guard.status.active = true;
        guard.status.updated_utc = Some(Utc::now().to_rfc3339());
    }
    assert!(sup.is_cluster_training_active());
    let (was_active, snap) = sup.stop_cluster_training_scoped(Some("session-no-round"));
    assert!(was_active, "session-scoped stop must stop active non-round training");
    assert!(!snap.active);
    assert!(!sup.is_cluster_training_active());

    // 2. Exited worker_child MUST immediately clear is_cluster_training_active() without waiting 20 min.
    #[cfg(windows)]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/C", "exit", "0"]);
        c
    };
    #[cfg(not(windows))]
    let mut cmd = Command::new("true");
    cmd.stdout(Stdio::null()).stderr(Stdio::null());
    let child = ZeroZombieChildGuard::spawn(cmd).unwrap();
    {
        let mut guard = sup.cluster_training.lock().unwrap();
        guard.status.active = true;
        guard.status.updated_utc = Some(Utc::now().to_rfc3339());
        guard.worker_child = Some(child);
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        !sup.is_cluster_training_active(),
        "is_cluster_training_active() must return false once worker_child has exited"
    );
    assert!(!sup.cluster_training_status_snapshot().active);

    // 3. Stale training-status.json on disk must be reported idle when training is inactive,
    //    and /oflo/cluster/config must patch trainingEnabled & syncEverySteps.
    let cfg = sup.config_store.load();
    let state_dir = sup.config_store.resolve_training_dir(Some(&cfg)).join("state");
    fs::create_dir_all(&state_dir).unwrap();
    fs::write(
        state_dir.join("training-status.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "active": true,
            "clusterTrainingActive": true,
            "state": "running",
            "globalStep": 32,
            "completedRounds": 4,
            "loopHealth": "healthy"
        }))
        .unwrap(),
    )
    .unwrap();

    let (addr, tx, handle) = start_cluster_daemon(
        Arc::clone(&sup),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        0,
    )
    .await
    .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    let telem: serde_json::Value = client
        .get(format!("{base}/oflo/backend/telemetry"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(telem["clusterTrainingActive"], false);
    assert_eq!(telem["trainingStatus"]["active"], false);
    assert_eq!(telem["trainingStatus"]["clusterTrainingActive"], false);
    assert_eq!(telem["trainingStatus"]["state"], "idle");

    let cfg_resp: serde_json::Value = client
        .post(format!("{base}/oflo/cluster/config"))
        .json(&serde_json::json!({
            "trainingEnabled": false,
            "syncEverySteps": 4
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cfg_resp["ok"], true);
    assert_eq!(cfg_resp["trainingEnabled"], false);
    assert_eq!(cfg_resp["syncEverySteps"], 4);
    let reloaded = sup.config_store.load();
    assert!(!reloaded.cluster.training.enabled);
    assert_eq!(reloaded.cluster.training.sync_every_steps, 4);

    let _ = tx.send(());
    let _ = handle.await;
}

#[tokio::test]
async fn config_patch_retargets_and_lazy_spawns_worker_and_network_refresh_succeeds() {
    let tmp = TempDir::new().unwrap();
    let sup = make_test_supervisor(&tmp, None, false);
    {
        let mut cfg = sup.config_store.load();
        cfg.role = crate::models::OfloRole::Cluster;
        cfg.cluster.enabled = true;
        cfg.cluster.set_node_mode(ClusterMachineRole::Host);
        sup.config_store.save(cfg, false).unwrap();
    }
    let spawned_urls: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let spawned_urls_cb = Arc::clone(&spawned_urls);
    let state_dir_cb = tmp.path().to_path_buf();
    let wake_cb = Arc::clone(&sup.worker_wake_notify);
    sup.set_worker_spawn_factory(Arc::new(move |url, tok| {
        spawned_urls_cb.lock().unwrap().push(url.clone());
        let wcfg = crate::cluster::worker_agent::WorkerAgentConfig::default_for_node(
            url,
            tok,
            "w-lazy".into(),
            "HOST".into(),
            "host".into(),
            state_dir_cb.clone(),
            state_dir_cb.join("engine"),
        );
        let agent = Arc::new(crate::cluster::worker_agent::WorkerAgent::new_with_workspace(
            wcfg,
            state_dir_cb.join("ws"),
            200 * 1024 * 1024 * 1024,
            Arc::clone(&wake_cb),
        ));
        Some(agent.control_handle())
    }));

    let (addr, tx, handle) =
        start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();
    let base = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 1. Config patch with coordinatorIp + coordinatorIps lazily spawns WorkerAgent with multi-NIC pool!
    assert!(!sup.has_worker_control());
    let resp: serde_json::Value = client
        .post(format!("{base}/oflo/cluster/config"))
        .json(&serde_json::json!({
            "coordinatorIp": "192.168.1.50",
            "coordinatorIps": ["192.168.1.50", "192.168.137.1"]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp["ok"], true);
    assert!(sup.has_worker_control(), "config patch must lazy-spawn WorkerAgent");
    assert_eq!(spawned_urls.lock().unwrap().len(), 1);

    // 2. Network refresh endpoint responds with live endpoints & connectionHealth
    let net_resp: serde_json::Value = client
        .post(format!("{base}/oflo/cluster/network/refresh"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(net_resp["ok"], true);
    let eps = net_resp["connectionHealth"]["knownCoordinatorEndpoints"]
        .as_array()
        .expect("knownCoordinatorEndpoints present");
    assert_eq!(eps.len(), 2, "both primary and backup coordinator endpoints must be tracked: {eps:?}");

    let _ = tx.send(());
    let _ = handle.await;
}
