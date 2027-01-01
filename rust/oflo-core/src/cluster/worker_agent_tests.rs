use super::*;
use crate::cluster::models::{InferenceRole, LeaseState, StorageBusType, TrainingTier};
use tempfile::tempdir;

#[test]
fn portable_workspace_picks_fastest_drive_without_hardcodes() {
    let tmp = tempdir().unwrap();
    let drives = vec![
        StorageDriveProfile {
            drive_root: "C:\\".into(),
            bus_type: StorageBusType::SataSsd,
            seq_read_mbps: 500.0,
            free_bytes: 200 * 1024 * 1024 * 1024,
            ..StorageDriveProfile::default()
        },
        StorageDriveProfile {
            drive_root: "E:\\".into(),
            bus_type: StorageBusType::Nvme,
            seq_read_mbps: 6800.0,
            free_bytes: 400 * 1024 * 1024 * 1024,
            ..StorageDriveProfile::default()
        },
    ];
    let picked = select_worker_workspace_root(&drives, 25, tmp.path());
    assert_eq!(picked, PathBuf::from("E:\\").join("OffloadWorker"));

    // Falls back cleanly when no drive has enough space
    let fallback = select_worker_workspace_root(&drives, 10_000, tmp.path());
    assert_eq!(fallback, tmp.path().join("cluster-worker"));
}

#[tokio::test]
async fn worker_agent_transitions_cleanly_on_opt_out_and_standby() {
    let tmp = tempdir().unwrap();
    let cfg = WorkerAgentConfig::default_for_node(
        "http://127.0.0.1:11438".into(),
        "token-12345678901234567890123456".into(),
        "worker-test".into(),
        "TEST-HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    let agent = WorkerAgent::new(cfg, Arc::new(Notify::new()));
    let dir = HeartbeatDirective {
        ok: true,
        cluster_epoch: 1,
        lease_state: LeaseState::Active,
        lease_ttl_sec: 12,
        expires_utc: Utc::now() + chrono::Duration::seconds(12),
        next_heartbeat_sec: 3,
        assigned_training_tier: TrainingTier::EvalOffload,
        assigned_inference_role: InferenceRole::Offline,
        work_unit_id: None,
        work_unit: WorkUnitSpec::Standby,
        training_bundle_version: None,
        engine_bundle_version: None,
        desired_model_digest: None,
        desired_model_tag: None,
        coordinator_base_url: None,
        coordinator_endpoints: Vec::new(),
        observed_peer_ip: None,
        effective_link_class: None,
        preferred_delta_format: None,
        message: "ok".into(),
    };
    agent.apply_directive(&dir).await;
    assert_eq!(agent.snapshot().phase, WorkerPhase::Ready);

    agent.set_contribute_hardware(false);
    agent.apply_directive(&dir).await;
    assert_eq!(agent.snapshot().phase, WorkerPhase::Idle);
    assert_eq!(agent.snapshot().active_work_unit, WorkUnitSpec::Standby);
}

#[test]
fn find_primary_gguf_handles_headerless_blobs_and_sharded_gguf() {
    let tmp = tempdir().unwrap();

    // 1) Headerless Ollama GGUF blobs: picks largest valid b"GGUF", ignores non-GGUF & .part
    let dir_blobs = tmp.path().join("blobs");
    fs::create_dir_all(&dir_blobs).unwrap();
    let small_blob = dir_blobs.join("sha256-111111");
    let big_blob = dir_blobs.join("sha256-222222");
    let non_gguf = dir_blobs.join("sha256-333333");
    let partial_blob = dir_blobs.join("sha256-444444.part");
    fs::write(&small_blob, b"GGUF\x03\x00\x00\x00small").unwrap();
    fs::write(&big_blob, b"GGUF\x03\x00\x00\x00much-larger-model-payload").unwrap();
    fs::write(&non_gguf, vec![b'X'; 4096]).unwrap();
    fs::write(&partial_blob, {
        let mut v = b"GGUF".to_vec();
        v.extend(vec![0u8; 8192]);
        v
    })
    .unwrap();
    assert_eq!(find_primary_gguf_in_dir(&dir_blobs), Some(big_blob));

    // 2) Sharded .gguf files: prefers *-00001-of-*.gguf over larger second shard
    let dir_shards = tmp.path().join("shards");
    fs::create_dir_all(&dir_shards).unwrap();
    let shard1 = dir_shards.join("model-00001-of-00002.gguf");
    let shard2 = dir_shards.join("model-00002-of-00002.gguf");
    fs::write(&shard1, b"GGUFsmall1").unwrap();
    fs::write(&shard2, b"GGUFmuch-bigger-shard-2").unwrap();
    assert_eq!(find_primary_gguf_in_dir(&dir_shards), Some(shard1));

    // 3) Multiple regular .gguf files: picks largest
    let dir_multi = tmp.path().join("multi");
    fs::create_dir_all(&dir_multi).unwrap();
    let mmproj = dir_multi.join("mmproj.gguf");
    let main_gguf = dir_multi.join("qwen4-35b-iq4xs.gguf");
    fs::write(&mmproj, b"GGUFtiny").unwrap();
    fs::write(&main_gguf, b"GGUFmain-model-larger").unwrap();
    assert_eq!(find_primary_gguf_in_dir(&dir_multi), Some(main_gguf));
}

#[test]
fn is_same_warm_training_session_keeps_warm_across_rounds() {
    let r1 = WorkUnitSpec::TrainShard {
        session_id: "sess-abc".into(),
        round: 1,
        tier: TrainingTier::CpuOffload,
        base_model_tag: "qwen4-35b-a3b:iq4xs".into(),
        base_model_digest: "sha256:7ba9".into(),
        lora_r: 16,
        lora_alpha: 32,
        target_modules: vec!["q_proj".into(), "v_proj".into()],
        batch_size: 1,
        grad_accum_steps: 4,
        max_seq_len: 1024,
        offload_layers: 20,
        offload_embedding: true,
        sync_every_steps: 8,
        shard_url: "http://192.168.1.10:11438/shard/1".into(),
        recipe: None,
        base_checkpoint_round: None,
        base_checkpoint_sha256: None,
        assigned_steps: None,
        allow_disk_offload: false,
        gpu_device_index: None,
        max_seq_len_cap: None,
        weight_source: None,
        sync_coupling: crate::cluster::models::SyncCoupling::SynchronousWired,
        async_replica: false,
        max_staleness: None,
        preferred_delta_format: None,
        overlap_upload: false,
        coordinator_base_url: None,
    };
    let mut r2 = r1.clone();
    if let WorkUnitSpec::TrainShard { ref mut round, ref mut shard_url, .. } = r2 {
        *round = 2;
        *shard_url = "http://192.168.1.10:11438/shard/2".into();
    }
    assert!(is_same_warm_training_session(&r1, &r2));

    let mut diff_tier = r2.clone();
    if let WorkUnitSpec::TrainShard { ref mut tier, .. } = diff_tier {
        *tier = TrainingTier::FullGpu;
    }
    assert!(!is_same_warm_training_session(&r1, &diff_tier));

    let mut diff_session = r2.clone();
    if let WorkUnitSpec::TrainShard { ref mut session_id, .. } = diff_session {
        *session_id = "sess-xyz".into();
    }
    assert!(!is_same_warm_training_session(&r1, &diff_session));

    let mut diff_digest = r2.clone();
    if let WorkUnitSpec::TrainShard { ref mut base_model_digest, .. } = diff_digest {
        *base_model_digest = "sha256:deadbeef".into();
    }
    assert!(!is_same_warm_training_session(&r1, &diff_digest));

    let eval1 = WorkUnitSpec::TrainEvalOffload {
        session_id: "sess-eval".into(),
        round: 1,
        base_model_tag: "m".into(),
        base_model_digest: "sha256:1".into(),
        task_kinds: vec!["eval".into()],
        checkpoint_round: None,
        checkpoint_sha256: None,
        gpu_device_index: None,
        coordinator_base_url: None,
    };
    let eval2 = WorkUnitSpec::TrainEvalOffload {
        session_id: "sess-eval".into(),
        round: 2,
        base_model_tag: "m".into(),
        base_model_digest: "sha256:1".into(),
        task_kinds: vec!["eval".into()],
        checkpoint_round: None,
        checkpoint_sha256: None,
        gpu_device_index: None,
        coordinator_base_url: None,
    };
    assert!(is_same_warm_training_session(&eval1, &eval2));
    assert!(!is_same_warm_training_session(&r1, &eval1));
}

#[tokio::test]
async fn syncing_scripts_transitions_cleanly_to_ready_and_notifies_callback() {
    let tmp = tempdir().unwrap();
    let cfg = WorkerAgentConfig::default_for_node(
        "http://127.0.0.1:11438".into(),
        "token-12345678901234567890123456".into(),
        "worker-sync-test".into(),
        "SYNC-HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        tmp.path().join("workspace"),
        100 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    let observed: Arc<Mutex<Vec<WorkerPhase>>> = Arc::new(Mutex::new(Vec::new()));
    let obs_clone = Arc::clone(&observed);
    agent.set_snapshot_callback(Arc::new(move |snap| {
        obs_clone.lock().unwrap().push(snap.phase);
    }));

    // Simulate being stuck in SyncingScripts after bundle version is synced
    agent.set_phase(WorkerPhase::SyncingScripts, None);
    *agent.synced_bundle_version.lock().unwrap() = Some("sha256-bundle-v1".into());

    let standby_dir = HeartbeatDirective {
        ok: true,
        cluster_epoch: 1,
        lease_state: LeaseState::Active,
        lease_ttl_sec: 12,
        expires_utc: Utc::now() + chrono::Duration::seconds(12),
        next_heartbeat_sec: 3,
        assigned_training_tier: TrainingTier::CpuOffload,
        assigned_inference_role: InferenceRole::Offline,
        work_unit_id: None,
        work_unit: WorkUnitSpec::Standby,
        training_bundle_version: Some("sha256-bundle-v1".into()),
        engine_bundle_version: None,
        desired_model_digest: None,
        desired_model_tag: None,
        coordinator_base_url: None,
        coordinator_endpoints: Vec::new(),
        observed_peer_ip: None,
        effective_link_class: None,
        preferred_delta_format: None,
        message: "ok".into(),
    };
    agent.apply_directive(&standby_dir).await;
    assert_eq!(agent.snapshot().phase, WorkerPhase::Ready);
    let phases = observed.lock().unwrap().clone();
    assert!(phases.contains(&WorkerPhase::SyncingScripts));
    assert_eq!(phases.last().copied(), Some(WorkerPhase::Ready));
}

#[test]
fn build_capability_reports_cached_models_from_index_and_headerless_disk_cache() {
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("workspace");
    let cfg = WorkerAgentConfig::default_for_node(
        "http://127.0.0.1:11438".into(),
        "token-12345678901234567890123456".into(),
        "worker-cache-test".into(),
        "CACHE-HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        ws.clone(),
        500 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );

    // 1) Indexed digest via ModelCacheManager
    let digest1 = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
    agent
        .model_cache()
        .record_cached(digest1, "model-a", 1024, Utc::now())
        .unwrap();

    // 2) Unindexed directory on disk containing a headerless GGUF blob (like live DESKTOP-UG77E1I)
    let digest2_hex = "7ba9983ad09aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let digest2_dir = ws.join("model-cache").join(format!("sha256{digest2_hex}"));
    fs::create_dir_all(&digest2_dir).unwrap();
    fs::write(digest2_dir.join("sha256-6762535a"), b"GGUF\x03\x00\x00\x00headerless-blob").unwrap();

    let cap = agent.build_capability();
    assert!(cap.cached_model_digests.contains(&digest1.to_string()));
    assert!(cap.cached_model_digests.contains(&format!("sha256:{digest2_hex}")));
}

#[test]
fn build_python_worker_args_forwards_all_train_shard_hyperparameters() {
    let tmp = tempdir().unwrap();
    let cfg = WorkerAgentConfig::default_for_node(
        "http://192.168.1.10:11438".into(),
        "secret-tok".into(),
        "node-5080".into(),
        "DESKTOP-UG77E1I".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    let unit = WorkUnitSpec::TrainShard {
        session_id: "sess-99".into(),
        round: 3,
        tier: TrainingTier::CpuOffload,
        base_model_tag: "qwen4-35b-a3b:iq4xs".into(),
        base_model_digest: "sha256:7ba9".into(),
        lora_r: 16,
        lora_alpha: 32,
        target_modules: vec!["q_proj".into(), "k_proj".into(), "v_proj".into()],
        batch_size: 2,
        grad_accum_steps: 4,
        max_seq_len: 2048,
        offload_layers: 18,
        offload_embedding: true,
        sync_every_steps: 12,
        shard_url: "http://192.168.1.10:11438/shard".into(),
        recipe: None,
        base_checkpoint_round: None,
        base_checkpoint_sha256: None,
        assigned_steps: None,
        allow_disk_offload: false,
        gpu_device_index: None,
        max_seq_len_cap: None,
        weight_source: None,
        sync_coupling: crate::cluster::models::SyncCoupling::SynchronousWired,
        async_replica: false,
        max_staleness: None,
        preferred_delta_format: None,
        overlap_upload: false,
        coordinator_base_url: None,
    };
    let args = build_python_worker_args(&cfg, tmp.path(), &unit);
    let has_pair = |flag: &str, val: &str| {
        args.windows(2).any(|w| w[0] == flag && w[1] == val)
    };
    assert!(has_pair("--coordinator-url", "http://192.168.1.10:11438"));
    assert!(has_pair("--node-id", "node-5080"));
    assert!(has_pair("--session-id", "sess-99"));
    assert!(has_pair("--round", "3"));
    assert!(has_pair("--local-agent-url", "http://127.0.0.1:11438"));
    assert!(has_pair("--tier", "cpu_offload"));
    assert!(has_pair("--base-model-tag", "qwen4-35b-a3b:iq4xs"));
    assert!(has_pair("--base-model-digest", "sha256:7ba9"));
    assert!(has_pair("--lora-r", "16"));
    assert!(has_pair("--lora-alpha", "32"));
    assert!(has_pair("--target-modules", "q_proj,k_proj,v_proj"));
    assert!(has_pair("--batch-size", "2"));
    assert!(has_pair("--grad-accum", "4"));
    assert!(has_pair("--max-seq-len", "2048"));
    assert!(has_pair("--offload-layers", "18"));
    assert!(args.iter().any(|a| a == "--offload-embedding"));
    assert!(has_pair("--sync-every-steps", "12"));
    assert!(args.iter().any(|a| a == "--model-cache-dir"));
}

#[test]
fn resolve_rpc_server_exe_resolves_only_oflo_rpc_in_workspace_engine_and_sub_bin() {
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("workspace");
    let cfg_engine = tmp.path().join("cfg-engine");
    let ws_engine = ws.join("engine");
    let ws_engine_bin = ws_engine.join("bin");
    fs::create_dir_all(&ws_engine_bin).unwrap();
    fs::create_dir_all(&cfg_engine).unwrap();

    let legacy_rpc = if cfg!(windows) { "rpc-server.exe" } else { "rpc-server" };
    let legacy_ggml = if cfg!(windows) {
        "ggml-rpc-server.exe"
    } else {
        "ggml-rpc-server"
    };
    let oflo_rpc_name = if cfg!(windows) { "oflo-rpc.exe" } else { "oflo-rpc" };
    let oflo_eng_name = if cfg!(windows) {
        "oflo-engine.exe"
    } else {
        "oflo-engine"
    };

    // Legacy ggml RPC binaries must NEVER be selected
    fs::write(ws_engine.join(legacy_rpc), b"MZ-legacy").unwrap();
    fs::write(cfg_engine.join(legacy_ggml), b"MZ-ggml").unwrap();
    if let Some(found) = resolve_rpc_server_exe(&ws, &cfg_engine) {
        assert_eq!(
            found.file_name().and_then(|s| s.to_str()),
            Some(oflo_rpc_name),
            "must never resolve legacy rpc-server.exe or ggml-rpc-server.exe"
        );
    }

    // 1) Finds oflo-rpc.exe inside <workspace>/engine/ and prioritizes it over <cfg.engine_dir>
    let ws_rpc = ws_engine.join(oflo_rpc_name);
    let cfg_rpc = cfg_engine.join(oflo_rpc_name);
    fs::write(&ws_rpc, b"MZ-oflo-rpc").unwrap();
    fs::write(&cfg_rpc, b"MZ-cfg-oflo-rpc").unwrap();
    assert_eq!(resolve_rpc_server_exe(&ws, &cfg_engine), Some(ws_rpc.clone()));

    // 2) Finds oflo-rpc.exe inside <workspace>/engine/bin/ before falling back to <cfg.engine_dir>
    fs::remove_file(&ws_rpc).unwrap();
    let ws_bin_rpc = ws_engine_bin.join(oflo_rpc_name);
    fs::write(&ws_bin_rpc, b"MZ-bin-oflo-rpc").unwrap();
    assert_eq!(
        resolve_rpc_server_exe(&ws, &cfg_engine),
        Some(ws_bin_rpc.clone())
    );

    // 3) Falls back to <cfg.engine_dir> when <workspace>/engine is empty
    fs::remove_file(&ws_bin_rpc).unwrap();
    assert_eq!(resolve_rpc_server_exe(&ws, &cfg_engine), Some(cfg_rpc));

    // 4) resolve_llama_server_exe resolves native oflo-engine.exe inside <workspace>/engine/ and bin/
    let ws_eng = ws_engine.join(oflo_eng_name);
    fs::write(&ws_eng, b"MZ-oflo-eng").unwrap();
    assert_eq!(resolve_llama_server_exe(&ws, &cfg_engine), Some(ws_eng.clone()));
    fs::remove_file(&ws_eng).unwrap();
    let ws_bin_eng = ws_engine_bin.join(oflo_eng_name);
    fs::write(&ws_bin_eng, b"MZ-bin-oflo-eng").unwrap();
    assert_eq!(resolve_llama_server_exe(&ws, &cfg_engine), Some(ws_bin_eng));
}

#[test]
fn build_capability_toggles_rpc_server_ready_and_llama_cpp_ready_accurately() {
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("workspace");
    let cfg_engine = tmp.path().join("empty-engine");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&cfg_engine).unwrap();

    let cfg = WorkerAgentConfig::default_for_node(
        "http://127.0.0.1:11438".into(),
        "token-12345678901234567890123456".into(),
        "worker-cap-toggle".into(),
        "CAP-HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        cfg_engine.clone(),
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        ws.clone(),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );

    let rpc_name = if cfg!(windows) { "rpc-server.exe" } else { "rpc-server" };
    let ggml_rpc_name = if cfg!(windows) {
        "ggml-rpc-server.exe"
    } else {
        "ggml-rpc-server"
    };
    let llama_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    let global_rpc = resolve_rpc_server_exe(&ws, &cfg_engine).is_some();
    let global_llama = resolve_llama_server_exe(&ws, &cfg_engine).is_some();

    let cap_initial = agent.build_capability();
    assert_eq!(cap_initial.rpc_server_ready, global_rpc);
    assert_eq!(cap_initial.llama_cpp_ready, global_llama);

    // Place only rpc-server.exe in <workspace>/engine -> rpc_server_ready flips true independently
    let ws_engine = ws.join("engine");
    fs::create_dir_all(&ws_engine).unwrap();
    let ws_rpc = ws_engine.join(rpc_name);
    fs::write(&ws_rpc, b"MZ-rpc").unwrap();
    let cap_rpc_only = agent.build_capability();
    assert!(cap_rpc_only.rpc_server_ready);
    assert_eq!(cap_rpc_only.llama_cpp_ready, global_llama);

    // Swap rpc-server.exe -> ggml-rpc-server.exe + add llama-server.exe -> both true
    fs::remove_file(&ws_rpc).unwrap();
    let ws_ggml = ws_engine.join(ggml_rpc_name);
    let ws_llama = ws_engine.join(llama_name);
    fs::write(&ws_ggml, b"MZ-ggml").unwrap();
    fs::write(&ws_llama, b"MZ-llama").unwrap();
    let cap_both = agent.build_capability();
    assert!(cap_both.rpc_server_ready);
    assert!(cap_both.llama_cpp_ready);

    // Remove ggml-rpc-server.exe -> rpc_server_ready drops back cleanly while llama_cpp_ready stays true
    fs::remove_file(&ws_ggml).unwrap();
    let cap_llama_only = agent.build_capability();
    assert_eq!(cap_llama_only.rpc_server_ready, global_rpc);
    assert!(cap_llama_only.llama_cpp_ready);
}

#[tokio::test]
async fn sync_engine_bundle_downloads_extracts_and_handles_404_calmly() {
    use crate::cluster::model_relay::{
        stream_file_response, streaming_file_sha256, write_ustar_archive,
    };
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::IntoResponse;
    use axum::routing::get;
    use axum::{Json, Router};

    let tmp = tempdir().unwrap();
    let src_dir = tmp.path().join("src-engine");
    fs::create_dir_all(&src_dir).unwrap();
    let rpc_name = if cfg!(windows) { "rpc-server.exe" } else { "rpc-server" };
    let llama_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let src_rpc = src_dir.join(rpc_name);
    let src_llama = src_dir.join(llama_name);
    let src_dll = src_dir.join("ggml-rpc.dll");
    fs::write(&src_rpc, b"MZ-rpc-binary-payload").unwrap();
    fs::write(&src_llama, b"MZ-llama-binary-payload").unwrap();
    fs::write(&src_dll, b"MZ-dll-payload").unwrap();

    let archive_path = tmp.path().join("coordinator-engine-bundle.tar");
    write_ustar_archive(
        &archive_path,
        &[
            (rpc_name.to_string(), src_rpc),
            (llama_name.to_string(), src_llama),
            ("ggml-rpc.dll".to_string(), src_dll),
        ],
    )
    .unwrap();
    let (sha256, byte_length) = streaming_file_sha256(&archive_path).unwrap();
    let manifest = EngineBundleManifest {
        version_sha256: sha256.clone(),
        byte_length,
        files: vec![
            rpc_name.to_string(),
            llama_name.to_string(),
            "ggml-rpc.dll".to_string(),
        ],
        has_rpc_server: true,
        has_llama_server: true,
        built_utc: Utc::now().to_rfc3339(),
    };

    let manifest_for_route = manifest.clone();
    let archive_for_route = archive_path.clone();
    let sha_for_route = sha256.clone();
    let app = Router::new()
        .route(
            "/oflo/cluster/engine-bundle/manifest",
            get(move || {
                let m = manifest_for_route.clone();
                async move { Json(m) }
            }),
        )
        .route(
            "/oflo/cluster/engine-bundle/archive",
            get(move |headers: HeaderMap| {
                let p = archive_for_route.clone();
                let s = sha_for_route.clone();
                async move {
                    let range = headers
                        .get(axum::http::header::RANGE)
                        .and_then(|v| v.to_str().ok());
                    stream_file_response(p, Some(s), range, "application/x-tar").await
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let ws = tmp.path().join("worker-ws");
    let cfg = WorkerAgentConfig::default_for_node(
        format!("http://{addr}"),
        "token-sync-engine".into(),
        "worker-engine-sync".into(),
        "SYNC-ENGINE-HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("empty-engine"),
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        ws.clone(),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    agent.set_phase(WorkerPhase::Ready, None);

    agent.sync_engine_bundle_if_needed(Some(&sha256)).await;

    assert!(ws.join("engine").join(rpc_name).is_file());
    assert!(ws.join("engine").join(llama_name).is_file());
    assert!(ws.join("engine").join("ggml-rpc.dll").is_file());
    let snap = agent.snapshot();
    assert_eq!(snap.phase, WorkerPhase::Ready);
    assert_eq!(snap.worker_error, None);
    assert_eq!(snap.synced_engine_bundle_version.as_deref(), Some(sha256.as_str()));
    let cap = agent.build_capability();
    assert!(cap.rpc_server_ready);
    assert!(cap.llama_cpp_ready);
    server_task.abort();

    // 404 on manifest AND 404 on archive must skip calmly without entering Error or sticking in SyncingScripts
    let manifest_404_arc = manifest.clone();
    let app_404 = Router::new()
        .route(
            "/oflo/cluster/engine-bundle/manifest",
            get(|| async { StatusCode::NOT_FOUND.into_response() }),
        )
        .route(
            "/oflo/cluster/engine-bundle/archive",
            get(|| async { StatusCode::NOT_FOUND.into_response() }),
        );
    let listener_404 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_404 = listener_404.local_addr().unwrap();
    let server_404 = tokio::spawn(async move {
        let _ = axum::serve(listener_404, app_404).await;
    });

    let cfg_404 = WorkerAgentConfig::default_for_node(
        format!("http://{addr_404}"),
        "token-404".into(),
        "worker-404".into(),
        "HOST-404".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("empty-engine-404"),
    );
    let agent_404 = WorkerAgent::new_with_workspace(
        cfg_404,
        tmp.path().join("ws-404"),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    agent_404.set_phase(WorkerPhase::Ready, None);
    agent_404.sync_engine_bundle_if_needed(Some("missing-v2")).await;
    assert_eq!(agent_404.snapshot().phase, WorkerPhase::Ready);
    assert_eq!(agent_404.snapshot().worker_error, None);
    server_404.abort();

    // Manifest 200 OK + archive 404 must transition SyncingScripts -> Ready cleanly (never stuck, never Error)
    let app_arc_404 = Router::new()
        .route(
            "/oflo/cluster/engine-bundle/manifest",
            get(move || {
                let m = manifest_404_arc.clone();
                async move { Json(m) }
            }),
        )
        .route(
            "/oflo/cluster/engine-bundle/archive",
            get(|| async { StatusCode::NOT_FOUND.into_response() }),
        );
    let listener_arc_404 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr_arc_404 = listener_arc_404.local_addr().unwrap();
    let server_arc_404 = tokio::spawn(async move {
        let _ = axum::serve(listener_arc_404, app_arc_404).await;
    });
    let cfg_arc_404 = WorkerAgentConfig::default_for_node(
        format!("http://{addr_arc_404}"),
        "token-arc-404".into(),
        "worker-arc-404".into(),
        "HOST-ARC-404".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("empty-engine-arc-404"),
    );
    let agent_arc_404 = WorkerAgent::new_with_workspace(
        cfg_arc_404,
        tmp.path().join("ws-arc-404"),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    agent_arc_404.set_phase(WorkerPhase::Ready, None);
    agent_arc_404
        .sync_engine_bundle_if_needed(Some(&sha256))
        .await;
    assert_eq!(agent_arc_404.snapshot().phase, WorkerPhase::Ready);
    assert_eq!(agent_arc_404.snapshot().worker_error, None);
    assert_eq!(agent_arc_404.snapshot().sync_progress_pct, None);
    server_arc_404.abort();
}

#[tokio::test]
async fn missing_rpc_server_uses_calm_backoff_instead_of_error_loop() {
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("workspace-missing-rpc");
    let empty_engine = tmp.path().join("empty-engine");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&empty_engine).unwrap();
    if resolve_rpc_server_exe(&ws, &empty_engine).is_some() {
        // Host already has a global rpc-server installed; skip missing-binary assertion.
        return;
    }
    let cfg = WorkerAgentConfig::default_for_node(
        "http://127.0.0.1:11438".into(),
        "token-12345678901234567890123456".into(),
        "worker-missing-rpc".into(),
        "MISSING-RPC-HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        empty_engine,
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        ws,
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    let emissions = Arc::new(Mutex::new(0usize));
    let em_clone = Arc::clone(&emissions);
    agent.set_snapshot_callback(Arc::new(move |_| {
        *em_clone.lock().unwrap() += 1;
    }));
    let rpc_dir = HeartbeatDirective {
        ok: true,
        cluster_epoch: 1,
        lease_state: LeaseState::Active,
        lease_ttl_sec: 12,
        expires_utc: Utc::now() + chrono::Duration::seconds(12),
        next_heartbeat_sec: 3,
        assigned_training_tier: TrainingTier::CpuOffload,
        assigned_inference_role: InferenceRole::RpcBackend,
        work_unit_id: Some("rpc-1".into()),
        work_unit: WorkUnitSpec::RpcBackbone {
            model_digest: "sha256:test".into(),
            rpc_guard_port: 50052,
            rpc_backend_port: 50053,
            coordinator_ip: "127.0.0.1".into(),
        },
        training_bundle_version: None,
        engine_bundle_version: None,
        desired_model_digest: None,
        desired_model_tag: None,
        coordinator_base_url: None,
        coordinator_endpoints: Vec::new(),
        observed_peer_ip: None,
        effective_link_class: None,
        preferred_delta_format: None,
        message: "ok".into(),
    };

    agent.apply_directive(&rpc_dir).await;
    let snap1 = agent.snapshot();
    assert_eq!(snap1.phase, WorkerPhase::Ready);
    assert_eq!(snap1.worker_error.as_deref(), Some(RPC_MISSING_WAIT_MSG));
    let count_after_first = *emissions.lock().unwrap();

    // Repeated heartbeats during backoff must not spam snapshots or enter Error
    agent.apply_directive(&rpc_dir).await;
    assert_eq!(agent.snapshot().phase, WorkerPhase::Ready);
    assert_eq!(*emissions.lock().unwrap(), count_after_first);
}

#[tokio::test]
async fn sync_training_bundle_overwrites_old_scripts_with_versioned_archive_and_cleans_stale_tars() {
    use crate::cluster::model_relay::{stream_file_response, ModelRelayStore};
    use axum::http::HeaderMap;
    use axum::routing::get;
    use axum::{Json, Router};

    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("workspace-bundle-upgrade");
    let training_dir = ws.join("training");
    fs::create_dir_all(&training_dir).unwrap();

    // Seed old v2.5.1 script + old unversioned and old versioned tar + stale .part
    fs::write(training_dir.join("cluster_worker_runner.py"), b"# old v2.5.1 script\n").unwrap();
    let stale_unversioned = ws.join("training-bundle.tar");
    let stale_versioned = ws.join("training-bundle-deadbeef.tar");
    let stale_part = ws.join("training-bundle.tar.part");
    fs::write(&stale_unversioned, b"stale-v251-tar-bytes").unwrap();
    fs::write(&stale_versioned, b"stale-old-version-tar").unwrap();
    fs::write(&stale_part, b"stale-partial").unwrap();

    // Build new v2.6.0 training bundle in relay store
    let staging = tmp.path().join("staging-v260");
    fs::create_dir_all(&staging).unwrap();
    let new_runner_src = "# new v2.6.0 script supporting --model-cache-dir --base-model-tag\nprint('v2.6.0')\n";
    fs::write(staging.join("cluster_worker_runner.py"), new_runner_src).unwrap();
    let relay = Arc::new(ModelRelayStore::new(tmp.path().join("relay")));
    let manifest = relay.build_training_bundle(&staging).unwrap();

    let r_manifest = Arc::clone(&relay);
    let r_archive = Arc::clone(&relay);
    let app = Router::new()
        .route(
            "/oflo/cluster/training-bundle/manifest",
            get(move || {
                let r = Arc::clone(&r_manifest);
                async move { Json(r.get_training_bundle_manifest().unwrap()) }
            }),
        )
        .route(
            "/oflo/cluster/training-bundle/archive",
            get(move |headers: HeaderMap| {
                let r = Arc::clone(&r_archive);
                async move {
                    let (sha, path) = r.get_training_bundle_archive().unwrap();
                    let range_hdr = headers.get(axum::http::header::RANGE).and_then(|v| v.to_str().ok());
                    stream_file_response(path, Some(sha), range_hdr, "application/x-tar").await
                }
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { let _ = axum::serve(listener, app).await; });

    let cfg = WorkerAgentConfig::default_for_node(
        format!("http://{addr}"),
        String::new(),
        "worker-upgrade".into(),
        "DESKTOP-UG77E1I".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        ws.clone(),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    agent.sync_training_bundle_if_needed(Some(&manifest.version_sha256)).await;

    assert_eq!(
        fs::read_to_string(training_dir.join("cluster_worker_runner.py")).unwrap(),
        new_runner_src,
        "new v2.6.0 script must overwrite old v2.5.1 script on disk"
    );
    let expected_tar = ws.join(format!(
        "training-bundle-{}.tar",
        bundle_sha_short(&manifest.version_sha256)
    ));
    assert!(expected_tar.is_file(), "versioned tar must be present");
    assert!(!stale_unversioned.exists(), "stale unversioned tar must be deleted");
    assert!(!stale_versioned.exists(), "stale old versioned tar must be deleted");
    assert!(!stale_part.exists(), "stale .part must be deleted");
    assert_eq!(
        agent.snapshot().synced_bundle_version.as_deref(),
        Some(manifest.version_sha256.as_str())
    );

    server.abort();
}

#[test]
fn is_same_warm_training_session_preserves_prewarm_round_zero_into_round_four() {
    let prewarm_r0 = WorkUnitSpec::TrainShard {
        session_id: "sess-prewarm-live".into(),
        round: 0,
        tier: TrainingTier::CpuOffload,
        base_model_tag: "qwen4-35b-a3b:iq4xs".into(),
        base_model_digest: "sha256:abc123".into(),
        lora_r: 32,
        lora_alpha: 64,
        target_modules: vec!["q_proj".into(), "v_proj".into()],
        batch_size: 1,
        grad_accum_steps: 8,
        max_seq_len: 2048,
        offload_layers: 22,
        offload_embedding: true,
        sync_every_steps: 20,
        shard_url: "http://192.168.1.10:11438/oflo/cluster/train/rounds/0/shard/node-host".into(),
        recipe: None,
        base_checkpoint_round: None,
        base_checkpoint_sha256: None,
        assigned_steps: None,
        allow_disk_offload: false,
        gpu_device_index: None,
        max_seq_len_cap: None,
        weight_source: None,
        sync_coupling: crate::cluster::models::SyncCoupling::SynchronousWired,
        async_replica: false,
        max_staleness: None,
        preferred_delta_format: None,
        overlap_upload: false,
        coordinator_base_url: None,
    };
    let mut real_r4 = prewarm_r0.clone();
    if let WorkUnitSpec::TrainShard { ref mut round, ref mut shard_url, .. } = real_r4 {
        *round = 4;
        *shard_url = "http://192.168.1.10:11438/oflo/cluster/train/rounds/4/shard/node-host".into();
    }
    assert!(
        is_same_warm_training_session(&prewarm_r0, &real_r4),
        "prewarm round 0 -> round 4 with identical session/tier/digest MUST keep warm worker alive"
    );
}

#[tokio::test]
async fn start_python_worker_unit_always_creates_and_flushes_worker_train_log() {
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("workspace-train-log");
    let training_dir = ws.join("training");
    fs::create_dir_all(&training_dir).unwrap();
    fs::write(
        training_dir.join("cluster_worker_runner.py"),
        b"import sys\nprint('worker-train-log-probe-ok')\nsys.exit(0)\n",
    )
    .unwrap();

    let cfg = WorkerAgentConfig::default_for_node(
        "http://127.0.0.1:11438".into(),
        String::new(),
        "worker-log-test".into(),
        "DESKTOP-UG77E1I".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg.clone(),
        ws.clone(),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    let unit = WorkUnitSpec::TrainEvalOffload {
        session_id: "sess-log".into(),
        round: 0,
        base_model_tag: "qwen4-35b-a3b:iq4xs".into(),
        base_model_digest: "sha256:logtest".into(),
        task_kinds: vec!["grpo_rollout".into()],
        checkpoint_round: None,
        checkpoint_sha256: None,
        gpu_device_index: None,
        coordinator_base_url: None,
    };

    let _ = agent.start_python_worker_unit(&cfg, &unit).await;
    let log_path = ws.join("logs").join(WORKER_TRAIN_LOG_FILE);
    assert!(log_path.is_file(), "logs/worker-train.log MUST always be created before spawning Python");
    let content = fs::read_to_string(&log_path).unwrap();
    assert!(
        content.contains("Launching ") && content.contains("cluster_worker_runner.py"),
        "worker-train.log must contain flushed launch command, got: {content}"
    );
    agent.stop_active_workload().await;
}

#[test]
fn endpoint_pool_failover_temp_sweep_and_pipeline_args() {
    let pool = CoordinatorEndpointPool::new(
        "http://192.168.137.1:11438/".into(),
        vec!["http://192.168.1.29:11438".into()],
    );
    assert_eq!(pool.current(), "http://192.168.137.1:11438");
    assert_eq!(pool.rotate_next(), "http://192.168.1.29:11438");
    // On backup link (idx=1), upgrade candidates surface the faster Direct Ethernet link (idx=0)
    let upgrades = pool.take_faster_upgrade_candidates();
    assert_eq!(upgrades, vec![(0, "http://192.168.137.1:11438".to_string())]);
    assert_eq!(pool.promote_to(0), "http://192.168.137.1:11438");
    assert_eq!(pool.rotate_next(), "http://192.168.1.29:11438");
    assert_eq!(pool.rotate_next(), "http://192.168.137.1:11438");
    // Even if Wi-Fi is passed as primary and Direct Ethernet as backup, pool ranks Ethernet FIRST!
    let wifi_first = CoordinatorEndpointPool::new(
        "http://192.168.1.29:11438".into(),
        vec!["http://192.168.137.1:11438".into()],
    );
    assert_eq!(wifi_first.current(), "http://192.168.137.1:11438");
    pool.retarget("http://192.168.1.50:11438".into(), vec![]);
    assert_eq!(pool.current(), "http://192.168.1.50:11438");

    // Orphan temp dir sweep (> 1h old)
    let tmp = tempdir().unwrap();
    let fresh = tmp.path().join("oflo_worker_fresh");
    fs::create_dir_all(&fresh).unwrap();
    let unrelated = tmp.path().join("other_dir");
    fs::create_dir_all(&unrelated).unwrap();
    assert_eq!(sweep_orphaned_worker_temp_dirs_in(tmp.path(), Duration::from_secs(3600)), 0);
    assert!(fresh.is_dir() && unrelated.is_dir());

    // Pipeline args include stage/layer/master flags
    let cfg = WorkerAgentConfig::default_for_node(
        "http://192.168.137.1:11438".into(),
        String::new(),
        "node-b".into(),
        "HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    let pp = WorkUnitSpec::TrainPipelineStage {
        session_id: "s1".into(),
        round: 2,
        base_model_tag: "qwen4-35b-a3b:iq4xs".into(),
        base_model_digest: "d1".into(),
        lora_r: 16,
        lora_alpha: 32,
        target_modules: vec!["q_proj".into()],
        batch_size: 1,
        grad_accum_steps: 8,
        max_seq_len: 1536,
        stage_plan: crate::cluster::models::PipelineStagePlan {
            node_id: "node-b".into(),
            stage_index: 1,
            total_stages: 2,
            layer_start: 22,
            layer_end: 40,
            master_addr: "192.168.137.1".into(),
            master_port: 29500,
            peer_rank: 1,
            world_size: 2,
            schedule: "1f1b".into(),
            transport: "tcp_1f1b".into(),
            gpu_device_index: Some(1),
            has_embed: false,
            has_lm_head: true,
            vram_budget_mb: 14000,
            replica_group: 0,
        },
        recipe: None,
        base_checkpoint_round: None,
        base_checkpoint_sha256: None,
        shard_url: None,
        coordinator_base_url: None,
    };
    let args = build_python_worker_args(&cfg, tmp.path(), &pp);
    let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
    assert!(has_pair("--local-agent-url", "http://127.0.0.1:11438"));
    assert!(has_pair("--stage-index", "1"));
    assert!(has_pair("--layer-start", "22"));
    assert!(has_pair("--layer-end", "40"));
    assert!(has_pair("--master-addr", "192.168.137.1"));
    assert!(has_pair("--gpu-device-index", "1"));

    // Warm pipeline session survives prewarm (round 0, empty digest) -> round 1 -> round 2
    let mut pp_prewarm = pp.clone();
    if let WorkUnitSpec::TrainPipelineStage {
        round,
        base_model_digest,
        ..
    } = &mut pp_prewarm
    {
        *round = 0;
        base_model_digest.clear();
    }
    assert!(is_same_warm_training_session(&pp_prewarm, &pp));
}

#[tokio::test]
async fn apply_directive_clears_sticky_offline_solo_on_active_rpc_and_reports_rtt() {
    use axum::routing::post;
    use axum::{Json, Router};

    let captured_rtts = Arc::new(Mutex::new(Vec::<Option<f64>>::new()));
    let rtts_srv = Arc::clone(&captured_rtts);
    let app = Router::new().route(
        "/oflo/cluster/heartbeat",
        post(move |Json(body): Json<serde_json::Value>| {
            let rtts_srv = Arc::clone(&rtts_srv);
            async move {
                rtts_srv
                    .lock()
                    .unwrap()
                    .push(body.get("lastRttMs").and_then(|v| v.as_f64()));
                Json(HeartbeatDirective {
                    ok: true,
                    cluster_epoch: 1,
                    lease_state: crate::cluster::models::LeaseState::Active,
                    lease_ttl_sec: 12,
                    expires_utc: Utc::now() + chrono::Duration::seconds(12),
                    next_heartbeat_sec: 3,
                    assigned_training_tier: TrainingTier::SoloExcluded,
                    assigned_inference_role: crate::cluster::models::InferenceRole::RpcBackend,
                    work_unit_id: Some("inf-ep1".into()),
                    work_unit: WorkUnitSpec::RpcBackbone {
                        model_digest: "d1".into(),
                        rpc_guard_port: 50052,
                        rpc_backend_port: 50053,
                        coordinator_ip: "192.168.137.1".into(),
                    },
                    training_bundle_version: None,
                    engine_bundle_version: None,
                    desired_model_digest: None,
                    desired_model_tag: None,
                    coordinator_base_url: None,
                    coordinator_endpoints: Vec::new(),
                    observed_peer_ip: None,
                    effective_link_class: None,
                    preferred_delta_format: None,
                    message: "ok".into(),
                })
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp = tempdir().unwrap();
    let cfg = WorkerAgentConfig::default_for_node(
        format!("http://{addr}"),
        String::new(),
        "node-rtt".into(),
        "HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        tmp.path().join("ws"),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    // Simulate active RpcBackbone stuck in OfflineSolo after coordinator restart
    *agent.active_work_unit.lock().unwrap() = WorkUnitSpec::RpcBackbone {
        model_digest: "d1".into(),
        rpc_guard_port: 50052,
        rpc_backend_port: 50053,
        coordinator_ip: "192.168.137.1".into(),
    };
    agent.set_phase(
        WorkerPhase::OfflineSolo,
        Some("Heartbeat unreachable: error sending request for url (http://192.168.137.1:11438/oflo/cluster/heartbeat)".into()),
    );

    let _ = agent.send_heartbeat_once().await.unwrap();
    assert_eq!(*agent.phase.lock().unwrap(), WorkerPhase::RpcServing);
    assert!(agent.worker_error.lock().unwrap().is_none());

    // Second heartbeat sends measured lastRttMs > 0
    let _ = agent.send_heartbeat_once().await.unwrap();
    let rtts = captured_rtts.lock().unwrap().clone();
    assert!(rtts.len() >= 2);
    assert!(rtts[1].is_some_and(|ms| ms >= 0.0));
    srv.abort();
}

#[test]
fn route_aware_nic_detection_wifi_backoff_and_v28_python_cli_args() {
    let ifaces = vec![
        lan_policy::ClusterLanInterface {
            iface: lan_policy::LocalLanInterface {
                address: std::net::Ipv4Addr::new(192, 168, 137, 2),
                broadcast: std::net::Ipv4Addr::new(192, 168, 137, 255),
                link_class: crate::cluster::models::LinkClass::WiredEthernet,
                link_speed_mbps: 2500,
            },
            adapter_name: "Ethernet".into(),
            description: "2.5GbE".into(),
            is_link_local: false,
        },
        lan_policy::ClusterLanInterface {
            iface: lan_policy::LocalLanInterface {
                address: std::net::Ipv4Addr::new(192, 168, 1, 40),
                broadcast: std::net::Ipv4Addr::new(192, 168, 1, 255),
                link_class: crate::cluster::models::LinkClass::Wifi,
                link_speed_mbps: 1200,
            },
            adapter_name: "Wi-Fi".into(),
            description: "Wi-Fi 6E".into(),
            is_link_local: false,
        },
    ];

    // Even though wired NIC is first in the list, talking to Wi-Fi coordinator selects Wi-Fi NIC!
    let (wlc_wifi, ip_wifi, _) = resolve_capability_nic_for_endpoint(
        &ifaces,
        "http://192.168.1.10:11438",
        ClusterTransportMode::Auto,
    )
    .expect("wifi NIC match");
    assert_eq!(wlc_wifi, WireLinkClass::LanWifi);
    assert_eq!(ip_wifi, "192.168.1.40");

    // Talking to wired coordinator selects wired Direct Ethernet NIC!
    let (wlc_eth, ip_eth, _) = resolve_capability_nic_for_endpoint(
        &ifaces,
        "http://192.168.137.1:11438",
        ClusterTransportMode::Auto,
    )
    .expect("wired NIC match");
    assert_eq!(wlc_eth, WireLinkClass::EthernetDirect);
    assert_eq!(ip_eth, "192.168.137.2");

    // Wi-Fi heartbeat retry backoff obeys ±15% jittered 250 / 750 / 1500ms schedule
    let tmp = tempdir().unwrap();
    let cfg = WorkerAgentConfig::default_for_node(
        "http://192.168.137.1:11438".into(),
        "tok-v28".into(),
        "wifi-node".into(),
        "WIFI-BOX".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    assert_eq!(cfg.wifi_heartbeat_retry_delays_ms, vec![250, 750, 1500]);
    let b0 = compute_wifi_heartbeat_backoff_ms(cfg.wifi_heartbeat_retry_delays_ms[0], 0.5);
    let b1 = compute_wifi_heartbeat_backoff_ms(cfg.wifi_heartbeat_retry_delays_ms[1], 0.0);
    let b2 = compute_wifi_heartbeat_backoff_ms(cfg.wifi_heartbeat_retry_delays_ms[2], 1.0);
    assert_eq!(b0, 250);
    assert!((637..=863).contains(&b1), "b1={b1}");
    assert!((1275..=1725).contains(&b2), "b2={b2}");

    // build_python_worker_args forwards --sync-mode, --delta-format, --wire-dtype, --overlap-upload, and resolved --coordinator-url
    let wu = WorkUnitSpec::TrainShard {
        session_id: "sess-v28".into(),
        round: 3,
        tier: TrainingTier::FullGpu,
        base_model_tag: "qwen:q4".into(),
        base_model_digest: "d1".into(),
        lora_r: 16,
        lora_alpha: 32,
        target_modules: vec!["q_proj".into()],
        batch_size: 2,
        grad_accum_steps: 4,
        max_seq_len: 2048,
        offload_layers: 0,
        offload_embedding: false,
        sync_every_steps: 20,
        shard_url: "http://192.168.1.10:11438/oflo/cluster/train/rounds/3/shard/wifi-node".into(),
        recipe: None,
        base_checkpoint_round: Some(2),
        base_checkpoint_sha256: Some("abc".into()),
        assigned_steps: Some(12),
        allow_disk_offload: false,
        gpu_device_index: None,
        max_seq_len_cap: None,
        weight_source: Some("ema".into()),
        sync_coupling: crate::cluster::models::SyncCoupling::BoundedAsyncWifi,
        async_replica: true,
        max_staleness: Some(2),
        preferred_delta_format: Some("safetensors+zstd".into()),
        overlap_upload: true,
        coordinator_base_url: Some("http://192.168.1.10:11438".into()),
    };
    let args = build_python_worker_args(&cfg, &tmp.path().join("ws"), &wu);
    let has_pair = |k: &str, v: &str| args.windows(2).any(|w| w[0] == k && w[1] == v);
    assert!(has_pair("--coordinator-url", "http://192.168.1.10:11438"));
    assert!(has_pair("--sync-mode", "async_bounded"));
    assert!(has_pair("--delta-format", "safetensors+zstd"));
    assert!(has_pair("--wire-dtype", "bf16"));
    assert!(args.iter().any(|a| a == "--overlap-upload"));
}

#[tokio::test]
async fn sync_model_stages_local_ollama_blob_via_hardlink_without_http_download() {
    use axum::routing::get;
    use axum::{Json, Router};
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = tempdir().unwrap();
    let blobs_dir = tmp.path().join("ollama_blobs");
    fs::create_dir_all(&blobs_dir).unwrap();

    // Create a valid GGUF-magic local Ollama blob (`sha256-<hex>`)
    let mut gguf_bytes = b"GGUF".to_vec();
    gguf_bytes.extend_from_slice(&[0u8; 4096]);
    let blob_sha = hex::encode(Sha256::digest(&gguf_bytes));
    let blob_path = blobs_dir.join(format!("sha256-{blob_sha}"));
    fs::write(&blob_path, &gguf_bytes).unwrap();

    let http_file_hits = Arc::new(AtomicUsize::new(0));
    let hits_srv = Arc::clone(&http_file_hits);
    let manifest_sha = blob_sha.clone();
    let manifest_path = blob_path.clone();
    let manifest_len = gguf_bytes.len() as u64;
    let app = Router::new()
        .route(
            "/oflo/cluster/models/{digest}/manifest",
            get(move || {
                let sha = manifest_sha.clone();
                let lpath = manifest_path.clone();
                async move {
                    Json(ModelManifest {
                        model_tag: "qwen:test".into(),
                        digest: "sha256-local-test".into(),
                        format: "gguf".into(),
                        total_bytes: manifest_len,
                        files: vec![crate::cluster::model_relay::ModelFileEntry {
                            index: 0,
                            relative_path: "model.gguf".into(),
                            byte_length: manifest_len,
                            sha256: sha,
                            local_path: lpath,
                        }],
                        registered_utc: Utc::now(),
                    })
                }
            }),
        )
        .route(
            "/oflo/cluster/models/{digest}/files/{index}",
            get(move || {
                let hits_srv = Arc::clone(&hits_srv);
                async move {
                    hits_srv.fetch_add(1, Ordering::SeqCst);
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let mut cfg = WorkerAgentConfig::default_for_node(
        format!("http://{addr}"),
        String::new(),
        "wifi-ollama".into(),
        "WIFI-OLLAMA".into(),
        "host".into(),
        tmp.path().join("ws"),
        tmp.path().join("engine"),
    );
    cfg.ollama_blob_dirs_override = Some(vec![blobs_dir]);
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        tmp.path().join("ws"),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );

    agent.sync_model_if_needed(Some("sha256-local-test")).await;

    assert_eq!(
        http_file_hits.load(Ordering::SeqCst),
        0,
        "local Ollama GGUF blob hardlink must skip HTTP file transfer completely"
    );
    let staged = agent
        .model_cache
        .digest_dir("sha256-local-test")
        .join("model.gguf");
    assert!(staged.is_file(), "staged model.gguf must exist");
    let (staged_sha, staged_len) = streaming_file_sha256(&staged).unwrap();
    assert_eq!(staged_sha, blob_sha);
    assert_eq!(staged_len, gguf_bytes.len() as u64);

    srv.abort();
}

#[test]
fn stage_gguf_shards_for_worker_orders_split_shards_and_ignores_mmproj() {
    fn build_minimal_gguf(split: Option<(u16, u16)>, pad: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        let kv_cnt: u64 = if split.is_some() { 2 } else { 0 };
        buf.extend_from_slice(&kv_cnt.to_le_bytes());
        if let Some((no, cnt)) = split {
            for (k, v) in [("split.no", no), ("split.count", cnt)] {
                buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
                buf.extend_from_slice(k.as_bytes());
                buf.extend_from_slice(&2u32.to_le_bytes()); // TYPE_UINT16
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        buf.resize(buf.len() + pad, 0u8);
        buf
    }

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    // Write shard 1 (split.no=1, smaller), shard 0 (split.no=0, larger), and an auxiliary mmproj blob
    fs::write(dir.join("sha256-bbbb"), build_minimal_gguf(Some((1, 2)), 100)).unwrap();
    fs::write(dir.join("sha256-aaaa"), build_minimal_gguf(Some((0, 2)), 200)).unwrap();
    fs::write(dir.join("mmproj-f16.gguf"), build_minimal_gguf(None, 50)).unwrap();

    let primary = stage_gguf_shards_for_worker(dir).expect("should stage split shards");
    assert!(
        primary.ends_with("model-00001-of-00002.gguf"),
        "got {}",
        primary.display()
    );
    let staged_dir = dir.join("staged-shards");
    let s1 = staged_dir.join("model-00001-of-00002.gguf");
    let s2 = staged_dir.join("model-00002-of-00002.gguf");
    assert!(s1.is_file() && s2.is_file());
    assert_eq!(fs::metadata(&s1).unwrap().len(), fs::metadata(dir.join("sha256-aaaa")).unwrap().len());
    assert_eq!(fs::metadata(&s2).unwrap().len(), fs::metadata(dir.join("sha256-bbbb")).unwrap().len());
    assert!(!staged_dir.join("model-00003-of-00003.gguf").exists());

    // Standalone model + mmproj must pick the standalone model directly without linking mmproj
    let tmp2 = tempfile::tempdir().unwrap();
    let d2 = tmp2.path();
    fs::write(d2.join("sha256-main"), build_minimal_gguf(None, 400)).unwrap();
    fs::write(d2.join("mmproj-vision.gguf"), build_minimal_gguf(None, 800)).unwrap();
    let single = stage_gguf_shards_for_worker(d2).expect("should pick standalone model");
    assert_eq!(single, d2.join("sha256-main"));
}

#[tokio::test]
async fn container_train_worker_directive_drains_inference_before_launch_and_bubbles_errors_loudly() {
    use crate::cluster::container_train::{
        BoxFuture, ContainerLaunchSpec, ContainerProcessLauncher, InferenceDrainHooks,
        InferenceDrainResult, WorkerDrainTarget,
    };
    use crate::cluster::models::{InferenceRole, LeaseState};

    let log_events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    struct MockWorkerDrain {
        events: Arc<Mutex<Vec<String>>>,
    }
    impl InferenceDrainHooks for MockWorkerDrain {
        fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
            let ev = Arc::clone(&self.events);
            Box::pin(async move {
                ev.lock().unwrap().push("worker:drain_local".into());
                InferenceDrainResult {
                    node_id: "worker-1".into(),
                    target_ip: Some("127.0.0.1".into()),
                    ok: true,
                    stopped_processes: vec!["rpc-server.exe".into()],
                    vram_free_mb_after: Some(12_000),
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
            Box::pin(async { Ok(()) })
        }
        fn restore_remote_worker(&self, _: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async { Ok(()) })
        }
    }

    struct MockWorkerLauncher {
        events: Arc<Mutex<Vec<String>>>,
        fail: AtomicBool,
        last_args: Mutex<Vec<String>>,
    }
    impl ContainerProcessLauncher for MockWorkerLauncher {
        fn launch(
            &self,
            spec: &ContainerLaunchSpec,
            _log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            self.events.lock().unwrap().push("worker:launch".into());
            *self.last_args.lock().unwrap() = spec.args.clone();
            if self.fail.load(Ordering::SeqCst) {
                return Err("stderr: CUDA OOM during container init".into());
            }
            Ok(None)
        }
        fn cleanup_container(&self, name: &str) {
            self.events.lock().unwrap().push(format!("worker:cleanup:{name}"));
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let cfg = WorkerAgentConfig::default_for_node(
        "http://127.0.0.1:11438".into(),
        "0123456789abcdef0123456789abcdef".into(),
        "worker-1".into(),
        "WORKER-PC".into(),
        "node".into(),
        tmp.path().join("state"),
        tmp.path().join("engine"),
    );
    let wake = Arc::new(Notify::new());
    let agent = Arc::new(WorkerAgent::new_with_workspace(
        cfg,
        tmp.path().join("workspace"),
        100_000_000_000,
        wake,
    ));
    let mock_launcher = Arc::new(MockWorkerLauncher {
        events: Arc::clone(&log_events),
        fail: AtomicBool::new(false),
        last_args: Mutex::new(Vec::new()),
    });
    agent.set_container_hooks(
        Arc::clone(&mock_launcher) as Arc<dyn ContainerProcessLauncher>,
        Arc::new(MockWorkerDrain {
            events: Arc::clone(&log_events),
        }),
    );

    let secret = "fedcba9876543210fedcba9876543210";
    let dir = HeartbeatDirective {
        ok: true,
        cluster_epoch: 1,
        lease_state: LeaseState::Active,
        lease_ttl_sec: 12,
        expires_utc: Utc::now() + chrono::Duration::seconds(12),
        next_heartbeat_sec: 3,
        assigned_training_tier: TrainingTier::FullGpu,
        assigned_inference_role: InferenceRole::Offline,
        work_unit_id: Some("ct-run-1".into()),
        work_unit: WorkUnitSpec::ContainerTrainWorker {
            run_id: "ct-run-1".into(),
            coordinator_host: "169.254.42.10".into(),
            coordinator_backup_hosts: Vec::new(),
            control_port: 29500,
            tensor_port: 29510,
            expected_nodes: 2,
            model_id: None,
            workload: "sft".into(),
            trainer_backend: "native".into(),
            parallelism_mode: "pipeline_1f1b".into(),
            cluster_token: secret.into(),
            image_tag: None,
            runtime_mode: Some("docker_nat".into()),
            advertise_ip: Some("169.254.42.11".into()),
            drain_inference_before_launch: true,
            continuous: true,
            steps_per_round: 20,
            max_rounds: 0,
            max_consecutive_restarts: 5,
            restart_backoff_base_ms: 2000,
            restart_backoff_max_ms: 30000,
            rollback_eval_tolerance: 0.05,
            restart_epoch: 0,
        },
        training_bundle_version: None,
        engine_bundle_version: None,
        desired_model_digest: None,
        desired_model_tag: None,
        coordinator_base_url: None,
        coordinator_endpoints: Vec::new(),
        observed_peer_ip: None,
        effective_link_class: Some(WireLinkClass::EthernetDirect),
        preferred_delta_format: None,
        message: "container train".into(),
    };

    agent.apply_directive(&dir).await;
    let snap = agent.snapshot();
    assert_eq!(snap.phase, WorkerPhase::Training);
    assert!(snap.worker_error.is_none());
    {
        let ev = log_events.lock().unwrap();
        assert_eq!(ev.as_slice(), &["worker:drain_local", "worker:launch"]);
    }
    {
        let args = mock_launcher.last_args.lock().unwrap();
        assert!(
            !args.iter().any(|a| a.contains(secret)),
            "Raw secret must never appear on worker container argv"
        );
    }

    // Transition back to Standby cleans up container + token file
    let mut standby = dir.clone();
    standby.work_unit = WorkUnitSpec::Standby;
    agent.apply_directive(&standby).await;
    assert_eq!(agent.snapshot().phase, WorkerPhase::Ready);

    // Launch failure MUST bubble loud stderr error into WorkerPhase::Error
    mock_launcher.fail.store(true, Ordering::SeqCst);
    let mut dir_fail = dir;
    if let WorkUnitSpec::ContainerTrainWorker { ref mut run_id, .. } = dir_fail.work_unit {
        *run_id = "ct-run-fail".into();
    }
    agent.apply_directive(&dir_fail).await;
    let err_snap = agent.snapshot();
    assert_eq!(err_snap.phase, WorkerPhase::Error);
    assert!(
        err_snap
            .worker_error
            .as_deref()
            .unwrap_or("")
            .contains("CUDA OOM")
    );
}

#[tokio::test]
async fn workload_retry_timer_exponential_backoff_circuit_pause_and_draft_helper_throttling() {
    let mut timer = WorkloadRetryTimer::default();
    let t0 = Instant::now();
    assert_eq!(timer.record_failure(t0), (Duration::from_secs(2), false));
    assert_eq!(timer.record_failure(t0), (Duration::from_secs(4), false));
    assert_eq!(timer.record_failure(t0), (Duration::from_secs(8), false));
    assert_eq!(timer.record_failure(t0), (Duration::from_secs(16), false));
    assert_eq!(
        timer.record_failure(t0),
        (Duration::from_secs(WORKLOAD_CIRCUIT_PAUSE_SEC), true)
    );
    assert!(timer.is_throttled(t0 + Duration::from_secs(60)));
    timer.reset();
    assert!(!timer.is_throttled(t0));

    // DraftHelper failure (missing GGUF or missing binary) must throttle repeated heartbeats
    // rather than clearing its timer in a wildcard arm.
    let tmp = tempdir().unwrap();
    let ws = tmp.path().join("ws-draft-backoff");
    let empty_engine = tmp.path().join("missing-engine");
    fs::create_dir_all(&ws).unwrap();
    fs::create_dir_all(&empty_engine).unwrap();
    let cfg = WorkerAgentConfig::default_for_node(
        "http://127.0.0.1:11438".into(),
        "tok-12345678901234567890123456".into(),
        "w-draft".into(),
        "HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        empty_engine,
    );
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        ws,
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    let emissions = Arc::new(Mutex::new(0usize));
    let em_cb = Arc::clone(&emissions);
    agent.set_snapshot_callback(Arc::new(move |_| {
        *em_cb.lock().unwrap() += 1;
    }));
    let draft_dir = HeartbeatDirective {
        ok: true,
        cluster_epoch: 1,
        lease_state: LeaseState::Active,
        lease_ttl_sec: 12,
        expires_utc: Utc::now() + chrono::Duration::seconds(12),
        next_heartbeat_sec: 3,
        assigned_training_tier: TrainingTier::SoloExcluded,
        assigned_inference_role: InferenceRole::DraftHelper,
        work_unit_id: Some("draft-1".into()),
        work_unit: WorkUnitSpec::DraftHelper {
            target_model_digest: "sha256:target".into(),
            draft_model_tag: "dflash".into(),
            draft_model_path: "C:\\nonexistent\\draft.gguf".into(),
            draft_port: 11440,
            verifyd_port: 11441,
            coordinator_ip: "127.0.0.1".into(),
            kv_cache_type: "q8_0".into(),
            ctx_size: Some(8192),
        },
        training_bundle_version: None,
        engine_bundle_version: None,
        desired_model_digest: None,
        desired_model_tag: None,
        coordinator_base_url: None,
        coordinator_endpoints: Vec::new(),
        observed_peer_ip: None,
        effective_link_class: None,
        preferred_delta_format: None,
        message: "draft".into(),
    };
    agent.apply_directive(&draft_dir).await;
    let after_first = *emissions.lock().unwrap();
    agent.apply_directive(&draft_dir).await;
    assert_eq!(
        *emissions.lock().unwrap(),
        after_first,
        "DraftHelper retry timer must throttle repeated heartbeats during backoff"
    );
}

#[tokio::test]
async fn same_tick_failover_token_reload_and_synchronized_hysteresis() {
    use axum::{
        extract::State,
        http::{HeaderMap, StatusCode},
        response::IntoResponse,
        routing::{get, post},
        Json, Router,
    };

    let expected_token = Arc::new(Mutex::new("b".repeat(64)));
    let expected_tok_hb = Arc::clone(&expected_token);
    let advertised_ep = "http://192.168.55.10:11438".to_string();
    let adv_clone = advertised_ep.clone();

    let app = Router::new()
        .route(
            "/oflo/cluster/status",
            get(|headers: HeaderMap, State(tok): State<Arc<Mutex<String>>>| async move {
                let cur = tok.lock().unwrap().clone();
                let auth = headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                if auth == format!("Bearer {cur}") {
                    (StatusCode::OK, Json(serde_json::json!({ "ok": true, "isCoordinator": true }))).into_response()
                } else {
                    (StatusCode::UNAUTHORIZED, Json(serde_json::json!({ "ok": false }))).into_response()
                }
            }),
        )
        .route(
            "/oflo/cluster/heartbeat",
            post(move |headers: HeaderMap, State(tok): State<Arc<Mutex<String>>>| {
                let adv = adv_clone.clone();
                async move {
                    let cur = tok.lock().unwrap().clone();
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    if auth != format!("Bearer {cur}") {
                        return (StatusCode::UNAUTHORIZED, Json(serde_json::json!({ "ok": false }))).into_response();
                    }
                    Json(HeartbeatDirective {
                        ok: true,
                        cluster_epoch: 7,
                        lease_state: LeaseState::Active,
                        lease_ttl_sec: 12,
                        expires_utc: Utc::now() + chrono::Duration::seconds(12),
                        next_heartbeat_sec: 3,
                        assigned_training_tier: TrainingTier::SoloExcluded,
                        assigned_inference_role: InferenceRole::Offline,
                        work_unit_id: None,
                        work_unit: WorkUnitSpec::Standby,
                        training_bundle_version: None,
                        engine_bundle_version: None,
                        desired_model_digest: None,
                        desired_model_tag: None,
                        coordinator_base_url: Some(adv.clone()),
                        coordinator_endpoints: vec![adv],
                        observed_peer_ip: Some("127.0.0.1".into()),
                        effective_link_class: Some(WireLinkClass::EthernetSwitch),
                        preferred_delta_format: None,
                        message: "ok".into(),
                    })
                    .into_response()
                }
            }),
        )
        .with_state(expected_tok_hb);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let live_addr = listener.local_addr().unwrap();
    let (srv_tx, srv_rx) = tokio::sync::oneshot::channel::<()>();
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = srv_rx.await;
            })
            .await;
    });

    // Pick an unused closed local port to simulate a dead primary NIC
    let dead_port = {
        let tmp_l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        tmp_l.local_addr().unwrap().port()
    };

    let tmp = tempdir().unwrap();
    let store = OfloConfigStore::new(tmp.path(), None);
    let mut sec = store.load_secrets();
    sec.paired_host_token = "b".repeat(64);
    store.save_secrets(&sec).unwrap();

    let mut cfg = WorkerAgentConfig::default_for_node(
        format!("http://127.0.0.1:{dead_port}"),
        "a".repeat(64), // stale in-memory token -> triggers 401 self-heal reload from disk!
        "w-failover-test".into(),
        "HOST-TEST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    cfg.backup_coordinator_urls = vec![format!("http://127.0.0.1:{}", live_addr.port())];
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        tmp.path().join("ws"),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );

    // 1. Single heartbeat tick must BOTH fail over from dead port -> live port AND reload
    //    the fresh paired_host_token from disk after 401, succeeding on the SAME tick!
    let dir = agent
        .send_heartbeat_once()
        .await
        .expect("same-tick failover + 401 token disk reload must succeed");
    assert_eq!(dir.cluster_epoch, 7);
    let health = agent.connection_health_snapshot();
    assert_eq!(health.connection_state, PeerConnectionState::Connected);
    assert_eq!(health.error_kind, ConnectionErrorKind::None);
    assert_eq!(health.consecutive_failures, 0);
    assert_eq!(
        health.last_self_heal_action.as_deref(),
        Some("reloaded_paired_token_from_store")
    );
    assert!(
        health
            .known_coordinator_endpoints
            .iter()
            .any(|u| u == &advertised_ep),
        "Coordinator advertised endpoints must be merged into pool: {:?}",
        health.known_coordinator_endpoints
    );

    // 2. When token is genuinely revoked on server (doesn't match disk), classify AuthRejected.
    *expected_token.lock().unwrap() = "c".repeat(64);
    let auth_err = agent.send_heartbeat_once().await.unwrap_err();
    assert!(auth_err.contains("401"), "err={auth_err}");
    let auth_health = agent.connection_health_snapshot();
    assert_eq!(auth_health.connection_state, PeerConnectionState::AuthRejected);
    assert_eq!(auth_health.error_kind, ConnectionErrorKind::AuthRejected);

    // 3. Restore valid token, re-establish active 12s lease, then kill server -> verify
    //    synchronized hysteresis: Reconnecting while within lease TTL, Disconnected after 3 misses.
    *expected_token.lock().unwrap() = "b".repeat(64);
    agent.send_heartbeat_once().await.unwrap();
    assert_eq!(
        agent.connection_health_snapshot().connection_state,
        PeerConnectionState::Connected
    );

    // Remove unroutable LAN IP so shutdown test fails immediately on dead loopback ports.
    agent.retarget_coordinator_endpoints(
        format!("http://127.0.0.1:{}", live_addr.port()),
        Vec::new(),
        "b".repeat(64),
        None,
    );
    agent.send_heartbeat_once().await.unwrap();
    let _ = srv_tx.send(());
    let _ = srv_handle.await;

    assert!(agent.send_heartbeat_once().await.is_err());
    assert_eq!(
        agent.connection_health_snapshot().connection_state,
        PeerConnectionState::Reconnecting,
        "1st miss within active lease TTL must stay Reconnecting, not flap to Disconnected"
    );
    assert!(agent.send_heartbeat_once().await.is_err());
    assert_eq!(
        agent.connection_health_snapshot().connection_state,
        PeerConnectionState::Reconnecting,
        "2nd miss within active lease TTL must stay Reconnecting"
    );
    assert!(agent.send_heartbeat_once().await.is_err());
    assert_eq!(
        agent.connection_health_snapshot().connection_state,
        PeerConnectionState::Disconnected,
        "3rd consecutive miss must transition to Disconnected"
    );
}

#[tokio::test]
async fn faster_link_upgrade_rejects_401_and_promotes_only_on_200() {
    use axum::{http::StatusCode, routing::get, Json, Router};

    // Faster-ranked endpoint returns 401 Unauthorized -> MUST NOT be promoted!
    let app_401 = Router::new().route(
        "/oflo/cluster/status",
        get(|| async { (StatusCode::UNAUTHORIZED, Json(serde_json::json!({ "ok": false }))) }),
    );
    let l1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a1 = l1.local_addr().unwrap();
    let h1 = tokio::spawn(async move {
        let _ = axum::serve(l1, app_401).await;
    });

    let app_ok = Router::new().route(
        "/oflo/cluster/heartbeat",
        axum::routing::post(|| async {
            Json(HeartbeatDirective {
                ok: true,
                cluster_epoch: 1,
                lease_state: LeaseState::Active,
                lease_ttl_sec: 12,
                expires_utc: Utc::now() + chrono::Duration::seconds(12),
                next_heartbeat_sec: 3,
                assigned_training_tier: TrainingTier::SoloExcluded,
                assigned_inference_role: InferenceRole::Offline,
                work_unit_id: None,
                work_unit: WorkUnitSpec::Standby,
                training_bundle_version: None,
                engine_bundle_version: None,
                desired_model_digest: None,
                desired_model_tag: None,
                coordinator_base_url: None,
                coordinator_endpoints: Vec::new(),
                observed_peer_ip: None,
                effective_link_class: None,
                preferred_delta_format: None,
                message: "ok".into(),
            })
        }),
    );
    let l2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let a2 = l2.local_addr().unwrap();
    let h2 = tokio::spawn(async move {
        let _ = axum::serve(l2, app_ok).await;
    });

    let tmp = tempdir().unwrap();
    let mut cfg = WorkerAgentConfig::default_for_node(
        format!("http://127.0.0.1:{}", a1.port()),
        "tok-12345678901234567890123456".into(),
        "w-upgrade-401".into(),
        "HOST".into(),
        "host".into(),
        tmp.path().to_path_buf(),
        tmp.path().join("engine"),
    );
    cfg.backup_coordinator_urls = vec![format!("http://127.0.0.1:{}", a2.port())];
    let agent = WorkerAgent::new_with_workspace(
        cfg,
        tmp.path().join("ws"),
        200 * 1024 * 1024 * 1024,
        Arc::new(Notify::new()),
    );
    // Start on index 1 (the healthy backup) so index 0 (401 server) is probed for upgrade.
    agent.endpoint_pool.promote_to(1);
    assert_eq!(agent.endpoint_pool.active_index(), 1);
    agent.send_heartbeat_once().await.unwrap();
    assert_eq!(
        agent.endpoint_pool.active_index(),
        1,
        "401 Unauthorized on faster candidate must NEVER promote over working endpoint"
    );
    h1.abort();
    h2.abort();
}

#[test]
fn resolve_guard_link_class_handles_dual_homed_direct_ethernet_and_blocks_wifi_ll_tailscale_public() {
    use crate::lan_policy::{ClusterLanInterface, LocalLanInterface};

    let wired_if = ClusterLanInterface {
        iface: LocalLanInterface {
            address: "169.254.42.20".parse().unwrap(),
            broadcast: "169.254.255.255".parse().unwrap(),
            link_class: LinkClass::WiredEthernet,
            link_speed_mbps: 2500,
        },
        adapter_name: "Ethernet 2".into(),
        description: "Wired Ethernet".into(),
        is_link_local: true,
    };
    let wifi_if = ClusterLanInterface {
        iface: LocalLanInterface {
            address: "192.168.1.20".parse().unwrap(),
            broadcast: "192.168.1.255".parse().unwrap(),
            link_class: LinkClass::Wifi,
            link_speed_mbps: 600,
        },
        adapter_name: "Wi-Fi".into(),
        description: "Wi-Fi".into(),
        is_link_local: false,
    };

    // Dual-homed worker whose active heartbeat endpoint temporarily fell back to Wi-Fi,
    // while coordinator_ip + endpoint pool also contains Direct-Ethernet 169.254.42.10,
    // plus poisoned Tailscale & public endpoints that must be stripped.
    let (cls, allow) = resolve_guard_link_class_and_allowlist(
        "169.254.42.10".parse().unwrap(),
        "http://192.168.1.10:11438",
        &[
            "http://192.168.1.10:11438".into(),
            "http://169.254.42.10:11438".into(),
            "http://100.64.0.1:11438".into(),
            "http://8.8.8.8:11438".into(),
        ],
        &[wifi_if.clone(), wired_if],
        ClusterTransportMode::Auto,
    );
    assert_eq!(cls, LinkClass::WiredEthernet);
    assert!(allow.contains(&"169.254.42.10".parse::<IpAddr>().unwrap()));
    assert!(allow.contains(&"192.168.1.10".parse::<IpAddr>().unwrap()));
    assert!(!allow.contains(&"100.64.0.1".parse::<IpAddr>().unwrap()));
    assert!(!allow.contains(&"8.8.8.8".parse::<IpAddr>().unwrap()));

    // Wi-Fi-only worker MUST NOT promote to WiredEthernet and MUST drop 169.254.42.10.
    let (wifi_cls, wifi_allow) = resolve_guard_link_class_and_allowlist(
        "192.168.1.10".parse().unwrap(),
        "http://192.168.1.10:11438",
        &[
            "http://192.168.1.10:11438".into(),
            "http://169.254.42.10:11438".into(),
            "http://100.64.0.1:11438".into(),
        ],
        &[wifi_if],
        ClusterTransportMode::Auto,
    );
    assert_eq!(wifi_cls, LinkClass::Wifi);
    assert_eq!(wifi_allow, vec!["192.168.1.10".parse::<IpAddr>().unwrap()]);
}

#[tokio::test]
async fn classify_reqwest_error_and_http_status_emit_actionable_connection_messages() {
    use axum::http::StatusCode;
    use std::time::Duration;

    let dead_port = {
        let tmp = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        tmp.local_addr().unwrap().port()
    };
    let err = reqwest::Client::builder()
        .timeout(Duration::from_millis(400))
        .build()
        .unwrap()
        .get(format!("http://127.0.0.1:{dead_port}/oflo/cluster/heartbeat"))
        .send()
        .await
        .expect_err("closed port must fail");
    let (kind, msg) = classify_reqwest_error(&err);
    assert_eq!(
        kind,
        ConnectionErrorKind::ConnectionRefused,
        "raw={err}; classified={msg}"
    );
    assert!(
        msg.contains("refused") || msg.to_ascii_lowercase().contains("refused"),
        "expected refused failure message, got {msg}"
    );
    assert!(
        msg.contains("11438") || msg.contains("cluster daemon"),
        "expected operator hint naming the cluster daemon, got {msg}"
    );

    let timed = reqwest::Client::builder()
        .connect_timeout(Duration::from_millis(50))
        .timeout(Duration::from_millis(80))
        .build()
        .unwrap()
        .get("http://192.0.2.1:9/") // TEST-NET-1, unroutable
        .send()
        .await
        .expect_err("unroutable TEST-NET-1 must fail");
    let (t_kind, t_msg) = classify_reqwest_error(&timed);
    assert!(
        matches!(
            t_kind,
            ConnectionErrorKind::Timeout | ConnectionErrorKind::NetworkUnreachable
        ),
        "expected timeout or unreachable for TEST-NET-1, got {t_kind:?} ({t_msg})"
    );

    let (k401, m401) = classify_http_status(StatusCode::UNAUTHORIZED);
    assert_eq!(k401, ConnectionErrorKind::AuthRejected);
    assert!(m401.contains("401"));
    let (k403, m403) = classify_http_status(StatusCode::FORBIDDEN);
    assert_eq!(k403, ConnectionErrorKind::ForbiddenPolicy);
    assert!(m403.contains("403"));
    let (k409, m409) = classify_http_status(StatusCode::CONFLICT);
    assert_eq!(k409, ConnectionErrorKind::EpochConflict);
    assert!(m409.contains("409"));
    let (k500, m500) = classify_http_status(StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(k500, ConnectionErrorKind::ServerError);
    assert!(m500.contains("500"));
}
