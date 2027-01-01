use super::*;
use tempfile::TempDir;

#[test]
fn llama_server_args_emit_cluster_rpc_split_tensor_override_and_draft_flags() {
    let cfg = json!({
        "rpcEndpoints": ["192.168.1.20:50052", "192.168.1.21:50052"],
        "splitMode": "layer",
        "tensorSplit": [0.30, 0.35, 0.35],
        "tensorOverrides": [
            ".*engram.*=CPU",
            { "pattern": "blk\\.(20|21)\\.ffn_.*_exps\\.weight", "device": "CPU" }
        ],
        "modelDraft": "C:\\models\\draft.gguf",
        "apiKey": "ephemeral-secret"
    });
    let args = build_llama_server_args(&cfg, "127.0.0.1", 11436, "C:\\models\\main.gguf");
    assert!(args.windows(2).any(|w| w[0] == "--rpc" && w[1] == "192.168.1.20:50052,192.168.1.21:50052"));
    assert!(args.windows(2).any(|w| w[0] == "--split-mode" && w[1] == "layer"));
    assert!(args.windows(2).any(|w| w[0] == "--tensor-split" && w[1] == "0.30,0.35,0.35"));
    assert!(args.windows(2).any(|w| w[0] == "-ot" && w[1] == ".*engram.*=CPU"));
    assert!(args.windows(2).any(|w| w[0] == "-ot" && w[1] == "blk\\.(20|21)\\.ffn_.*_exps\\.weight=CPU"));
    assert!(args.windows(2).any(|w| w[0] == "--model-draft" && w[1] == "C:\\models\\draft.gguf"));
    assert!(args.windows(2).any(|w| w[0] == "--api-key" && w[1] == "ephemeral-secret"));
}

#[test]
fn resolve_rpc_server_exe_finds_only_native_oflo_rpc_and_ignores_legacy_ggml() {
    let tmp = TempDir::new().unwrap();
    let bin_dir = tmp.path().join("bin");
    fs::create_dir_all(&bin_dir).unwrap();

    let legacy_name = if cfg!(windows) { "rpc-server.exe" } else { "rpc-server" };
    let modern_name = if cfg!(windows) { "ggml-rpc-server.exe" } else { "ggml-rpc-server" };
    let native_name = if cfg!(windows) { "oflo-rpc.exe" } else { "oflo-rpc" };

    // Legacy ggml binaries must NEVER be picked
    let legacy = bin_dir.join(legacy_name);
    let modern = bin_dir.join(modern_name);
    fs::write(&legacy, b"stub").unwrap();
    fs::write(&modern, b"stub").unwrap();
    let resolved_without_native = resolve_rpc_server_exe(tmp.path());
    assert_ne!(resolved_without_native, legacy);
    assert_ne!(resolved_without_native, modern);
    assert_eq!(
        resolved_without_native.file_name().and_then(|s| s.to_str()),
        Some(native_name)
    );

    // Native oflo-rpc.exe in engine/bin is resolved cleanly
    let native = bin_dir.join(native_name);
    fs::write(&native, b"stub").unwrap();
    let resolved = resolve_rpc_server_exe(tmp.path());
    assert_eq!(
        resolved.file_name().and_then(|s| s.to_str()),
        Some(native_name)
    );
}

#[tokio::test]
async fn reconfigure_rpc_pool_atomic_toggles_hold_queue_and_rolls_back_on_error() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("engine-config.json");
    fs::write(&cfg_path, r#"{"modelPath":"C:\\models\\test.gguf","nParallel":4}"#).unwrap();

    let hold_events = std::sync::Arc::new(std::sync::Mutex::new(Vec::<bool>::new()));
    let he1 = std::sync::Arc::clone(&hold_events);
    let ok_res = reconfigure_rpc_pool_atomic_with_hooks(
        &cfg_path,
        &["192.168.137.2:50052".to_string()],
        Some(&[0.6, 0.4]),
        move |flag| {
            let h = std::sync::Arc::clone(&he1);
            async move { h.lock().unwrap().push(flag); }
        },
        |val| async move {
            assert_eq!(val["rpcEndpoints"][0], "192.168.137.2:50052");
            assert_eq!(val["splitMode"], "layer");
            Ok(())
        },
    )
    .await
    .unwrap();
    assert!(ok_res.ok && !ok_res.rolled_back);
    assert_eq!(*hold_events.lock().unwrap(), vec![true, false]);

    let he2 = std::sync::Arc::clone(&hold_events);
    let fail_res = reconfigure_rpc_pool_atomic_with_hooks(
        &cfg_path,
        &[],
        None,
        move |flag| {
            let h = std::sync::Arc::clone(&he2);
            async move { h.lock().unwrap().push(flag); }
        },
        |_val| async move { Err("simulated restart error".to_string()) },
    )
    .await
    .unwrap();
    assert!(!fail_res.ok && fail_res.rolled_back);
    let restored: Value = serde_json::from_str(&fs::read_to_string(&cfg_path).unwrap()).unwrap();
    assert_eq!(restored["rpcEndpoints"][0], "192.168.137.2:50052");
    assert_eq!(*hold_events.lock().unwrap(), vec![true, false, true, false]);
}

#[tokio::test]
async fn engine_device_order_timeout_scaling_and_bak_rollback_restart() {
    let cfg = json!({
        "deviceOrder": ["CUDA0", "RPC0"],
        "rpcEndpoints": ["192.168.1.20:50052"],
        "splitMode": "layer",
        "tensorSplit": [0.62, 0.38]
    });
    let args = build_llama_server_args(&cfg, "127.0.0.1", 11436, "C:\\models\\test.gguf");
    assert!(args.windows(2).any(|w| w[0] == "--device" && w[1] == "CUDA0,RPC0"));
    assert!(args.windows(2).any(|w| w[0] == "--rpc" && w[1] == "192.168.1.20:50052"));
    let rpc_idx = args.iter().position(|a| a == "--rpc").unwrap();
    let dev_idx = args.iter().position(|a| a == "--device").unwrap();
    assert!(
        rpc_idx < dev_idx,
        "--rpc MUST precede --device so llama.cpp registers RPC0 before validating --device"
    );

    let eth_timeout = compute_rpc_load_timeout(12 * 1024 * 1024 * 1024, 250 * 1024 * 1024);
    let wifi_timeout = compute_rpc_load_timeout(12 * 1024 * 1024 * 1024, 35 * 1024 * 1024);
    assert!(eth_timeout >= Duration::from_secs(60));
    assert!(wifi_timeout >= eth_timeout && wifi_timeout <= Duration::from_secs(240));

    // Verify rollback restores .bak AND invokes restart_engine a 2nd time on the restored config!
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("engine-config.json");
    fs::write(&cfg_path, r#"{"modelPath":"C:\\models\\solo.gguf","nParallel":4}"#).unwrap();
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_c = std::sync::Arc::clone(&calls);
    let outcome = reconfigure_rpc_pool_atomic_with_hooks_v2(
        &cfg_path,
        &["CUDA0".into(), "RPC0".into()],
        &["192.168.1.20:50052".into()],
        Some(&[0.62, 0.38]),
        |_| async {},
        move |val| {
            let n = calls_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async move {
                if n == 0 {
                    assert_eq!(val["deviceOrder"][0], "CUDA0");
                    Err("rpc connect refused".to_string())
                } else {
                    assert!(val.get("rpcEndpoints").is_none(), "rollback restart must use restored solo config");
                    Ok(())
                }
            }
        },
    )
    .await
    .unwrap();
    assert!(!outcome.ok && outcome.rolled_back);
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[test]
fn stage_shards_dir_atomic_preserves_existing_dir_on_missing_shard_error() {
    let tmp = TempDir::new().unwrap();
    let engine_dir = tmp.path().join("engine");
    let blobs = tmp.path().join("blobs");
    fs::create_dir_all(&blobs).unwrap();

    let s1 = blobs.join("s1.gguf");
    let s2 = blobs.join("s2.gguf");
    fs::write(&s1, b"shard-one-data").unwrap();
    fs::write(&s2, b"shard-two-data").unwrap();

    let (first, total, staged) = stage_shards_dir_atomic(
        &engine_dir,
        &[
            s1.to_string_lossy().into_owned(),
            s2.to_string_lossy().into_owned(),
        ],
    )
    .unwrap();
    assert!(Path::new(&first).is_file());
    assert_eq!(total, (b"shard-one-data".len() + b"shard-two-data".len()) as u64);
    assert_eq!(staged.len(), 2);

    // Failing staging with a missing shard MUST NOT destroy the existing active-shards dir!
    let missing = blobs.join("does-not-exist.gguf");
    let err = stage_shards_dir_atomic(
        &engine_dir,
        &[
            s1.to_string_lossy().into_owned(),
            missing.to_string_lossy().into_owned(),
        ],
    );
    assert!(err.is_err());
    assert!(
        Path::new(&first).is_file(),
        "existing staged shards must remain intact when new staging fails"
    );
}

#[test]
fn llama_server_args_normalizes_bare_rpc_tensor_override_and_drops_in_solo() {
    // 1. With RPC active, bare `=RPC0` MUST be rewritten to `=RPC0[<endpoint>]` for llama.cpp b13642+.
    let rpc_cfg = json!({
        "rpcEndpoints": ["192.168.0.49:50052"],
        "deviceOrder": ["CUDA0", "RPC0"],
        "splitMode": "layer",
        "tensorSplit": [0.90, 0.10],
        "tensorOverrides": [
            ".*engram.*=CPU",
            "token_embd\\.weight=RPC0"
        ]
    });
    let rpc_args = build_llama_server_args(&rpc_cfg, "127.0.0.1", 11436, "C:\\models\\main.gguf");
    assert!(
        rpc_args
            .windows(2)
            .any(|w| w[0] == "-ot" && w[1] == "token_embd\\.weight=RPC0[192.168.0.49:50052]"),
        "expected normalized RPC0[endpoint] buffer type in args: {rpc_args:?}"
    );
    assert!(
        !rpc_args
            .windows(2)
            .any(|w| w[0] == "-ot" && w[1] == "token_embd\\.weight=RPC0"),
        "bare =RPC0 must never reach llama-server: {rpc_args:?}"
    );

    // 2. In Solo mode (no rpcEndpoints), stale `=RPC0` / `=RPC0[...]` overrides MUST be dropped.
    let solo_cfg = json!({
        "tensorOverrides": [
            ".*engram.*=CPU",
            "token_embd\\.weight=RPC0",
            "token_embd\\.weight=RPC0[192.168.0.49:50052]"
        ]
    });
    let solo_args = build_llama_server_args(&solo_cfg, "127.0.0.1", 11436, "C:\\models\\main.gguf");
    assert!(solo_args.windows(2).any(|w| w[0] == "-ot" && w[1] == ".*engram.*=CPU"));
    assert!(
        !solo_args.iter().any(|a| a.contains("RPC0")),
        "Solo mode must drop stale RPC0 overrides: {solo_args:?}"
    );
}

#[test]
fn prefer_v8_default_is_true_and_host_cluster_modes_bind_lan_wildcard() {
    const _: () = assert!(DEFAULT_PREFER_V8_ENGINE);

    let tmp = tempfile::TempDir::new().unwrap();
    let engine_dir = tmp.path().join("engine");
    fs::create_dir_all(&engine_dir).unwrap();
    let v8_name = if cfg!(windows) {
        "oflo-engine.exe"
    } else {
        "oflo-engine"
    };
    let v8_path = engine_dir.join(v8_name);
    fs::write(&v8_path, b"mock-v8").unwrap();

    let (resolved, is_v8) = resolve_default_engine_exe(&engine_dir);
    assert!(is_v8);
    assert_eq!(resolved, v8_path);

    let host_cfg = OfloConfig {
        role: OfloRole::Host,
        ..OfloConfig::default()
    };
    assert_eq!(
        effective_router_bind_host(&host_cfg, Some("127.0.0.1")),
        "0.0.0.0"
    );
    assert_eq!(
        effective_router_bind_host(&host_cfg, Some("localhost")),
        "0.0.0.0"
    );

    let mut cluster_cfg = OfloConfig {
        role: OfloRole::Standalone,
        ..OfloConfig::default()
    };
    cluster_cfg.cluster.enabled = true;
    assert_eq!(
        effective_router_bind_host(&cluster_cfg, Some("127.0.0.1")),
        "0.0.0.0"
    );

    let standalone_cfg = OfloConfig::default();
    assert_eq!(
        effective_router_bind_host(&standalone_cfg, Some("127.0.0.1")),
        "127.0.0.1"
    );
}

#[test]
fn canonical_multi_shard_gguf_stages_in_place_without_copying() {
    let tmp = tempfile::TempDir::new().unwrap();
    let models_dir = tmp.path().join("models");
    let engine_dir = tmp.path().join("engine");
    fs::create_dir_all(&models_dir).unwrap();
    fs::create_dir_all(&engine_dir).unwrap();

    let mut shard_paths = Vec::new();
    for i in 1..=5 {
        let p = models_dir.join(format!("DeepSeek-V4.1-Flash-{i:05}-of-00005.gguf"));
        fs::write(&p, vec![i as u8; 16]).unwrap();
        shard_paths.push(p.to_string_lossy().into_owned());
    }

    let (first, total_bytes, staged) =
        stage_shards_dir_atomic(&engine_dir, &shard_paths).expect("canonical in-place stage");
    assert_eq!(first, shard_paths[0]);
    assert_eq!(total_bytes, 80);
    assert_eq!(staged.len(), 5);
    assert!(
        !engine_dir.join("active-shards").exists(),
        "canonical multi-shard GGUFs must open in place with zero copy onto engine_dir"
    );
}

#[test]
fn stop_llama_server_only_kills_live_oflo_engine_pid_file() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();

    let bin_name = if cfg!(windows) {
        "oflo-engine.exe"
    } else {
        "oflo-engine"
    };
    let fake_engine = tmp.path().join(bin_name);
    #[cfg(windows)]
    {
        fs::copy(r"C:\Windows\System32\ping.exe", &fake_engine).unwrap();
    }
    #[cfg(not(windows))]
    {
        fs::copy("/bin/sleep", &fake_engine).unwrap();
    }

    let mut cmd = Command::new(&fake_engine);
    #[cfg(windows)]
    {
        cmd.args(["-t", "127.0.0.1"]);
    }
    #[cfg(not(windows))]
    {
        cmd.arg("30");
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = cmd.spawn().expect("spawn fake oflo-engine");
    let pid = child.id();
    fs::write(state_dir.join("oflo-engine.pid"), format!("{pid}\n")).unwrap();

    let unused_port = {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.local_addr().unwrap().port()
    };
    let result = stop_llama_server_only_on_port(&state_dir, unused_port);
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline && is_process_alive(pid) {
        std::thread::sleep(Duration::from_millis(25));
    }
    let still_alive = is_process_alive(pid);
    let _ = child.kill();
    let _ = child.wait();

    assert!(
        result.stopped_images.iter().any(|s| s.contains(&pid.to_string())),
        "stop must record the oflo-engine pid, got {:?}",
        result.stopped_images
    );
    assert!(
        !still_alive,
        "live oflo-engine.pid process {pid} must be terminated"
    );
    assert!(
        !state_dir.join("oflo-engine.pid").exists(),
        "stopped engine pid file must be removed"
    );
}

#[test]
fn oflo_engine_args_omit_legacy_cuda_device_and_skip_ggml_rpc_dll_checks() {
    assert!(is_oflo_engine_exe(Path::new(r"C:\oflo\oflo-engine.exe")));
    assert!(!is_oflo_engine_exe(Path::new(r"C:\oflo\llama-server.exe")));
    assert!(verify_rpc_engine_completeness(Path::new(r"C:\oflo\oflo-engine.exe"), true).is_ok());

    let cfg = json!({
        "ctxSize": 32768,
        "ubatchSize": 2048,
        "device": "CUDA0",
        "rpcEndpoints": ["192.168.0.49:50052"]
    });
    let args = build_oflo_engine_args(&cfg, "127.0.0.1", 11436, r"D:\models\model.gguf");
    assert!(args.contains(&"--model".to_string()));
    assert!(args.contains(&"--rpc".to_string()));
    assert!(args.contains(&"192.168.0.49:50052".to_string()));
    assert!(
        !args.iter().any(|a| a == "--device" || a == "CUDA0"),
        "oflo-engine auto-probes GPUs and falls back to CPU without --device CUDA0: {args:?}"
    );
}
