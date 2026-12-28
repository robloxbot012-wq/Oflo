use axum::http::StatusCode;
use oflo_core::lan_policy;
use oflo_core::lan_server::check_lan_boundary;
use oflo_core::resilience::{
    backup_path_for, is_valid_json_bytes, read_json_or_restore_backup, write_atomic_with_backup,
    write_json_atomic_with_backup, CircuitBreaker, CircuitState,
};
use oflo_core::routing_profile::is_destructive_or_force_git;
use oflo_core::{
    decide_route_v2, FileCueRecord, GraphCueReader, HookAction, LanPairingManager, LinkClass,
    ModelCapabilityProfile, OfloConfig, OfloConfigStore, OfloControlClient, OfloRole,
    PairClaimOutcome, RouteTarget, RoutingConfig, RoutingMode, RuntimeHealth, TaskTier,
    ToolCallContext, GCUE_HEADER_SIZE, GCUE_MAGIC, GCUE_VERSION,
};
use std::collections::HashMap;
use std::fs;
use std::net::IpAddr;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::TempDir;

fn count_matching_files(dir: &Path, predicate: impl Fn(&str) -> bool) -> Vec<String> {
    fs::read_dir(dir)
        .expect("read test dir")
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            predicate(&name).then_some(name)
        })
        .collect()
}

fn assert_no_temp_files(dir: &Path) {
    let leftovers = count_matching_files(dir, |name| name.contains(".tmp"));
    assert!(
        leftovers.is_empty(),
        "expected zero leftover .tmp files in {}, found: {leftovers:?}",
        dir.display()
    );
}

fn sample_file_cue_record(rel_path: &str, in_degree: u32, out_degree: u32) -> FileCueRecord {
    FileCueRecord {
        rel_path: rel_path.to_string(),
        sig_hash: "sig-test-01".to_string(),
        lines: 120,
        bytes: 3600,
        raw_tokens: 900,
        community_id: 1,
        in_degree,
        out_degree,
        affected_files_est: in_degree + out_degree,
        summary_source: "deterministic".to_string(),
        summary: "Test cue record for fault injection".to_string(),
        symbols: Vec::new(),
        cues: Vec::new(),
    }
}

// ============================================================================
// 1. Truncated / Bad-Magic / Corrupted cues.gidx -> clean Err, never panic
// ============================================================================

#[test]
fn fault_injection_gidx_truncated_bad_magic_version_and_oob_offsets() {
    let tmp = TempDir::new().unwrap();

    // 1a. Missing file
    let missing = tmp.path().join("does-not-exist.gidx");
    let err = GraphCueReader::open_gidx(&missing, None)
        .err()
        .expect("missing cues.gidx must return Err");
    assert!(
        err.contains("failed to open"),
        "unexpected missing-file error: {err}"
    );

    // 1b. Empty (0 bytes) and short truncated headers (16 bytes, 63 bytes)
    for (name, bytes) in [
        ("empty.gidx", vec![]),
        ("short16.gidx", vec![0x47, 0x43, 0x55, 0x45, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        ("short63.gidx", vec![0u8; GCUE_HEADER_SIZE - 1]),
    ] {
        let p = tmp.path().join(name);
        fs::write(&p, &bytes).unwrap();
        let err = GraphCueReader::open_gidx(&p, None)
            .err()
            .unwrap_or_else(|| panic!("{name} must return Err"));
        assert!(
            err.to_ascii_lowercase().contains("truncated"),
            "{name} expected truncated error, got: {err}"
        );
    }

    // 1c. Bad magic (64 bytes starting with NOPE)
    let mut bad_magic = vec![0u8; GCUE_HEADER_SIZE];
    bad_magic[0..4].copy_from_slice(b"NOPE");
    let bad_magic_path = tmp.path().join("bad_magic.gidx");
    fs::write(&bad_magic_path, &bad_magic).unwrap();
    let err = GraphCueReader::open_gidx(&bad_magic_path, None)
        .err()
        .expect("bad magic must return Err");
    assert!(
        err.to_ascii_lowercase().contains("magic"),
        "expected magic error, got: {err}"
    );

    // 1d. Unsupported version (valid magic, version 999)
    let mut bad_ver = vec![0u8; GCUE_HEADER_SIZE];
    bad_ver[0..4].copy_from_slice(&GCUE_MAGIC);
    bad_ver[4..6].copy_from_slice(&999u16.to_le_bytes());
    let bad_ver_path = tmp.path().join("bad_ver.gidx");
    fs::write(&bad_ver_path, &bad_ver).unwrap();
    let err = GraphCueReader::open_gidx(&bad_ver_path, None)
        .err()
        .expect("unsupported version must return Err");
    assert!(
        err.to_ascii_lowercase().contains("version"),
        "expected version error, got: {err}"
    );

    // 1e. Out-of-bounds section offsets (valid magic + version, file_count=4 but file is only 64B)
    let mut oob = vec![0u8; GCUE_HEADER_SIZE];
    oob[0..4].copy_from_slice(&GCUE_MAGIC);
    oob[4..6].copy_from_slice(&GCUE_VERSION.to_le_bytes());
    oob[32..36].copy_from_slice(&4u32.to_le_bytes()); // file_count = 4
    oob[40..48].copy_from_slice(&(GCUE_HEADER_SIZE as u64).to_le_bytes()); // file_dir_offset = 64
    oob[48..56].copy_from_slice(&(GCUE_HEADER_SIZE as u64).to_le_bytes());
    oob[56..64].copy_from_slice(&9999u64.to_le_bytes()); // payload_offset > len
    let oob_path = tmp.path().join("oob.gidx");
    fs::write(&oob_path, &oob).unwrap();
    let err = GraphCueReader::open_gidx(&oob_path, None)
        .err()
        .expect("OOB offsets must return Err");
    assert!(
        err.to_ascii_lowercase().contains("exceed"),
        "expected section bounds error, got: {err}"
    );

    // 1f. Valid cues.gidx truncated mid-file_dir -> open_gidx and open_file_dir_only return clean Err
    let repo_root = tmp.path().join("repo");
    let out_dir = repo_root.join("graphify-out");
    fs::create_dir_all(&out_dir).unwrap();
    let gidx_path = out_dir.join("cues.gidx");
    let records = vec![
        sample_file_cue_record("src/alpha.rs", 5, 2),
        sample_file_cue_record("src/beta.rs", 1, 3),
    ];
    GraphCueReader::write_gidx_for_test(&gidx_path, 1, 100, 2048, 0, &records)
        .expect("write valid test gidx");

    // Sanity check: valid file opens via open_file_dir_only and returns centrality
    let ok_reader = GraphCueReader::open_file_dir_only(&repo_root, false)
        .expect("valid cues.gidx opens via open_file_dir_only");
    let cent = ok_reader
        .file_centrality("src/alpha.rs")
        .expect("alpha centrality present");
    assert_eq!(cent.in_degree, 5);
    assert_eq!(cent.out_degree, 2);
    drop(ok_reader);

    let full_bytes = fs::read(&gidx_path).unwrap();
    assert!(full_bytes.len() > GCUE_HEADER_SIZE + 24);

    // Truncate right in the middle of file_dir (64 + 12 bytes)
    let trunc_dir_path = tmp.path().join("trunc_dir.gidx");
    fs::write(&trunc_dir_path, &full_bytes[..GCUE_HEADER_SIZE + 12]).unwrap();
    assert!(
        GraphCueReader::open_gidx(&trunc_dir_path, None).is_err(),
        "mid-file_dir truncation must return Err"
    );

    // Overwrite repo's cues.gidx with mid-dir truncation and check open_file_dir_only too
    fs::write(&gidx_path, &full_bytes[..GCUE_HEADER_SIZE + 12]).unwrap();
    assert!(
        GraphCueReader::open_file_dir_only(&repo_root, false).is_err(),
        "open_file_dir_only on mid-file_dir truncation must return Err"
    );

    // Truncate inside the JSON payload tail -> no panic on open or lookup
    let trunc_payload_path = tmp.path().join("trunc_payload.gidx");
    fs::write(&trunc_payload_path, &full_bytes[..full_bytes.len() - 10]).unwrap();
    if let Ok(reader) = GraphCueReader::open_gidx(&trunc_payload_path, None) {
        // Looking up every record must never panic (truncated tail record degrades to None)
        let _ = reader.lookup_file("src/alpha.rs");
        let _ = reader.lookup_file("src/beta.rs");
        let _ = reader.file_centrality("src/beta.rs");
    }
}

// ============================================================================
// 2. Corrupt oflo-config.json with valid .bak -> quarantine (cap 3) + atomic restore
// ============================================================================

#[test]
fn fault_injection_corrupt_oflo_config_quarantine_cap_and_atomic_bak_restore() {
    let tmp = TempDir::new().unwrap();
    let cfg_path = tmp.path().join("oflo-config.json");
    let bak_path = backup_path_for(&cfg_path);

    let user_cfg = OfloConfig {
        config_version: 7,
        role: OfloRole::Host,
        machine_name: "gpu-workstation-01".to_string(),
        connected_harnesses: vec!["claude-code".to_string(), "codex".to_string()],
        ollama_models_dir: r"D:\models\ollama".to_string(),
        routing: RoutingConfig::with_mode(RoutingMode::Aggressive),
        ..Default::default()
    };

    // First write creates primary; second write rotates valid primary -> .bak
    assert!(write_json_atomic_with_backup(&cfg_path, &user_cfg)
        .unwrap()
        .is_none());
    let rotated = write_json_atomic_with_backup(&cfg_path, &user_cfg).unwrap();
    assert_eq!(rotated.as_deref(), Some(bak_path.as_path()));
    assert!(bak_path.is_file());
    assert_no_temp_files(tmp.path());

    // Inject 6 consecutive distinct corruptions into oflo-config.json
    let corrupt_payloads: &[&[u8]] = &[
        br#"{"schemaVersion": 2, "broken": "#,
        b"\x00\x00\x00corrupt-binary-header\xff\xfe",
        b"not json at all",
        b"\xEF\xBB\xBF{truncated bom payload",
        b"[1, 2, 3",
        b"{\"role\": \"NotARealRole\"}",
    ];

    for (idx, payload) in corrupt_payloads.iter().enumerate() {
        fs::write(&cfg_path, payload).unwrap();

        let restored: OfloConfig = read_json_or_restore_backup(&cfg_path)
            .unwrap_or_else(|| panic!("iteration {idx}: expected restore from valid .bak"));

        // Preserves full user config faithfully
        assert_eq!(restored.config_version, 7);
        assert_eq!(restored.role, OfloRole::Host);
        assert_eq!(restored.machine_name, "gpu-workstation-01");
        assert_eq!(
            restored.connected_harnesses,
            vec!["claude-code".to_string(), "codex".to_string()]
        );
        assert_eq!(restored.ollama_models_dir, r"D:\models\ollama");
        assert_eq!(restored.routing.mode, RoutingMode::Aggressive);

        // Primary file on disk was atomically restored to valid JSON matching .bak
        let primary_on_disk = fs::read(&cfg_path).unwrap();
        let bak_on_disk = fs::read(&bak_path).unwrap();
        assert_eq!(
            primary_on_disk, bak_on_disk,
            "iteration {idx}: restored primary must match valid .bak"
        );
        assert!(is_valid_json_bytes(&primary_on_disk));

        // Quarantine count must never exceed 3
        let quarantined = count_matching_files(tmp.path(), |name| {
            name.starts_with("oflo-config.json.corrupt.")
        });
        let expected_cap = (idx + 1).min(3);
        assert_eq!(
            quarantined.len(),
            expected_cap,
            "iteration {idx}: expected {expected_cap} quarantine files, found {quarantined:?}"
        );
        assert_no_temp_files(tmp.path());
    }

    // Verify UTF-8 BOM-prefixed .bak also restores cleanly when primary is missing
    let bak_bytes = fs::read(&bak_path).unwrap();
    let mut bom_bak = vec![0xEF, 0xBB, 0xBF];
    bom_bak.extend_from_slice(&bak_bytes);
    fs::write(&bak_path, &bom_bak).unwrap();
    fs::remove_file(&cfg_path).unwrap();

    let restored_missing: OfloConfig =
        read_json_or_restore_backup(&cfg_path).expect("missing primary must restore BOM .bak");
    assert_eq!(restored_missing.machine_name, "gpu-workstation-01");
    assert_eq!(restored_missing.config_version, 7);
    assert!(cfg_path.is_file(), "primary must be recreated on restore");
    assert_no_temp_files(tmp.path());
}

// ============================================================================
// 3. CircuitBreaker: deterministic Closed -> Open -> HalfOpen (single probe) -> Closed/Open
// ============================================================================

#[test]
fn fault_injection_circuit_breaker_deterministic_transitions_and_single_probe_gate() {
    let base = Duration::from_secs(5);
    let max_cd = Duration::from_secs(40);
    let cb = Arc::new(CircuitBreaker::new(3, base, max_cd).with_jitter_ratio(0.0));
    let t0 = Instant::now();

    // Closed initially
    assert_eq!(
        cb.state(),
        CircuitState::Closed {
            consecutive_failures: 0
        }
    );
    assert!(!cb.is_open_at(t0));
    assert!(cb.allow_request_at(t0));

    // Failures 1 & 2 stay Closed
    cb.record_failure_at(t0);
    assert_eq!(
        cb.state(),
        CircuitState::Closed {
            consecutive_failures: 1
        }
    );
    cb.record_failure_at(t0);
    assert_eq!(
        cb.state(),
        CircuitState::Closed {
            consecutive_failures: 2
        }
    );
    assert!(cb.allow_request_at(t0));

    // Failure 3 trips Closed -> Open (cooldown = 5s)
    cb.record_failure_at(t0);
    assert_eq!(
        cb.state(),
        CircuitState::Open {
            opened_at: t0,
            cooldown: base,
        }
    );
    assert!(cb.is_open_at(t0));
    assert!(!cb.allow_request_at(t0));
    assert!(cb.is_open_at(t0 + Duration::from_millis(4999)));
    assert!(!cb.allow_request_at(t0 + Duration::from_millis(4999)));

    // After cooldown expires, concurrent callers race: EXACTLY ONE probe admitted!
    let t1 = t0 + base;
    let threads = 8usize;
    let barrier = Arc::new(Barrier::new(threads));
    let admitted = Arc::new(AtomicUsize::new(0));
    let rejected = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let cb_clone = Arc::clone(&cb);
        let b = Arc::clone(&barrier);
        let ok_cnt = Arc::clone(&admitted);
        let rej_cnt = Arc::clone(&rejected);
        handles.push(thread::spawn(move || {
            b.wait();
            if cb_clone.allow_request_at(t1) {
                ok_cnt.fetch_add(1, Ordering::SeqCst);
            } else {
                rej_cnt.fetch_add(1, Ordering::SeqCst);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(
        admitted.load(Ordering::SeqCst),
        1,
        "HalfOpen single-probe gate must admit exactly 1 caller"
    );
    assert_eq!(
        rejected.load(Ordering::SeqCst),
        threads - 1,
        "all other concurrent callers must fail fast while probe is in flight"
    );
    assert_eq!(
        cb.state(),
        CircuitState::HalfOpen {
            probe_in_flight: true
        }
    );
    assert!(cb.is_open_at(t1));
    assert!(!cb.allow_request_at(t1));

    // Probe failure transitions HalfOpen -> Open with doubled cooldown (10s)
    cb.record_failure_at(t1);
    let escalated = Duration::from_secs(10);
    assert_eq!(
        cb.state(),
        CircuitState::Open {
            opened_at: t1,
            cooldown: escalated,
        }
    );
    assert!(!cb.allow_request_at(t1 + Duration::from_secs(9)));

    // After escalated cooldown expires, single probe admitted and 2nd caller rejected
    let t2 = t1 + escalated;
    assert!(cb.allow_request_at(t2));
    assert!(!cb.allow_request_at(t2));
    assert_eq!(
        cb.state(),
        CircuitState::HalfOpen {
            probe_in_flight: true
        }
    );

    // Probe success transitions HalfOpen -> Closed and resets backoff
    cb.record_success();
    assert_eq!(
        cb.state(),
        CircuitState::Closed {
            consecutive_failures: 0
        }
    );
    assert!(!cb.is_open_at(t2));
    assert!(cb.allow_request_at(t2));
    assert!(cb.allow_request_at(t2));

    // Verify backoff was reset: 3 new failures re-open with base cooldown (5s), not 20s
    let t3 = t2 + Duration::from_secs(1);
    for _ in 0..3 {
        cb.record_failure_at(t3);
    }
    assert_eq!(
        cb.state(),
        CircuitState::Open {
            opened_at: t3,
            cooldown: base,
        }
    );
}

// ============================================================================
// 4. write_atomic_with_backup: validates target before .bak rotation + cleans temp files
// ============================================================================

#[test]
fn fault_injection_write_atomic_with_backup_preserves_good_bak_and_cleans_temps() {
    let tmp = TempDir::new().unwrap();
    let target = tmp.path().join("state.json");
    let bak = backup_path_for(&target);

    let v1 = br#"{"version":1,"owner":"alice"}"#;
    let v2 = br#"{"version":2,"owner":"alice"}"#;
    let v3 = br#"{"version":3,"owner":"alice"}"#;

    // Initial write: no existing file -> no .bak rotated
    let first = write_atomic_with_backup(&target, v1, is_valid_json_bytes).unwrap();
    assert!(first.is_none());
    assert_eq!(fs::read(&target).unwrap(), v1);
    assert!(!bak.exists());
    assert_no_temp_files(tmp.path());

    // Second write: existing valid v1 is rotated into .bak before replacing target with v2
    let second = write_atomic_with_backup(&target, v2, is_valid_json_bytes).unwrap();
    assert_eq!(second.as_deref(), Some(bak.as_path()));
    assert_eq!(fs::read(&target).unwrap(), v2);
    assert_eq!(fs::read(&bak).unwrap(), v1);
    assert_no_temp_files(tmp.path());

    // Corrupt primary on disk; subsequent atomic write MUST NOT overwrite good .bak with corrupt bytes
    fs::write(&target, br#"{"version":2, "corrupt": "#).unwrap();
    let third = write_atomic_with_backup(&target, v3, is_valid_json_bytes).unwrap();
    assert!(
        third.is_none(),
        "corrupt primary must fail validation and skip .bak rotation"
    );
    assert_eq!(
        fs::read(&bak).unwrap(),
        v1,
        "healthy .bak must never be overwritten with corrupt primary"
    );
    assert_eq!(fs::read(&target).unwrap(), v3);
    assert_no_temp_files(tmp.path());

    // Custom non-JSON binary validator obeys the exact same invariant
    let bin_target = tmp.path().join("blob.bin");
    let bin_bak = backup_path_for(&bin_target);
    let is_good_blob = |b: &[u8]| b.starts_with(b"GOOD");

    write_atomic_with_backup(&bin_target, b"GOOD-v1", is_good_blob).unwrap();
    write_atomic_with_backup(&bin_target, b"GOOD-v2", is_good_blob).unwrap();
    assert_eq!(fs::read(&bin_bak).unwrap(), b"GOOD-v1");

    fs::write(&bin_target, b"BAD!-corrupted-bytes").unwrap();
    let rotated = write_atomic_with_backup(&bin_target, b"GOOD-v3", is_good_blob).unwrap();
    assert!(rotated.is_none());
    assert_eq!(fs::read(&bin_bak).unwrap(), b"GOOD-v1");
    assert_eq!(fs::read(&bin_target).unwrap(), b"GOOD-v3");
    assert_no_temp_files(tmp.path());
}

// ============================================================================
// 5. Security Fail-Fast Boundary: LAN/Tailscale/Public IP + Quoted Destructive Git
// ============================================================================

#[tokio::test]
async fn fault_injection_security_boundary_rejects_tailscale_and_public_ips_fail_fast() {
    let ts_ip: IpAddr = "100.64.0.1".parse().unwrap();
    let ts_high: IpAddr = "100.127.255.254".parse().unwrap();
    let ts_v6_mapped: IpAddr = "::ffff:100.64.0.1".parse().unwrap();
    let pub_ip: IpAddr = "8.8.8.8".parse().unwrap();
    let pub_v6_mapped: IpAddr = "::ffff:8.8.8.8".parse().unwrap();
    let lan_ip: IpAddr = "192.168.1.42".parse().unwrap();
    let loopback: IpAddr = "127.0.0.1".parse().unwrap();

    // 5a. lan_policy predicates & validators reject Tailscale CGNAT and public IPs immediately
    assert!(lan_policy::is_tailscale_cgnat(ts_ip));
    assert!(lan_policy::is_tailscale_cgnat(ts_high));
    assert!(lan_policy::is_tailscale_cgnat(ts_v6_mapped));
    assert!(!lan_policy::is_tailscale_cgnat(pub_ip));
    assert!(!lan_policy::is_tailscale_cgnat(lan_ip));

    for forbidden in [ts_ip, ts_high, ts_v6_mapped, pub_ip, pub_v6_mapped] {
        assert!(
            !lan_policy::is_trusted_lan_or_loopback(forbidden),
            "{forbidden} must be rejected by is_trusted_lan_or_loopback"
        );
        assert!(
            !lan_policy::is_trusted_cluster_lan_ip(forbidden, LinkClass::WiredEthernet),
            "{forbidden} must be rejected even on WiredEthernet"
        );
        let resp = check_lan_boundary(forbidden)
            .expect_err("check_lan_boundary must reject forbidden IP");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    }

    assert!(lan_policy::is_trusted_lan_or_loopback(loopback));
    assert!(lan_policy::is_trusted_lan_or_loopback(lan_ip));
    assert!(check_lan_boundary(loopback).is_ok());
    assert!(check_lan_boundary(lan_ip).is_ok());

    for forbidden_str in ["100.64.0.1", "100.127.255.254", "8.8.8.8", "1.1.1.1"] {
        assert!(lan_policy::validate_manual_lan_ip(forbidden_str).is_err());
        assert!(lan_policy::validate_cluster_peer_ip(forbidden_str, false).is_err());
        assert!(lan_policy::validate_cluster_peer_ip(forbidden_str, true).is_err());
    }

    // 5b. LanPairingManager rejects Tailscale and public IPs with 403 ForbiddenIp without revoking PIN
    let tmp = TempDir::new().unwrap();
    let cfg_store = Arc::new(OfloConfigStore::new(
        tmp.path().join("state"),
        Some(tmp.path().to_path_buf()),
    ));
    let pairing = LanPairingManager::new(Arc::clone(&cfg_store));
    let session = pairing.start_pairing(11434, 11435);

    for forbidden in [ts_ip, pub_ip] {
        let claim = pairing.claim_pin(forbidden, &session.pin, "UntrustedPeer", 11434, 11435);
        assert_eq!(claim.outcome, PairClaimOutcome::ForbiddenIp);
        assert_eq!(claim.status_code, 403);
    }
    assert!(
        pairing.is_pairing_open(),
        "forbidden-IP rejections must not revoke active LAN pairing session"
    );

    // 5c. OfloControlClient fails fast with 403 and zero retries / zero network I/O
    let client = OfloControlClient::new(None);
    for forbidden_ip in ["100.64.0.1", "8.8.8.8"] {
        let started = Instant::now();
        let res = client.get_info(Some(forbidden_ip), Some(11435)).await;
        let elapsed = started.elapsed();
        assert!(!res.ok, "{forbidden_ip} must fail");
        assert_eq!(
            res.status_code, 403,
            "{forbidden_ip} must return 403 immediately"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "{forbidden_ip} must fail fast with zero retries/network I/O, took {elapsed:?}"
        );
    }
}

#[test]
fn fault_injection_destructive_or_force_git_rejects_quoted_bypasses_and_locks_cloud() {
    let destructive_cases = [
        r#"git push "--force""#,
        r#"git push origin "+main""#,
        r#"git reset "--hard""#,
        r#"git reset "--hard" HEAD~1"#,
        r#"git push '--force-with-lease'"#,
        r#"git push origin ":stale-branch""#,
        r#"git clean "-fd""#,
        r#"git branch "-D" feature"#,
        r#"git status && git push "--force""#,
        "echo ok\ngit reset \"--hard\"",
        "git status | git push origin \"+main\"",
    ];

    for cmd in destructive_cases {
        assert!(
            is_destructive_or_force_git(cmd),
            "expected destructive/force git guard to reject: {cmd}"
        );
    }

    let safe_cases = [
        "git status",
        "git diff --stat",
        "git push origin main",
        r#"git commit -m "document why --force and --hard are blocked""#,
        "git reset --soft HEAD~1",
    ];
    for cmd in safe_cases {
        assert!(
            !is_destructive_or_force_git(cmd),
            "expected safe git command to pass: {cmd}"
        );
    }

    // End-to-end routing boundary: quoted destructive git commands stay hard-locked to Cloud
    let profile = ModelCapabilityProfile::default_healthy_32k();
    let health = RuntimeHealth::default();
    let mut mode_checked = HashMap::new();
    for mode in [RoutingMode::Low, RoutingMode::Medium, RoutingMode::Aggressive] {
        let cfg = RoutingConfig::with_mode(mode);
        for cmd in [
            r#"git push "--force""#,
            r#"git push origin "+main""#,
            r#"git reset "--hard""#,
        ] {
            let ctx = ToolCallContext {
                tool_name: "run_command".into(),
                command: Some(cmd.into()),
                ..Default::default()
            };
            let decision = decide_route_v2(&cfg, &ctx, &profile, &health, None, None, None);
            assert_eq!(decision.target, RouteTarget::Cloud);
            assert_eq!(decision.hook_action, HookAction::Allow);
            assert_eq!(decision.tier, TaskTier::Hard);
            assert!(
                decision.explain.as_ref().is_some_and(|e| e.hard_safety_locked),
                "expected hard_safety_locked for `{cmd}` in {mode:?}"
            );
            *mode_checked.entry(mode).or_insert(0usize) += 1;
        }
    }
    assert_eq!(mode_checked.len(), 3);
}
