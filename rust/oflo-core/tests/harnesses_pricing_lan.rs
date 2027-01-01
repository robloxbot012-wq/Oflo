#![allow(clippy::field_reassign_with_default)]

use chrono::Utc;
use oflo_core::config::OfloConfigStore;
use oflo_core::connectors::contrast_ratio;
use oflo_core::discovery::discover_environment;
use oflo_core::github::{parse_github_payloads, DeviceFlowPollOutcome, GitHubAuthService};
use oflo_core::harnesses::{
    embedded_registry, strip_json_comments_and_trailing_commas, EnvPathOverrides,
    HarnessRegistryService,
};
use oflo_core::cluster::supervisor::{start_cluster_daemon, ClusterSupervisorState};
use oflo_core::lan_discovery::try_parse_beacon_datagram;
use oflo_core::lan_pairing::{LanPairingManager, PairClaimOutcome};
use oflo_core::lan_policy::{self, check_lan_boundary};
use oflo_core::models::*;
use oflo_core::pricing::ModelPricingService;
use oflo_core::server_mode::ServerModeController;
use oflo_core::sessions::SessionUsageScanner;
use oflo_core::telemetry::TelemetryStore;
use oflo_core::usage::aggregate_dashboard;
use oflo_core::OfloControlClient;
use rusqlite::Connection;
use std::fs;
use std::net::{IpAddr, Ipv4Addr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tempfile::TempDir;

// ============================================================================
// 14 Native Harnesses: Schema v2, WCAG >= 4.5:1 Contrast, Idempotent
// Connect / Verify / Disconnect + Backup + ConnectedHarnesses Sync
// ============================================================================

#[test]
fn harnesses_v2_all_14_declared_and_wcag_aa_contrast_verified() {
    let reg = embedded_registry();
    assert_eq!(reg.schema_version, 2);
    let expected_ids = [
        "antigravity",
        "cursor",
        "claude",
        "codex",
        "vscode",
        "windsurf",
        "cline",
        "opencode",
        "roocode",
        "continue",
        "aider",
        "zed",
        "gemini-cli",
        "kilocode",
    ];
    assert_eq!(reg.harnesses.len(), 14);
    for id in expected_ids {
        let h = reg
            .harnesses
            .iter()
            .find(|x| x.id == id)
            .unwrap_or_else(|| panic!("Missing harness '{id}' in harnesses.json v2"));
        assert_eq!(h.short_badge.len(), 2, "shortBadge for {id} must be 2 chars");
        assert!(!h.config_targets.is_empty(), "{id} must declare configTargets");
        assert!(!h.session_sources.is_empty(), "{id} must declare sessionSources");
        assert!(!h.usage_sources.is_empty(), "{id} must declare usageSources");

        let dark_ratio = contrast_ratio(&h.accent_color_dark, "#101012")
            .unwrap_or_else(|| panic!("Invalid dark hex for {id}"));
        assert!(
            dark_ratio >= 4.5,
            "Harness {id} dark color {} contrast {:.2}:1 on #101012 < 4.5:1",
            h.accent_color_dark,
            dark_ratio
        );
        let light_ratio = contrast_ratio(&h.accent_color_light, "#FFFFFF")
            .unwrap_or_else(|| panic!("Invalid light hex for {id}"));
        assert!(
            light_ratio >= 4.5,
            "Harness {id} light color {} contrast {:.2}:1 on #FFFFFF < 4.5:1",
            h.accent_color_light,
            light_ratio
        );
    }

    // Verify Zed declares BOTH threads.db paths
    let zed = reg.harnesses.iter().find(|h| h.id == "zed").unwrap();
    assert!(zed
        .session_sources
        .iter()
        .any(|s| s.path.contains("Zed/threads/threads.db")));
    assert!(zed
        .session_sources
        .iter()
        .any(|s| s.path.contains("Zed/db/0-stable/threads.db")));
}

#[test]
fn harnesses_all_14_idempotent_connect_verify_disconnect_preserving_user_config() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    let env_paths = EnvPathOverrides::isolated(tmp.path());
    let home = env_paths.user_profile.clone().unwrap();
    let app = env_paths.app_data.clone().unwrap();

    // Seed pre-existing user files (including JSONC comments + trailing commas for VS Code & Zed,
    // TOML user settings for Codex, YAML user settings for Continue & Aider)
    fs::create_dir_all(app.join("Code").join("User")).unwrap();
    fs::write(
        app.join("Code").join("User").join("mcp.json"),
        "// user comment\n{\n  \"servers\": {\n    \"user-server\": { \"command\": \"echo\", },\n  },\n}\n",
    )
    .unwrap();

    fs::create_dir_all(app.join("Zed")).unwrap();
    fs::write(
        app.join("Zed").join("settings.json"),
        "/* Zed comment */\n{ \"theme\": \"One Dark\", \"context_servers\": {}, }\n",
    )
    .unwrap();

    fs::create_dir_all(home.join(".codex")).unwrap();
    fs::write(
        home.join(".codex").join("config.toml"),
        "# keep comment\nmodel = \"gpt-5-codex\"\n",
    )
    .unwrap();

    fs::create_dir_all(home.join(".continue")).unwrap();
    fs::write(
        home.join(".continue").join("config.yaml"),
        "name: My Config\nmodels:\n  - name: User Model\n    provider: openai\n",
    )
    .unwrap();

    fs::write(home.join(".aider.conf.yml"), "dark-mode: true\n").unwrap();

    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let svc = HarnessRegistryService::new(Arc::clone(&store)).with_env_overrides(env_paths);

    let reg = svc.load_registry();
    for h in &reg.harnesses {
        let c1 = svc.connect_harness(&h.id);
        assert!(c1.ok, "Connect {} failed: {}", h.id, c1.message);

        let v1 = svc.verify_harness(&h.id);
        assert!(v1.ok, "Verify {} after connect failed: {}", h.id, v1.message);

        // Second connect is idempotent (no duplicate backup / no error)
        let c2 = svc.connect_harness(&h.id);
        assert!(c2.ok, "Idempotent reconnect {} failed: {}", h.id, c2.message);
        assert!(c2.backup_path.is_none(), "Idempotent reconnect {} should not create redundant backup", h.id);
    }

    // Config connected_harnesses must now contain all 14 harnesses!
    let cfg = store.load();
    assert_eq!(cfg.connected_harnesses.len(), 14);

    // Universal snippet check
    let snip = svc.build_universal_snippet(Some(&cfg));
    assert!(snip.openai_base_url.contains("/v1"));
    assert!(snip.mcp_json.contains("mcpServers"));

    // Disconnect all 14 and ensure unrelated user keys survived
    for h in &reg.harnesses {
        let d1 = svc.disconnect_harness(&h.id);
        assert!(d1.ok, "Disconnect {} failed: {}", h.id, d1.message);
        let v2 = svc.verify_harness(&h.id);
        assert!(!v2.ok, "Verify {} after disconnect should be false", h.id);
    }

    let vscode_after = fs::read_to_string(app.join("Code").join("User").join("mcp.json")).unwrap();
    assert!(vscode_after.contains("user-server"), "VS Code user-server must survive disconnect");
    let codex_after = fs::read_to_string(home.join(".codex").join("config.toml")).unwrap();
    assert!(codex_after.contains("gpt-5-codex"), "Codex model setting must survive disconnect");
    let zed_after = fs::read_to_string(app.join("Zed").join("settings.json")).unwrap();
    assert!(zed_after.contains("One Dark"), "Zed theme setting must survive disconnect");
    let aider_after = fs::read_to_string(home.join(".aider.conf.yml")).unwrap();
    assert!(aider_after.contains("dark-mode: true"), "Aider dark-mode must survive disconnect");
    let cont_after = fs::read_to_string(home.join(".continue").join("config.yaml")).unwrap();
    assert!(cont_after.contains("User Model"), "Continue User Model must survive disconnect");

    // JSONC stripper check
    let stripped = strip_json_comments_and_trailing_commas(
        "{\"url\":\"http://a//b\", /* c */ \"arr\":[1,2,],}",
    );
    let parsed: serde_json::Value = serde_json::from_str(&stripped).unwrap();
    assert_eq!(parsed["url"], "http://a//b");
}

#[test]
fn antigravity_connect_writes_official_gemini_config_mcp_and_legacy_path() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    let env_paths = EnvPathOverrides::isolated(tmp.path());
    let home = env_paths.user_profile.clone().unwrap();

    fs::create_dir_all(home.join(".gemini").join("antigravity")).unwrap();
    fs::create_dir_all(home.join(".gemini").join("config")).unwrap();

    let store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let svc = HarnessRegistryService::new(Arc::clone(&store)).with_env_overrides(env_paths);

    let connected = svc.connect_harness("antigravity");
    assert!(connected.ok, "connect antigravity: {}", connected.message);

    let official = home.join(".gemini").join("config").join("mcp_config.json");
    let legacy = home.join(".gemini").join("antigravity").join("mcp_config.json");
    assert!(official.is_file(), "must write ~/.gemini/config/mcp_config.json");
    assert!(legacy.is_file(), "must also write legacy antigravity mcp_config.json");

    let official_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&official).unwrap()).unwrap();
    let entry = &official_json["mcpServers"]["local-aide"];
    assert!(entry.get("command").is_some(), "stdio command required");
    assert_eq!(entry["timeoutSeconds"], 180);
    assert_eq!(entry["tools"]["local_analyze"]["eager"], true);
    assert_eq!(entry["env"]["LOCAL_AIDE_PLATFORM"], "antigravity");

    let verified = svc.verify_harness("antigravity");
    assert!(verified.ok, "verify after connect: {}", verified.message);

    let scanned = svc.scan_harnesses();
    let ag = scanned.iter().find(|h| h.id == "antigravity").unwrap();
    assert!(ag.resolved_config_path.replace('\\', "/").ends_with(".gemini/config/mcp_config.json"));

    let disconnected = svc.disconnect_harness("antigravity");
    assert!(disconnected.ok, "disconnect: {}", disconnected.message);
    let official_after: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&official).unwrap()).unwrap();
    assert!(
        official_after
            .get("mcpServers")
            .and_then(|v| v.get("local-aide"))
            .is_none()
    );
}

// ============================================================================
// 14-Harness Session/Usage Scanner (SQLite WAL Snapshot, Zed Multi-Path,
// Honest Windsurf Metadata, Bug 5 Coalesced Sync) + UsageAggregator
// ============================================================================

#[test]
fn sessions_scanner_sqlite_zed_multipath_windsurf_honesty_and_bug5_coalesce() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();
    let env_paths = EnvPathOverrides::isolated(tmp.path());
    let home = env_paths.user_profile.as_ref().unwrap();
    let local_app = env_paths.local_app_data.as_ref().unwrap();
    let app = env_paths.app_data.as_ref().unwrap();

    // 1. Seed Zed BOTH paths (threads/threads.db AND db/0-stable/threads.db) in WAL mode!
    for rel in ["Zed/threads/threads.db", "Zed/db/0-stable/threads.db"] {
        let db_path = local_app.join(rel);
        fs::create_dir_all(db_path.parent().unwrap()).unwrap();
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE threads (id TEXT PRIMARY KEY, summary TEXT, updated_at TEXT);
             INSERT INTO threads VALUES ('t-' || hex(randomblob(4)), 'Refactor core', '2026-12-22T10:00:00Z');",
        )
        .unwrap();
    }

    // 2. Seed Windsurf encrypted Cascade .pb file
    let ws_cascade = home.join(".codeium").join("windsurf").join("cascade");
    fs::create_dir_all(&ws_cascade).unwrap();
    fs::write(ws_cascade.join("sess-enc-1.pb"), vec![0u8; 4096]).unwrap();

    // 3. Seed Claude Code JSONL
    let claude_proj = home.join(".claude").join("projects").join("jstack");
    fs::create_dir_all(&claude_proj).unwrap();
    fs::write(
        claude_proj.join("s1.jsonl"),
        r#"{"sessionId":"cc-1","cwd":"C:\\repo\\JStack","timestamp":"2026-12-22T10:30:00Z","message":{"model":"claude-opus-4-6","usage":{"input_tokens":10000,"cache_read_input_tokens":50000,"output_tokens":2000}}}"#,
    )
    .unwrap();

    // 4. Seed Cline tasks
    let cline_task = app
        .join("Code")
        .join("User")
        .join("globalStorage")
        .join("saoudrizwan.claude-dev")
        .join("tasks")
        .join("task-99");
    fs::create_dir_all(&cline_task).unwrap();
    fs::write(
        cline_task.join("ui_messages.json"),
        r#"[{"ts":1766400000000,"say":"task","text":"Build Rust CLI"},{"ts":1766400001000,"say":"api_req_started","text":"{\"tokensIn\":4000,\"tokensOut\":1000,\"cacheReads\":2000,\"cost\":0.05,\"model\":\"claude-sonnet-4-6\"}"}]"#,
    )
    .unwrap();

    // 5. Seed local-aide telemetry.jsonl
    let pricing = Arc::new(ModelPricingService::new(&state_dir));
    let store = TelemetryStore::new(&state_dir, Some(Arc::clone(&pricing)));
    let mut local_ev = TelemetryEvent::default();
    local_ev.ts = Utc::now().to_rfc3339();
    local_ev.job_id = "loc-1".into();
    local_ev.caller_harness = "claude".into();
    local_ev.caller_model = "claude-opus-4-6".into();
    local_ev.model = "qwen4-35b-a3b:iq4xs".into();
    local_ev.net_cloud_tokens_saved = Some(100_000);
    local_ev.completion_tokens = 1000;
    store.record_finish(local_ev, true);

    let scanner = SessionUsageScanner::new(&state_dir, Arc::clone(&pricing), None)
        .with_env_overrides(env_paths.clone());
    let (snap, runs) = scanner.refresh_coalesced(false);
    assert_eq!(runs, 1);

    // Zed found BOTH DB threads!
    let zed_sessions: Vec<_> = snap.sessions.iter().filter(|s| s.harness_id == "zed").collect();
    assert_eq!(zed_sessions.len(), 2, "Zed scanner must read both threads.db locations");

    // Windsurf reports honest Unavailable metadata, ZERO fabricated usage records
    let ws_sessions: Vec<_> = snap.sessions.iter().filter(|s| s.harness_id == "windsurf").collect();
    assert_eq!(ws_sessions.len(), 1);
    assert_eq!(ws_sessions[0].provenance, DataProvenance::Unavailable);
    assert!(snap.usage_records.iter().all(|r| r.harness_id != "windsurf"));

    // Claude, Cline, and local-aide all produced canonical UsageRecords keyed by String harness_id!
    assert!(snap.usage_records.iter().any(|r| r.harness_id == "claude"));
    assert!(snap.usage_records.iter().any(|r| r.harness_id == "cline"));
    assert!(snap.usage_records.iter().any(|r| r.harness_id == "local-aide"));

    // UsageAggregator aggregates open harness_id strings cleanly
    let dash = aggregate_dashboard(
        &snap.usage_records,
        &["claude".into(), "cline".into(), "zed".into(), "windsurf".into()],
        None,
        snap.warnings.clone(),
        snap.scan_duration_ms,
        Utc::now(),
    );
    let all = &dash.by_window[&TimeWindow::AllTime];
    assert!(all.estimated_cloud_savings_usd > 1.0, "Delegated savings from stamped local-aide event must be counted");
    assert!(all.harness_summaries.iter().any(|h| h.harness_id == "cline" && h.totals.total_tokens() == 7000));
    assert!(all.harness_summaries.iter().any(|h| h.harness_id == "windsurf" && h.provenance == DataProvenance::Unavailable));

    // Bug 5: Coalesced force_refresh never drops a click during in-flight scan!
    scanner.mark_in_flight_for_test(true);
    let (_, queued_runs) = scanner.refresh_coalesced(true);
    assert_eq!(queued_runs, 0);
    let (pending_ref, pending_force) = scanner.mark_in_flight_for_test(false);
    assert!(pending_ref && pending_force, "force_refresh during in-flight scan MUST be queued, never dropped");

    // Environment auto-discovery works cleanly
    let cfg_store = Arc::new(OfloConfigStore::new(&state_dir, None));
    let report = discover_environment(cfg_store, Some(env_paths));
    assert_eq!(report.harnesses.len(), 14);
    assert!(!report.items.is_empty());
}

// ============================================================================
// LAN Policy, Pairing, Tailscale 100.64.0.1 -> 403, Live Axum :11435 Server,
// Watchdog 3-Strike Failover & Stale Lock Reaper
// ============================================================================

#[tokio::test]
async fn lan_policy_pairing_tailscale_403_and_live_axum_server() {
    // 1. Strict RFC1918 + Tailscale CGNAT rejection
    let ts_ip: IpAddr = "100.64.0.1".parse().unwrap();
    let ts_hi: IpAddr = "100.127.255.254".parse().unwrap();
    let pub_ip: IpAddr = "8.8.8.8".parse().unwrap();
    let lan_ip: IpAddr = "192.168.1.25".parse().unwrap();
    assert!(lan_policy::is_tailscale_cgnat(ts_ip));
    assert!(lan_policy::is_tailscale_cgnat(ts_hi));
    assert!(!lan_policy::is_trusted_lan_or_loopback(ts_ip));
    assert!(!lan_policy::is_trusted_lan_or_loopback(pub_ip));
    assert!(lan_policy::is_trusted_lan_or_loopback(lan_ip));
    assert!(check_lan_boundary(ts_ip).is_err());

    // Beacon parser rejects Tailscale sender AND Tailscale payload IP
    let pkt = serde_json::to_vec(&LanBeaconPacket {
        proto: "oflo-lan-v1".into(),
        host_name: "GPU".into(),
        lan_ip: "192.168.1.25".into(),
        router_port: 11434,
        monitor_port: 11435,
        gpu_name: "RTX 4090".into(),
        vram_total_mb: 24576,
        active_model: "qwen:14b".into(),
        slots: 4,
        pairing_open: true,
    })
    .unwrap();
    assert!(try_parse_beacon_datagram(&pkt, ts_ip, Utc::now(), false).is_none());
    assert!(try_parse_beacon_datagram(&pkt, lan_ip, Utc::now(), false).is_some());

    // OfloControlClient rejects Tailscale 100.64.0.1 with 403 before touching network
    let client = OfloControlClient::new(None);
    let ts_res = client.get_info(Some("100.64.0.1"), Some(11435)).await;
    assert!(!ts_res.ok);
    assert_eq!(ts_res.status_code, 403);

    // 2. Pairing Manager unit checks: Tailscale 403, wrong PIN 5x revocation, rate limit 429
    let tmp = TempDir::new().unwrap();
    let cfg_store = Arc::new(OfloConfigStore::new(
        tmp.path().join("state"),
        Some(tmp.path().to_path_buf()),
    ));
    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&cfg_store)));
    let started = pairing.start_pairing(11434, 11435);
    assert_eq!(started.pin.len(), 6);

    let ts_claim = pairing.claim_pin(ts_ip, &started.pin, "BadClient", 11434, 11435);
    assert_eq!(ts_claim.outcome, PairClaimOutcome::ForbiddenIp);
    assert_eq!(ts_claim.status_code, 403);

    // 5 wrong attempts from two RFC1918 IPs revoke the active PIN globally
    for i in 0..4 {
        let ip: IpAddr = format!("192.168.1.{}", 50 + i).parse().unwrap();
        let bad = pairing.claim_pin(ip, "000000", "Guess", 11434, 11435);
        assert_eq!(bad.outcome, PairClaimOutcome::InvalidPin);
    }
    let fifth = pairing.claim_pin("192.168.1.99".parse().unwrap(), "000000", "Guess", 11434, 11435);
    assert_eq!(fifth.outcome, PairClaimOutcome::PinRevoked);
    assert!(!pairing.is_pairing_open());

    // Rate limit per-IP: 6th attempt within 60s returns 429 + Retry-After
    let _ = pairing.start_pairing(11434, 11435);
    let spam_ip: IpAddr = "10.0.0.77".parse().unwrap();
    for _ in 0..5 {
        let _ = pairing.claim_pin(spam_ip, "999999", "Spam", 11434, 11435);
    }
    let rl = pairing.claim_pin(spam_ip, "999999", "Spam", 11434, 11435);
    assert_eq!(rl.outcome, PairClaimOutcome::RateLimited);
    assert_eq!(rl.status_code, 429);
    assert!(rl.retry_after_seconds.unwrap_or(0) >= 1);

    // 3. Live authoritative :11438 Control Plane server end-to-end test via OfloControlClient!
    let sm = Arc::new(ServerModeController::new(None, Some(tmp.path().join("sm_state"))));
    let srv_state = Arc::new(ClusterSupervisorState::new(
        Arc::clone(&cfg_store),
        Arc::clone(&pairing),
        sm,
    ));

    let (bound, shutdown_tx, srv_handle) =
        start_cluster_daemon(Arc::clone(&srv_state), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .expect("bind axum server");
    let port = bound.port();

    let info = client.get_info(Some("127.0.0.1"), Some(port)).await;
    assert!(info.ok, "GET /oflo/info failed: {}", info.error);
    assert_eq!(info.data.unwrap().app, "Oflo");

    // Start pairing on host and claim via OfloControlClient into a separate Client store
    let pair_pin = pairing.start_pairing(11434, port).pin;
    let client_tmp = TempDir::new().unwrap();
    let client_store = Arc::new(OfloConfigStore::new(
        client_tmp.path().join("state"),
        Some(client_tmp.path().to_path_buf()),
    ));
    let authed_client = OfloControlClient::new(Some(Arc::clone(&client_store)));
    let claimed = authed_client
        .claim_pair("127.0.0.1", &pair_pin, Some("ClientLaptop"), port, true)
        .await;
    assert!(claimed.ok, "POST /pair/claim failed: {}", claimed.error);
    assert!(claimed.data.unwrap().token.len() >= 64);

    // Single-use burn: claiming same PIN again MUST fail
    let replay = authed_client
        .claim_pair("127.0.0.1", &pair_pin, Some("Replay"), port, false)
        .await;
    assert!(!replay.ok);
    assert_eq!(replay.status_code, 401);

    // Authenticated GET /oflo/config & POST /oflo/training/config
    let remote_cfg = authed_client.get_config(None, None, None).await;
    assert!(remote_cfg.ok);
    let mut tr = remote_cfg.data.unwrap().training;
    tr.schedule.enabled = true;
    tr.schedule.start_time_local = "08:00".into();
    tr.schedule.end_time_local = "12:00".into();
    let tr_saved = authed_client.apply_training_config(&tr, None, None, None).await;
    assert!(tr_saved.ok);

    // Authoritative :11438 must expose pair status + client unpair (claim advertises this port).
    let token = client_store.load_secrets().paired_host_token.clone();
    let pair_status = authed_client
        .check_pair_status("127.0.0.1", port, Some(token.as_str()), false)
        .await;
    assert!(
        pair_status.ok,
        "GET /oflo/pair/status failed: {}",
        pair_status.error
    );
    assert!(pair_status.data.unwrap().paired);
    let unpaired = authed_client
        .notify_unpair(
            "127.0.0.1",
            port,
            Some(token.as_str()),
            Some("ClientLaptop"),
            None,
            false,
        )
        .await;
    assert!(
        unpaired.ok,
        "POST /oflo/pair/unpair failed: {}",
        unpaired.error
    );
    assert!(pairing.get_paired_clients().is_empty());
    let local_unpaired = client_store.unpair_client(false).unwrap();
    assert!(local_unpaired.lan_host.is_none());
    assert_eq!(
        local_unpaired
            .last_known_lan_host
            .as_ref()
            .map(|h| h.ip.as_str()),
        Some("127.0.0.1")
    );
    assert!(client_store
        .load_secrets()
        .paired_host_token
        .trim()
        .is_empty());

    let _ = shutdown_tx.send(());
    let _ = srv_handle.await;
}

// ============================================================================
// GitHub RFC 8628 Device Flow Mock + GraphQL/REST Payload Parser
// ============================================================================

#[tokio::test]
async fn github_device_flow_mock_and_payload_parser() {
    use axum::{routing::{get, post}, Json, Router};
    let poll_calls = Arc::new(AtomicUsize::new(0));
    let poll_calls_clone = Arc::clone(&poll_calls);

    let app = Router::new()
        .route(
            "/login/device/code",
            post(|| async {
                Json(serde_json::json!({
                    "device_code": "dev-code-123",
                    "user_code": "ABCD-1234",
                    "verification_uri": "https://github.com/login/device",
                    "expires_in": 900,
                    "interval": 5
                }))
            }),
        )
        .route(
            "/login/oauth/access_token",
            post(move || {
                let c = poll_calls_clone.fetch_add(1, Ordering::SeqCst);
                async move {
                    if c == 0 {
                        Json(serde_json::json!({ "error": "authorization_pending" }))
                    } else {
                        Json(serde_json::json!({ "access_token": "gho_mock_device_tok" }))
                    }
                }
            }),
        )
        .route(
            "/user",
            get(|| async { Json(serde_json::json!({ "login": "oflo-dev" })) }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp = TempDir::new().unwrap();
    let store = Arc::new(OfloConfigStore::new(tmp.path().join("state"), None));
    let base = format!("http://{addr}");
    let auth = GitHubAuthService::new(Arc::clone(&store))
        .with_endpoints(&base, &base)
        .with_client_id("Iv1.testclientid");

    let start = auth.start_device_flow().await.expect("start device flow");
    assert_eq!(start.user_code, "ABCD-1234");
    assert_eq!(auth.poll_device_flow(&start.device_code).await, DeviceFlowPollOutcome::Pending);
    let authed = auth.poll_device_flow(&start.device_code).await;
    assert_eq!(
        authed,
        DeviceFlowPollOutcome::Authorized {
            access_token: "gho_mock_device_tok".into(),
            login: "oflo-dev".into(),
        }
    );
    assert_eq!(store.load_secrets().github_login, "oflo-dev");

    auth.sign_out().unwrap();
    assert!(store.load_secrets().github_access_token.is_empty());

    // GraphQL + REST payload parser
    let gql = r#"{
        "data": {
            "viewer": {
                "login": "oflo-dev",
                "contributionsCollection": {
                    "totalCommitContributions": 42,
                    "contributionCalendar": {
                        "weeks": [{"contributionDays": [{"date": "2026-12-22", "contributionCount": 7}]}]
                    },
                    "commitContributionsByRepository": [{
                        "repository": {"nameWithOwner": "oflo/jstack", "pushedAt": "2026-12-22T10:00:00Z"},
                        "contributions": {"nodes": [{"commitCount": 5, "occurredAt": "2026-12-22T09:00:00Z"}]}
                    }]
                },
                "pullRequests": {
                    "nodes": [{"number": 12, "title": "Rust Rewrite", "state": "MERGED", "createdAt": "2026-12-22T08:00:00Z", "mergedAt": "2026-12-22T09:30:00Z", "url": "https://github.com/oflo/jstack/pull/12", "repository": {"nameWithOwner": "oflo/jstack"}}]
                }
            }
        }
    }"#;
    let events = r#"[{"type":"PushEvent","repo":{"name":"oflo/jstack"},"created_at":"2026-12-22T10:00:00Z","payload":{"ref":"refs/heads/main","size":2,"commits":[{"message":"feat: rust core"}]}}]"#;
    let parsed = parse_github_payloads(gql, events, Utc::now()).unwrap();
    assert_eq!(parsed.account_login, "oflo-dev");
    assert_eq!(parsed.total_year_contributions, 7);
    assert_eq!(parsed.recent_prs.len(), 1);
    assert_eq!(parsed.recent_pushes.len(), 1);

    srv.abort();
}
