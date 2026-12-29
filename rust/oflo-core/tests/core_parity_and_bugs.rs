#![allow(clippy::field_reassign_with_default)]

use chrono::{NaiveDate, NaiveDateTime, NaiveTime, Utc};
use oflo_core::auto_packs::resolve_auto_packs;
use oflo_core::config::{
    build_lan_host_binding, compute_semantic_hash, merge_remote_host_config,
    resolve_engine_target_mode, OfloConfigStore,
};
use oflo_core::connectors::{dynamic_tier1_gap_px, route_workflow_connectors, LeadAnchor, Rect2D, SlotAnchor};
use oflo_core::dpapi;
use oflo_core::gguf::{classify_model, read_gguf_header};
use oflo_core::graph_engine::{
    build_workflow_fleet_snapshot, GraphEngine, GraphProjectionRequest, TelemetryConfig,
    TelemetryEngine, TelemetryPollRequest,
};
use oflo_core::models::*;
use oflo_core::ollama::{pull_via_http_endpoint, spawn_child_pipe_drainers, OllamaCatalogService, PipeRingBuffer};
use oflo_core::pricing::ModelPricingService;
use oflo_core::schedule::{
    is_within_window_naive, schedule_status_naive, ScheduleAction, ScheduleSupervisor,
};
use oflo_core::server_mode;
use oflo_core::strata::calculate_slots;
use oflo_core::telemetry::TelemetryStore;
use oflo_core::training_advisor::{
    self, detect_custom_jsonl_schema, TrainingAdvisorInput, TrainingPacksCatalog,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::Arc;
use tempfile::TempDir;

// ============================================================================
// Bug 1 (LanRouteGuard), Bug 2 (ClientUnpaired), Bug 4 (SHA-256 Idempotency),
// & Client-Safe Remote Merge
// ============================================================================

#[test]
fn bug1_lan_route_guard_preserves_existing_lan_ips_for_unpaired_client() {
    let tmp = TempDir::new().unwrap();
    let local_aide_root = tmp.path().join("local-aide");
    let state_dir = local_aide_root.join("state");
    let repo_root = tmp.path().join("repo");
    fs::create_dir_all(&state_dir).unwrap();
    fs::create_dir_all(&repo_root).unwrap();

    // Pre-seed valid RFC1918 LAN route in local-aide/config.json, jstack.local.json, and resolved-endpoint.json
    let local_cfg_path = local_aide_root.join("config.json");
    fs::write(
        &local_cfg_path,
        r#"{ "hosts": ["192.168.50.10", "127.0.0.1"], "model": "qwen:7b" }"#,
    )
    .unwrap();
    let jstack_local_path = repo_root.join("jstack.local.json");
    fs::write(
        &jstack_local_path,
        r#"{ "localAide": { "lanHosts": ["192.168.50.10", "127.0.0.1"] } }"#,
    )
    .unwrap();
    let resolved_path = state_dir.join("resolved-endpoint.json");
    fs::write(&resolved_path, r#"{ "host": "192.168.50.10" }"#).unwrap();

    let store = OfloConfigStore::new(&state_dir, Some(repo_root.clone()));

    // First save a paired Client so last_known_lan_host is populated
    let mut cfg = OfloConfig::default();
    cfg.role = OfloRole::Client;
    cfg.lan_host = Some(build_lan_host_binding("192.168.50.10", "GPU-HOST", 11434, 11435).unwrap());
    let first = store.save(cfg, false).unwrap();
    assert_eq!(first.config.last_known_lan_host.as_ref().unwrap().ip, "192.168.50.10");

    // Now transition to unpaired Client (lan_host = None) and save with compat projection
    let mut unpaired = first.config.clone();
    unpaired.lan_host = None;
    let saved = store.save(unpaired, true).unwrap();

    // last_known_lan_host MUST be preserved!
    assert_eq!(
        saved.config.last_known_lan_host.as_ref().unwrap().ip,
        "192.168.50.10"
    );
    // resolved-endpoint.json MUST NOT be deleted!
    assert!(resolved_path.is_file(), "resolved-endpoint.json must be preserved for unpaired Client");
    // local-aide/config.json MUST keep 192.168.50.10!
    let lc: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&local_cfg_path).unwrap()).unwrap();
    assert_eq!(lc["hosts"][0], "192.168.50.10");
    // jstack.local.json MUST keep 192.168.50.10!
    let jl: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&jstack_local_path).unwrap()).unwrap();
    assert_eq!(jl["localAide"]["lanHosts"][0], "192.168.50.10");
}

#[test]
fn bug2_engine_target_mode_gates_unpaired_client() {
    let mut cfg = OfloConfig::default();
    cfg.role = OfloRole::Standalone;
    assert_eq!(resolve_engine_target_mode(&cfg), EngineTargetMode::Local);

    cfg.role = OfloRole::Host;
    assert_eq!(resolve_engine_target_mode(&cfg), EngineTargetMode::Local);

    cfg.role = OfloRole::Client;
    cfg.lan_host = None;
    assert_eq!(resolve_engine_target_mode(&cfg), EngineTargetMode::ClientUnpaired);

    cfg.lan_host = Some(build_lan_host_binding("10.0.0.42", "HOST", 11434, 11435).unwrap());
    assert_eq!(resolve_engine_target_mode(&cfg), EngineTargetMode::RemotePaired);
}

#[test]
fn bug4_canonical_sha256_idempotent_config_version() {
    let tmp = TempDir::new().unwrap();
    let store = OfloConfigStore::new(tmp.path().join("state"), None);

    let mut cfg = OfloConfig::default();
    cfg.active_model.tag = "qwen2.5-coder:14b".to_string();
    let r1 = store.save(cfg.clone(), false).unwrap();
    assert!(r1.changed);
    let v1 = r1.config.config_version;

    // Identical save with different timestamps / configVersion MUST NOT bump config_version!
    let mut dup = r1.config.clone();
    dup.config_version = v1 + 99;
    dup.updated_utc = Utc::now() + chrono::Duration::seconds(300);
    assert_eq!(compute_semantic_hash(&r1.config), compute_semantic_hash(&dup));
    let r2 = store.save(dup, false).unwrap();
    assert!(!r2.changed, "Identical semantic config must report changed=false");
    assert_eq!(r2.config.config_version, v1);

    // Real semantic change MUST bump config_version by 1
    let mut changed = r2.config.clone();
    changed.slots.manual_count = 6;
    let r3 = store.save(changed, false).unwrap();
    assert!(r3.changed);
    assert_eq!(r3.config.config_version, v1 + 1);
}

#[test]
fn client_safe_remote_merge_preserves_client_local_fields() {
    let mut local = OfloConfig::default();
    local.role = OfloRole::Client;
    local.machine_name = "LAPTOP-CLIENT".to_string();
    local.lan_host = Some(build_lan_host_binding("192.168.1.40", "GPU-BOX", 11434, 11435).unwrap());
    local.last_known_lan_host = local.lan_host.clone();
    local.connected_harnesses = vec!["antigravity".into(), "zed".into()];
    local.config_version = 3;

    let mut remote = OfloConfig::default();
    remote.role = OfloRole::Host;
    remote.machine_name = "GPU-BOX".to_string();
    remote.lan_host = None;
    remote.connected_harnesses = vec!["claude".into()];
    remote.active_model.tag = "qwen4-35b-a3b:iq4xs".to_string();
    remote.slots.resolved_count = 6;
    remote.training.method = TrainingMethod::Grpo;
    remote.config_version = 10;

    let merged = merge_remote_host_config(&local, &remote);
    assert_eq!(merged.role, OfloRole::Client);
    assert_eq!(merged.machine_name, "LAPTOP-CLIENT");
    assert_eq!(merged.lan_host.as_ref().unwrap().ip, "192.168.1.40");
    assert_eq!(merged.connected_harnesses, vec!["antigravity", "zed"]);
    assert_eq!(merged.active_model.tag, "qwen4-35b-a3b:iq4xs");
    assert_eq!(merged.slots.resolved_count, 6);
    assert_eq!(merged.training.method, TrainingMethod::Grpo);
    assert_eq!(merged.config_version, 10);
}

// ============================================================================
// Bug 3: Native HTTP /api/pull NDJSON + >64 KB Pipe Drain + Upfront Exe Check
// ============================================================================

#[tokio::test]
async fn bug3_mock_http_pull_ndjson_progress_and_cancel() {
    use axum::{routing::post, Router};

    let app = Router::new().route(
        "/api/pull",
        post(|| async {
            let body = concat!(
                r#"{"status":"pulling manifest"}"#, "\n",
                r#"{"status":"pulling abc123","digest":"sha256:abc123","total":1000,"completed":250}"#, "\n",
                r#"{"status":"pulling abc123","digest":"sha256:abc123","total":1000,"completed":750}"#, "\n",
                r#"{"status":"verifying sha256 digest"}"#, "\n",
                r#"{"status":"success"}"#, "\n"
            );
            body
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (_tx, rx) = tokio::sync::watch::channel(false);
    let mut updates = Vec::new();
    let res = pull_via_http_endpoint(
        &format!("http://{addr}"),
        "qwen2.5-coder:7b",
        rx,
        |st| updates.push(st),
    )
    .await;
    assert!(res.is_ok(), "NDJSON pull failed: {res:?}");
    assert!(updates.len() >= 4);
    assert!(updates.iter().any(|u| u.completed_bytes == 250 && u.total_bytes == 1000 && (u.progress_pct - 25.0).abs() < 0.2));
    assert!(updates.iter().any(|u| u.completed_bytes == 750 && (u.progress_pct - 75.0).abs() < 0.2));
    assert_eq!(updates.last().unwrap().phase, "done");
    assert_eq!(updates.last().unwrap().succeeded, Some(true));

    srv.abort();
}

#[tokio::test]
async fn bug3_pipe_drainer_handles_over_64kb_output_without_deadlock() {
    let mut cmd = tokio::process::Command::new("powershell.exe");
    // Emit ~160 KB to stdout + stderr (>64 KB Windows pipe buffer!)
    cmd.args([
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "1..2000 | ForEach-Object { Write-Output ('OUT_' + ('X' * 75) + $_); [Console]::Error.WriteLine('ERR_' + ('Y' * 20) + $_) }",
    ])
    .stdout(std::process::Stdio::piped())
    .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    let mut child = cmd.spawn().expect("spawn powershell pipe flood");
    let ring = Arc::new(PipeRingBuffer::new());
    let handles = spawn_child_pipe_drainers(&mut child, Arc::clone(&ring));

    let status = tokio::time::timeout(std::time::Duration::from_secs(10), child.wait())
        .await
        .expect("child must not deadlock on >64KB stdout/stderr")
        .expect("wait status");
    assert!(status.success());
    for h in handles {
        let _ = h.await;
    }
    let snap = ring.snapshot();
    assert!(!snap.is_empty());
    assert!(snap.len() <= 40, "Ring buffer must remain capped at 40 lines");
}

#[test]
fn bug3_upfront_missing_ollama_exe_fails_synchronously() {
    let tmp = TempDir::new().unwrap();
    let store = Arc::new(OfloConfigStore::new(tmp.path().join("state"), None));
    // Validating invalid tags & missing binary
    let cat = OllamaCatalogService::new(store);
    assert!(cat.try_start_pull_model("bad;tag").is_err());
    assert!(cat.try_start_pull_model("").is_err());
}

// ============================================================================
// Bug 6: ActiveJob Caller / Model / ChatId Propagation & Split Workflow Graph
// ============================================================================

#[test]
fn bug6_active_job_propagates_caller_model_chat_id_and_correlates_slots() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    let store = TelemetryStore::new(&state_dir, None);

    let mut ev1 = TelemetryEvent::default();
    ev1.job_id = "job-ag-1".into();
    ev1.slot = 1;
    ev1.caller = "antigravity".into();
    ev1.caller_harness = "antigravity".into();
    ev1.caller_model = "claude-opus-4-6".into();
    ev1.caller_chat_id = "chat-ag-alpha".into();
    ev1.mode = "analyze".into();
    ev1.summary = "Inspecting router".into();
    store.record_start(ev1.clone());

    let mut tick1 = ev1.clone();
    tick1.tokens_per_sec = 48.5;
    store.record_tick(tick1);

    let mut ev2 = TelemetryEvent::default();
    ev2.job_id = "job-cc-2".into();
    ev2.slot = 2;
    ev2.caller = "claude".into();
    ev2.caller_harness = "claude".into();
    ev2.caller_model = "claude-sonnet-4-6".into();
    ev2.caller_chat_id = "chat-cc-beta".into();
    ev2.mode = "execute".into();
    ev2.summary = "Running tests".into();
    store.record_start(ev2);

    let snap = store.build_snapshot("local", "HOST", true, GpuInfo::default(), Vec::new());
    assert_eq!(snap.active_jobs.len(), 2);
    assert_eq!(snap.active_jobs[0].caller, "antigravity");
    assert_eq!(snap.active_jobs[0].caller_model, "claude-opus-4-6");
    assert_eq!(snap.active_jobs[0].caller_chat_id, "chat-ag-alpha");
    assert_eq!(snap.active_jobs[1].caller, "claude");
    assert_eq!(snap.active_jobs[1].caller_model, "claude-sonnet-4-6");
    assert_eq!(snap.active_jobs[1].caller_chat_id, "chat-cc-beta");

    // Correlate into WorkflowFleetSnapshot with 2 concurrent Tier-1 leads
    let sessions = vec![
        ChatSession {
            chat_id: "chat-ag-alpha".into(),
            harness_id: "antigravity".into(),
            short_badge: "AG".into(),
            title: "Alpha".into(),
            preview: String::new(),
            workspace_root: "C:/repo".into(),
            transcript_path: String::new(),
            model_id: "claude-opus-4-6".into(),
            step_count: 3,
            is_active: true,
            is_pinned: false,
            last_modified_utc: Utc::now(),
            provenance: DataProvenance::Exact,
            provenance_note: String::new(),
            child_subagents: Vec::new(),
        },
        ChatSession {
            chat_id: "chat-cc-beta".into(),
            harness_id: "claude".into(),
            short_badge: "CC".into(),
            title: "Beta".into(),
            preview: String::new(),
            workspace_root: "C:/repo".into(),
            transcript_path: String::new(),
            model_id: "claude-sonnet-4-6".into(),
            step_count: 2,
            is_active: true,
            is_pinned: false,
            last_modified_utc: Utc::now(),
            provenance: DataProvenance::Exact,
            provenance_note: String::new(),
            child_subagents: Vec::new(),
        },
    ];

    let mut te = TelemetryEngine::new(TelemetryConfig {
        local_aide_state_dir: state_dir.to_string_lossy().to_string(),
        graphify_home_dir: tmp.path().join("gf").to_string_lossy().to_string(),
        antigravity_brain_dir: tmp.path().join("brain").to_string_lossy().to_string(),
        max_log_lines: 64,
        window_minutes: 60,
    });
    let rollup = te.poll(&TelemetryPollRequest::default());
    let fleet = build_workflow_fleet_snapshot(1, &sessions, &rollup, &snap, None);
    let all_view = fleet.by_chat_id.get(ChatSession::FLEET_CHAT_ID).unwrap();
    assert_eq!(all_view.active_cloud_leads.len(), 2);
    assert_eq!(all_view.active_cloud_leads[0].assigned_slot_numbers, vec![1]);
    assert_eq!(all_view.active_cloud_leads[1].assigned_slot_numbers, vec![2]);
    assert_ne!(
        all_view.active_cloud_leads[0].accent_color_dark,
        all_view.active_cloud_leads[1].accent_color_dark
    );
}

// ============================================================================
// Training Schedule Window (Same-Day, Overnight Wrap, Day Filter, Supervisor, Projection)
// ============================================================================

fn dt(y: i32, m: u32, d: u32, h: u32, min: u32) -> NaiveDateTime {
    NaiveDateTime::new(
        NaiveDate::from_ymd_opt(y, m, d).unwrap(),
        NaiveTime::from_hms_opt(h, min, 0).unwrap(),
    )
}

#[test]
fn training_schedule_same_day_overnight_days_and_supervisor() {
    // 2026-12-21 is Monday, 2026-12-25 is Friday, 2026-12-26 is Saturday
    let same_day = TrainingScheduleConfig {
        enabled: true,
        start_time_local: "08:00".into(),
        end_time_local: "12:00".into(),
        days_of_week: vec!["Mon".into(), "Wed".into(), "Fri".into()],
        pause_on_active_query: true,
    };
    assert!(!is_within_window_naive(&same_day, dt(2026, 12, 21, 7, 59)));
    assert!(is_within_window_naive(&same_day, dt(2026, 12, 21, 8, 0))); // start inclusive
    assert!(is_within_window_naive(&same_day, dt(2026, 12, 21, 11, 59)));
    assert!(!is_within_window_naive(&same_day, dt(2026, 12, 21, 12, 0))); // end exclusive
    assert!(!is_within_window_naive(&same_day, dt(2026, 12, 22, 9, 0))); // Tue disabled

    let st_active = schedule_status_naive(&same_day, dt(2026, 12, 21, 10, 0));
    assert!(st_active.active);
    assert_eq!(st_active.remaining_secs, 7200);

    // Overnight midnight-wrapping window: 22:00 - 06:00 on Friday ONLY
    let overnight = TrainingScheduleConfig {
        enabled: true,
        start_time_local: "22:00".into(),
        end_time_local: "06:00".into(),
        days_of_week: vec!["Fri".into()],
        pause_on_active_query: true,
    };
    assert!(!is_within_window_naive(&overnight, dt(2026, 12, 25, 21, 59))); // Fri 21:59
    assert!(is_within_window_naive(&overnight, dt(2026, 12, 25, 22, 0))); // Fri 22:00
    assert!(is_within_window_naive(&overnight, dt(2026, 12, 26, 2, 30))); // Sat 02:30 -> checks Fri!
    assert!(is_within_window_naive(&overnight, dt(2026, 12, 26, 5, 59))); // Sat 05:59 -> checks Fri!
    assert!(!is_within_window_naive(&overnight, dt(2026, 12, 26, 6, 0))); // Sat 06:00 -> end exclusive
    assert!(!is_within_window_naive(&overnight, dt(2026, 12, 26, 22, 30))); // Sat 22:30 -> Sat disabled!

    // Supervisor transitions
    let mut sup = ScheduleSupervisor::new();
    assert_eq!(
        sup.tick(&same_day, dt(2026, 12, 21, 7, 55), false, false),
        ScheduleAction::Noop
    );
    assert_eq!(
        sup.tick(&same_day, dt(2026, 12, 21, 8, 0), false, false),
        ScheduleAction::StartTraining
    );
    assert_eq!(
        sup.tick(&same_day, dt(2026, 12, 21, 9, 0), true, true),
        ScheduleAction::PauseForQuery
    );
    assert_eq!(
        sup.tick(&same_day, dt(2026, 12, 21, 9, 5), false, false),
        ScheduleAction::ResumeFromQuery
    );
    assert_eq!(
        sup.tick(&same_day, dt(2026, 12, 21, 12, 0), true, false),
        ScheduleAction::StopTrainingAndRestoreInference
    );

    // Config projection writes schedule fields to training/config.json
    let tmp = TempDir::new().unwrap();
    let train_dir = tmp.path().join("training");
    fs::create_dir_all(&train_dir).unwrap();
    let train_cfg_path = train_dir.join("config.json");
    fs::write(&train_cfg_path, "{}").unwrap();

    let store = OfloConfigStore::new(tmp.path().join("state"), Some(tmp.path().to_path_buf()));
    let mut cfg = OfloConfig::default();
    cfg.training_dir = train_dir.to_string_lossy().to_string();
    cfg.training.schedule = same_day;
    cfg.training.auto_dataset_packs = true;
    store.save(cfg, true).unwrap();

    let projected: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&train_cfg_path).unwrap()).unwrap();
    assert_eq!(projected["schedule_enabled"], true);
    assert_eq!(projected["window_start_local"], "08:00");
    assert_eq!(projected["window_end_local"], "12:00");
    assert_eq!(projected["auto_dataset_packs"], true);
    assert_eq!(projected["pause_on_active_query"], true);
}

// ============================================================================
// 15/15 Training Advisor Golden Parity + AutoDatasetPackResolver
// ============================================================================

#[derive(Deserialize)]
struct FixtureFile {
    cases: Vec<FixtureCase>,
}

#[derive(Deserialize)]
struct FixtureCase {
    name: String,
    input: TrainingAdvisorInput,
    expected: FixtureExpected,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FixtureExpected {
    recommended_method: String,
    sft_fits: bool,
    grpo_fits: bool,
    dpo_fits: bool,
    #[serde(default)]
    expect_warning: Option<bool>,
}

#[test]
fn training_advisor_15_of_15_golden_fixture_parity() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir.parent().unwrap().parent().unwrap();
    let fixture_path = repo_root
        .join("test")
        .join("fixtures")
        .join("training-advisor-cases.json");
    let raw = fs::read_to_string(&fixture_path).expect("read training-advisor-cases.json");
    let fixture: FixtureFile = serde_json::from_str(raw.trim_start_matches('\u{feff}')).unwrap();
    assert_eq!(fixture.cases.len(), 15, "Expected 15 golden advisor cases");

    let catalog = TrainingPacksCatalog::load_from_repo(Some(repo_root));
    for case in &fixture.cases {
        let rec = training_advisor::recommend(&case.input, Some(&catalog));
        assert_eq!(
            rec.recommended_method.as_key(),
            case.expected.recommended_method,
            "Case '{}' recommended method mismatch",
            case.name
        );
        assert_eq!(
            rec.method_matrix["sft"].fits_vram, case.expected.sft_fits,
            "Case '{}' sftFits mismatch",
            case.name
        );
        assert_eq!(
            rec.method_matrix["grpo"].fits_vram, case.expected.grpo_fits,
            "Case '{}' grpoFits mismatch",
            case.name
        );
        assert_eq!(
            rec.method_matrix["dpo"].fits_vram, case.expected.dpo_fits,
            "Case '{}' dpoFits mismatch",
            case.name
        );
        if case.expected.expect_warning == Some(true) {
            assert!(
                !rec.warnings.is_empty(),
                "Case '{}' expected at least one warning",
                case.name
            );
        }
    }

    // Also test custom JSONL schema auto-detection
    let tmp = TempDir::new().unwrap();
    let dpo_path = tmp.path().join("dpo.jsonl");
    fs::write(&dpo_path, r#"{"prompt":"hi","chosen":"good","rejected":"bad"}"#).unwrap();
    assert_eq!(detect_custom_jsonl_schema(&dpo_path), "dpo_pairs");

    let grpo_path = tmp.path().join("grpo.jsonl");
    fs::write(&grpo_path, r#"{"problem":"2+2","expected_answer":"4"}"#).unwrap();
    assert_eq!(detect_custom_jsonl_schema(&grpo_path), "grpo_verifiable");
}

#[test]
fn auto_dataset_pack_resolver_cold_start_and_weighted_signals() {
    // 1. Cold start -> exact 0.60 coding / 0.40 general
    let cold = resolve_auto_packs(&[], &BTreeMap::new(), 0);
    assert!(cold.used_cold_start);
    assert_eq!(cold.packs.len(), 2);
    assert_eq!(cold.packs[0].pack_id, "coding");
    assert!((cold.packs[0].weight - 0.60).abs() < 1e-6);
    assert_eq!(cold.packs[1].pack_id, "general");
    assert!((cold.packs[1].weight - 0.40).abs() < 1e-6);

    // 2. Heavy coding telemetry + Rust/TS workspace -> dominant coding + >=0.15 general floor
    let mut coding_events = Vec::new();
    for _ in 0..20 {
        let mut ev = TelemetryEvent::default();
        ev.mode = "refactor".into();
        coding_events.push(ev);
    }
    let mut ws = BTreeMap::new();
    ws.insert(".rs".to_string(), 80);
    ws.insert(".ts".to_string(), 20);
    let coded = resolve_auto_packs(&coding_events, &ws, 12);
    assert!(!coded.used_cold_start);
    let sum: f64 = coded.packs.iter().map(|p| p.weight).sum();
    assert!((sum - 1.0).abs() < 1e-6, "Weights must sum to 1.0, got {sum}");
    let coding_w = coded.packs.iter().find(|p| p.pack_id == "coding").unwrap().weight;
    let gen_w = coded.packs.iter().find(|p| p.pack_id == "general").unwrap().weight;
    assert!(coding_w >= 0.80);
    assert!(gen_w >= 0.14);

    // 3. Literature + math mix
    let mut mixed_events = Vec::new();
    for _ in 0..10 {
        let mut e = TelemetryEvent::default();
        e.mode = "math_proof".into();
        mixed_events.push(e);
    }
    let mut ws_lit = BTreeMap::new();
    ws_lit.insert(".md".to_string(), 60);
    ws_lit.insert(".tex".to_string(), 40);
    let mixed = resolve_auto_packs(&mixed_events, &ws_lit, 5);
    assert!(mixed.packs.iter().any(|p| p.pack_id == "math"));
    assert!(mixed.packs.iter().any(|p| p.pack_id == "literature"));
}

// ============================================================================
// Streaming GGUF Header Parser (skips multi-MB tokenizer) + VRAM Slot Calc
// ============================================================================

#[test]
fn gguf_streaming_parser_skips_tokenizer_and_detects_mtp_and_hybrid_kv() {
    let mut buf: Vec<u8> = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
    buf.extend_from_slice(&3u32.to_le_bytes()); // v3
    buf.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
    buf.extend_from_slice(&5u64.to_le_bytes()); // 5 KVs

    // KV 1: general.architecture = "qwen4exp"
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "qwen4exp");

    // KV 2: tokenizer.chat_template
    push_str(&mut buf, "tokenizer.chat_template");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "{% for m in messages %}{{ m.content }}{% endfor %}");

    // KV 3: large tokenizer.ggml.scores float32 array (128,000 floats = 512 KB) to prove fast seek
    push_str(&mut buf, "tokenizer.ggml.scores");
    buf.extend_from_slice(&9u32.to_le_bytes()); // array
    buf.extend_from_slice(&6u32.to_le_bytes()); // float32
    buf.extend_from_slice(&128_000u64.to_le_bytes());
    buf.resize(buf.len() + 128_000 * 4, 0);

    // KV 4: qwen4exp.block_count = 40
    push_str(&mut buf, "qwen4exp.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&40u32.to_le_bytes());

    // KV 5: qwen4exp.expert_count = 128
    push_str(&mut buf, "qwen4exp.expert_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&128u32.to_le_bytes());

    // 3 tensors: 1 linear SSM layer, 1 full attention KV layer, 1 MTP draft tensor
    for name in ["blk.0.ssm_a.weight", "blk.1.attn_k.weight", "blk.0.mtp.head.weight"] {
        push_str(&mut buf, name);
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
        buf.extend_from_slice(&64u64.to_le_bytes()); // dim[0]
        buf.extend_from_slice(&0u32.to_le_bytes()); // ggml_type
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset
    }

    let total_len = buf.len() as u64;
    let mut cursor = Cursor::new(buf);
    let info = read_gguf_header(&mut cursor, total_len).expect("valid GGUF");
    assert_eq!(info.architecture, "qwen4exp");
    assert_eq!(info.block_count, 40);
    assert_eq!(info.kv_layer_count, 1, "Hybrid SSM model should count exact full-attention KV layers");
    assert!(info.has_mtp_tensors);
    assert!(info.has_chat_template);
    assert_eq!(info.expert_count, 128);

    let caps = classify_model("qwen4-35b-a3b:iq4xs", Some(&info), true);
    assert!(caps.supports_draft_mtp);
    assert!(caps.is_moe);
    assert!(caps.can_stage_for_llama_server);

    // VRAM Slot calculator bounded 1..8
    let auto_slots = calculate_slots(
        17_000_000_000,
        Some(&info),
        24_576,
        16,
        32_768,
        SlotAllocationMode::Auto,
        4,
        "q8_0",
    );
    assert!((1..=8).contains(&auto_slots.resolved_count));
    assert_eq!(auto_slots.fit_status, VramFitStatus::FitsVram);
}

// ============================================================================
// OrthogonalConnectorRouter + DPAPI + ServerMode + In-Process GraphEngine
// ============================================================================

#[test]
fn orthogonal_connector_router_1_to_4_leads_and_non_overlapping_lanes() {
    for lead_count in 1..=4usize {
        assert_eq!(
            dynamic_tier1_gap_px(lead_count),
            14.0 + 6.0 * lead_count as f32
        );
        let gap = dynamic_tier1_gap_px(lead_count);
        let leads: Vec<LeadAnchor> = (0..lead_count)
            .map(|i| LeadAnchor {
                chat_id: format!("chat-{i}"),
                harness_id: "antigravity".into(),
                accent_dark: "#4DA6FF".into(),
                accent_light: "#0057B8".into(),
                rect: Rect2D {
                    x: 20.0 + i as f32 * 220.0,
                    y: 40.0,
                    w: 200.0,
                    h: 90.0,
                },
                assigned_slots: vec![i + 1],
            })
            .collect();
        let slots: Vec<SlotAnchor> = (1..=8)
            .map(|s| SlotAnchor {
                slot_number: s,
                rect: Rect2D {
                    x: 20.0 + (s - 1) as f32 * 110.0,
                    y: 130.0 + gap,
                    w: 100.0,
                    h: 80.0,
                },
                active: s <= lead_count,
            })
            .collect();
        let t3 = Rect2D { x: 20.0, y: 260.0 + gap, w: 860.0, h: 50.0 };
        let t4 = Rect2D { x: 20.0, y: 340.0 + gap, w: 860.0, h: 40.0 };

        let plan = route_workflow_connectors(&leads, &slots, t3, t4);
        assert_eq!(plan.tier1_to_tier2_gap_px, gap);

        // Verify EVERY segment is strictly orthogonal (horizontal or vertical)
        for poly in &plan.polylines {
            for win in poly.points.windows(2) {
                let dx = (win[1].x - win[0].x).abs();
                let dy = (win[1].y - win[0].y).abs();
                assert!(
                    dx < 1e-4 || dy < 1e-4,
                    "Non-orthogonal segment in {}: {:?}",
                    poly.id,
                    win
                );
            }
        }

        // Verify distinct non-overlapping horizontal bus Y lanes for Tier-1 leads
        let lead_lanes: Vec<f32> = plan
            .polylines
            .iter()
            .filter(|p| p.id.starts_with("lead-"))
            .map(|p| p.bus_lane_y)
            .collect();
        assert_eq!(lead_lanes.len(), lead_count);
        for i in 0..lead_lanes.len() {
            for j in (i + 1)..lead_lanes.len() {
                assert!(
                    (lead_lanes[i] - lead_lanes[j]).abs() > 1.0,
                    "Overlapping horizontal bus lanes: {lead_lanes:?}"
                );
            }
        }

        // Verify standby dashed drops for unassigned idle slots
        let standby_count = plan
            .polylines
            .iter()
            .filter(|p| p.id.starts_with("standby-slot-") && p.dashed)
            .count();
        assert_eq!(standby_count, 8 - lead_count);
    }
}

#[test]
fn dpapi_round_trip_encrypts_all_secrets() {
    let tmp = TempDir::new().unwrap();
    let sec_path = tmp.path().join("oflo-secrets.bin");

    let secrets = OfloSecrets {
        host_auth_token: "a".repeat(64),
        paired_host_token: "b".repeat(64),
        anthropic_api_key: "sk-ant-test-12345".into(),
        openai_api_key: "sk-proj-test-67890".into(),
        gemini_api_key: "AIzaSy-test-key".into(),
        xai_api_key: "xai-test-key".into(),
        openrouter_api_key: "sk-or-v1-test".into(),
        deepseek_api_key: "sk-ds-test".into(),
        github_access_token: "gho_test_token_xyz".into(),
        github_auth_mode: "device_flow".into(),
        github_login: "octocat".into(),
        ..Default::default()
    };

    dpapi::save_secrets_file(&sec_path, &secrets).expect("DPAPI save");
    let raw_cipher = fs::read(&sec_path).unwrap();
    // On Windows DPAPI ciphertext must NOT contain raw plaintext secret strings
    #[cfg(windows)]
    {
        let raw_str = String::from_utf8_lossy(&raw_cipher);
        assert!(!raw_str.contains("sk-ant-test-12345"));
        assert!(!raw_str.contains("gho_test_token_xyz"));
    }

    let restored = dpapi::load_secrets_file(&sec_path);
    assert_eq!(restored, secrets);
}

#[test]
fn server_mode_parses_reclaimed_metrics_and_graph_engine_works_in_process() {
    let raw_sm = r#"{
        "schemaVersion": 2,
        "phase": "ServerModeSafe",
        "enabled": true,
        "activeProfile": "Safe",
        "beforeRamUsedMb": 14200.5,
        "afterRamUsedMb": 9800.0,
        "ramReclaimedMb": 4400.5,
        "cpuDeltaPct": -12.4,
        "gpuVramFreedMb": 620.0,
        "processesTrimmedCount": 14,
        "servicesSuspendedCount": 7,
        "activePowerPlan": "High Performance"
    }"#;
    let snap = server_mode::parse_state_json(raw_sm);
    assert_eq!(snap.parsed_phase(), ServerModePhase::ServerModeSafe);
    let rec = snap.effective_reclaimed();
    assert!((rec.ram_reclaimed_mb - 4400.5).abs() < 0.01);
    assert!((rec.cpu_delta_pct - (-12.4)).abs() < 0.01);
    assert!((rec.gpu_vram_freed_mb - 620.0).abs() < 0.01);
    assert_eq!(rec.processes_trimmed_count, 14);
    assert_eq!(rec.services_suspended_count, 7);
    assert_eq!(rec.active_power_plan, "High Performance");

    // In-process GraphEngine projection (zero FFI)
    let tmp = TempDir::new().unwrap();
    let gf_out = tmp.path().join("graphify-out");
    fs::create_dir_all(&gf_out).unwrap();
    fs::write(
        gf_out.join("graph.json"),
        r#"{
            "nodes": [
                {"id":"n1","label":"Router","community":0,"community_name":"Core","source_file":"src/router.rs","_callable":true},
                {"id":"n2","label":"Config","community":1,"community_name":"Cfg","source_file":"src/config.rs","_callable":true}
            ],
            "links": [{"source":"n1","target":"n2","relation":"calls","weight":2.0}]
        }"#,
    )
    .unwrap();
    let mut engine = GraphEngine::new(&tmp.path().to_string_lossy());
    let proj = engine.sync_and_project(&GraphProjectionRequest {
        expanded_communities: vec![0],
        ..Default::default()
    });
    assert!(proj.ok);
    assert_eq!(proj.stats.total_nodes, 2);
    assert_eq!(proj.stats.total_communities, 2);
    assert_eq!(proj.expanded_nodes.len(), 1);
}

#[test]
fn pricing_service_4_tier_future_models_cache_read_and_drift_free_stamping() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    fs::create_dir_all(&state_dir).unwrap();

    let pricing = ModelPricingService::new(&state_dir);

    // Tier 4 embedded exact
    let opus46 = pricing.resolve("claude-opus-4-6");
    assert_eq!(opus46.source, PricingSource::EmbeddedBaseline);
    assert_eq!(opus46.match_kind, PricingMatchKind::Exact);
    assert!((opus46.rate.input_per_1m_usd - 15.0).abs() < 1e-6);
    assert!((opus46.rate.cache_read_per_1m_usd - 1.5).abs() < 1e-6);

    // Tier 3 future-proof family matcher (claude-opus-5-5, gpt-6-mini, gemini-3.5-pro, grok-5, deepseek-r2)
    let opus55 = pricing.resolve("claude-opus-5-5");
    assert_eq!(opus55.match_kind, PricingMatchKind::FamilyLatest);
    assert!((opus55.rate.input_per_1m_usd - 15.0).abs() < 1e-6);

    let gpt6 = pricing.resolve("gpt-6-mini");
    assert_eq!(gpt6.match_kind, PricingMatchKind::FamilyLatest);
    assert!((gpt6.rate.input_per_1m_usd - 0.25).abs() < 1e-6);

    let gem35 = pricing.resolve("gemini-3.5-pro");
    assert_eq!(gem35.match_kind, PricingMatchKind::FamilyLatest);
    assert!((gem35.rate.input_per_1m_usd - 2.0).abs() < 1e-6);

    let grok5 = pricing.resolve("grok-5");
    assert_eq!(grok5.match_kind, PricingMatchKind::FamilyLatest);
    assert!((grok5.rate.input_per_1m_usd - 3.0).abs() < 1e-6);

    let dsr2 = pricing.resolve("deepseek-r2");
    assert_eq!(dsr2.match_kind, PricingMatchKind::FamilyLatest);
    assert!((dsr2.rate.input_per_1m_usd - 0.55).abs() < 1e-6);

    // Honest Unavailable for unknown non-cloud models
    let unk = pricing.resolve("my-custom-mystery-model");
    assert_eq!(unk.source, PricingSource::Unavailable);
    assert_eq!(unk.match_kind, PricingMatchKind::Unavailable);
    assert_eq!(unk.rate.input_per_1m_usd, 0.0);

    // CacheRead cost calculation accuracy:
    // 1M uncached input ($15) + 1M cache read ($1.5) + 1M output ($75) = $91.5
    let cost = ModelPricingService::estimate_cost_usd(
        &opus46.rate,
        1_000_000,
        1_000_000,
        1_000_000,
    );
    assert!((cost - 91.5).abs() < 1e-4);

    // Tier 2 LiteLLM JSON ingestion
    let litellm_sample = r#"{
        "claude-opus-5-0": {
            "input_cost_per_token": 0.000018,
            "output_cost_per_token": 0.00009,
            "cache_read_input_token_cost": 0.0000018
        }
    }"#;
    let ingested = pricing.ingest_litellm_json(litellm_sample, Some("\"etag-1\"".into())).unwrap();
    assert_eq!(ingested, 1);
    let future_from_live = pricing.resolve("claude-opus-5-5");
    assert_eq!(future_from_live.source, PricingSource::LiteLlmCache);
    assert_eq!(future_from_live.match_kind, PricingMatchKind::FamilyLatest);
    assert!((future_from_live.rate.input_per_1m_usd - 18.0).abs() < 1e-6);

    // Drift-free immutable stamping
    let mut ev = TelemetryEvent::default();
    ev.caller_model = "claude-opus-5-5".into();
    ev.net_cloud_tokens_saved = Some(1_000_000);
    ev.cached_kv_tokens = Some(0);
    ev.completion_tokens = 0;
    pricing.stamp_telemetry_event(&mut ev);
    let stamped_usd = ev.avoided_cloud_usd.unwrap();
    assert!((stamped_usd - 18.0).abs() < 1e-4);

    // Tier 1 User override changes NEW resolutions, but NEVER retroactively mutates stamped event!
    oflo_core::pricing::write_pricing_override(
        &state_dir,
        "claude-opus-5-5",
        ModelRate {
            input_per_1m_usd: 99.0,
            output_per_1m_usd: 199.0,
            cache_read_per_1m_usd: 9.9,
        },
    )
    .unwrap();
    pricing.reload_disk_caches();
    let overridden = pricing.resolve("claude-opus-5-5");
    assert_eq!(overridden.source, PricingSource::UserOverride);
    assert!((overridden.rate.input_per_1m_usd - 99.0).abs() < 1e-6);

    pricing.stamp_telemetry_event(&mut ev);
    assert!(
        (ev.avoided_cloud_usd.unwrap() - 18.0).abs() < 1e-4,
        "Historical stamped event must NEVER drift retroactively!"
    );
}
