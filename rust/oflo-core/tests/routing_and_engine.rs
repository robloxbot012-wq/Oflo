#![allow(clippy::field_reassign_with_default)]

use axum::http::{HeaderMap, HeaderValue};
use axum::{routing::get, Json, Router};
use chrono::{Duration, Utc};
use oflo_core::config::{
    build_lan_host_binding, compute_semantic_hash, merge_remote_host_config, OfloConfigStore,
};
use oflo_core::engine::{
    build_engine_plan_with_options, health_probe_host, probe_http_health,
    restore_engine_config_backup, run_doctor, run_doctor_with_options,
    switch_engine_atomic_with_starter, wait_for_health_or_exit, write_engine_config_with_backup,
    DoctorStatus, EnginePlanOptions, EngineStackStartResult,
};
use oflo_core::cluster::supervisor::{start_cluster_daemon, ClusterSupervisorState};
use oflo_core::gguf_catalog::GgufCatalogService;
use oflo_core::lan_pairing::LanPairingManager;
use oflo_core::lan_policy::check_strict_oflo_auth;
use oflo_core::models::*;
use oflo_core::routing::{
    classify_task_prompt, classify_tool_call, decide_route, decide_route_for_tier,
    has_hard_reasoning_keywords, is_high_risk_path, EscalationTracker, HookAction, RouteTarget,
    RuntimeHealth, TaskTier, ToolCallContext,
};
use oflo_core::server_mode::ServerModeController;
use oflo_core::OfloControlClient;
use serde_json::json;
use std::fs;
use std::net::{IpAddr, Ipv4Addr};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tempfile::TempDir;

fn build_synthetic_gguf_v3(with_mtp: bool) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    buf.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
    buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
    let tensors: Vec<&str> = if with_mtp {
        vec!["blk.0.ssm_a.weight", "blk.1.attn_k.weight", "blk.0.mtp.head.weight"]
    } else {
        vec!["blk.0.attn_k.weight", "blk.1.attn_k.weight"]
    };
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&5u64.to_le_bytes()); // 5 KVs

    // KV 1: general.architecture
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "qwen4exp");

    // KV 2: general.file_type = 15 (Q4_K_M)
    push_str(&mut buf, "general.file_type");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&15u32.to_le_bytes());

    // KV 3: tokenizer.chat_template
    push_str(&mut buf, "tokenizer.chat_template");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "{% for m in messages %}{{ m.content }}{% endfor %}");

    // KV 4: qwen4exp.block_count = 32
    push_str(&mut buf, "qwen4exp.block_count");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&32u32.to_le_bytes());

    // KV 5: qwen4exp.context_length = 65536
    push_str(&mut buf, "qwen4exp.context_length");
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&65536u32.to_le_bytes());

    for name in tensors {
        push_str(&mut buf, name);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
    }
    buf
}

#[allow(dead_code)]
fn seed_mock_ollama_store(models_dir: &Path, name: &str, tag: &str, with_mtp: bool) -> String {
    let manifest_dir = models_dir
        .join("manifests")
        .join("registry.ollama.ai")
        .join("library")
        .join(name);
    let blobs_dir = models_dir.join("blobs");
    fs::create_dir_all(&manifest_dir).unwrap();
    fs::create_dir_all(&blobs_dir).unwrap();

    let gguf_bytes = build_synthetic_gguf_v3(with_mtp);
    let model_digest = "sha256:1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff";
    let cfg_digest = "sha256:aaaabbbbccccddddeeeeffff1111222233334444555566667777888899990000";

    fs::write(blobs_dir.join(model_digest.replace(':', "-")), &gguf_bytes).unwrap();
    fs::write(
        blobs_dir.join(cfg_digest.replace(':', "-")),
        r#"{"model_family":"qwen4exp","model_type":"14B","file_type":"Q4_K_M"}"#,
    )
    .unwrap();

    let manifest = json!({
        "schemaVersion": 2,
        "config": {
            "mediaType": "application/vnd.docker.container.image.v1+json",
            "digest": cfg_digest,
            "size": 64
        },
        "layers": [
            {
                "mediaType": "application/vnd.ollama.image.model",
                "digest": model_digest,
                "size": gguf_bytes.len()
            }
        ]
    });
    fs::write(
        manifest_dir.join(tag),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .unwrap();

    format!("{name}:{tag}")
}

// ============================================================================
// 1. Complete 3-Mode × 5-Tier Routing Matrix + Legacy Config Deserialization
// ============================================================================

#[test]
fn routing_matrix_all_3_modes_x_all_5_tiers() {
    let health = RuntimeHealth::default();
    let generic_ctx = ToolCallContext {
        tool_name: "write_file".into(),
        file_path: Some("src/helper.rs".into()),
        file_lines: Some(120),
        affected_files: 1,
        ..Default::default()
    };

    let expected: &[(RoutingMode, TaskTier, RouteTarget)] = &[
        // Low (Cloud-First)
        (RoutingMode::Low, TaskTier::Trivial, RouteTarget::LocalZeroLlm),
        (RoutingMode::Low, TaskTier::Easy, RouteTarget::LocalGpu),
        (RoutingMode::Low, TaskTier::Routine, RouteTarget::Cloud),
        (RoutingMode::Low, TaskTier::Complex, RouteTarget::Cloud),
        (RoutingMode::Low, TaskTier::Hard, RouteTarget::Cloud),
        // Medium (Recommended Default)
        (RoutingMode::Medium, TaskTier::Trivial, RouteTarget::LocalZeroLlm),
        (RoutingMode::Medium, TaskTier::Easy, RouteTarget::LocalGpu),
        (RoutingMode::Medium, TaskTier::Routine, RouteTarget::LocalGpu),
        (RoutingMode::Medium, TaskTier::Complex, RouteTarget::Cloud),
        (RoutingMode::Medium, TaskTier::Hard, RouteTarget::Cloud),
        // Aggressive (Max Offload)
        (RoutingMode::Aggressive, TaskTier::Trivial, RouteTarget::LocalZeroLlm),
        (RoutingMode::Aggressive, TaskTier::Easy, RouteTarget::LocalGpu),
        (RoutingMode::Aggressive, TaskTier::Routine, RouteTarget::LocalGpu),
        (RoutingMode::Aggressive, TaskTier::Complex, RouteTarget::LocalGpu),
        (RoutingMode::Aggressive, TaskTier::Hard, RouteTarget::Cloud),
    ];

    for &(mode, tier, want_target) in expected {
        let cfg = RoutingConfig::with_mode(mode);
        let dec = decide_route_for_tier(&cfg, tier, &generic_ctx, &health, None);
        assert_eq!(
            dec.target, want_target,
            "Mismatch for mode={mode:?}, tier={tier:?}: got {:?}",
            dec
        );
        assert_eq!(dec.mode, mode);
        assert_eq!(dec.tier, tier);
        assert!(!dec.escalated);
        if want_target == RouteTarget::Cloud {
            assert_eq!(dec.hook_action, HookAction::Allow);
        }
    }
}

#[test]
fn routing_config_defaults_legacy_deserialization_hash_and_merge() {
    // 1. Default OfloConfig uses Medium routing with safe defaults
    let def = OfloConfig::default();
    assert_eq!(def.routing.mode, RoutingMode::Medium);
    assert!(def.routing.auto_escalate_on_failure);
    assert_eq!(def.routing.max_local_retries, 1);
    assert!(def.routing.zero_llm_always_on);

    // 2. Old v1/v2 JSON without `"routing"` deserializes seamlessly!
    let legacy_json = r#"{
        "schemaVersion": 2,
        "configVersion": 5,
        "role": "Standalone",
        "machineName": "OLD-BOX"
    }"#;
    let parsed: OfloConfig = serde_json::from_str(legacy_json).expect("legacy config parse");
    assert_eq!(parsed.routing, RoutingConfig::default());

    // 3. Semantic hash includes routing changes & save bumps config_version
    let tmp = TempDir::new().unwrap();
    let store = OfloConfigStore::new(tmp.path().join("state"), None);
    let r1 = store.save(def.clone(), false).unwrap();
    let h1 = compute_semantic_hash(&r1.config);

    let mut agg_cfg = r1.config.clone();
    agg_cfg.routing.mode = RoutingMode::Aggressive;
    let h2 = compute_semantic_hash(&agg_cfg);
    assert_ne!(h1, h2, "Routing mode change MUST alter semantic hash");

    let r2 = store.save(agg_cfg.clone(), false).unwrap();
    assert!(r2.changed);
    assert_eq!(r2.config.config_version, r1.config.config_version + 1);

    // Identical save is idempotent
    let r3 = store.save(r2.config.clone(), false).unwrap();
    assert!(!r3.changed);

    // 4. Client/Host merge propagates routing cleanly while keeping client-local fields
    let mut client_local = OfloConfig::default();
    client_local.role = OfloRole::Client;
    client_local.machine_name = "LAPTOP".into();
    client_local.lan_host =
        Some(build_lan_host_binding("192.168.1.50", "GPU-HOST", 11434, 11435).unwrap());
    client_local.routing.mode = RoutingMode::Low;

    let mut host_remote = OfloConfig::default();
    host_remote.role = OfloRole::Host;
    host_remote.routing = RoutingConfig {
        mode: RoutingMode::Aggressive,
        auto_escalate_on_failure: true,
        max_local_retries: 2,
        zero_llm_always_on: true,
        ..Default::default()
    };

    let merged = merge_remote_host_config(&client_local, &host_remote);
    assert_eq!(merged.role, OfloRole::Client);
    assert_eq!(merged.machine_name, "LAPTOP");
    assert_eq!(merged.lan_host.as_ref().unwrap().ip, "192.168.1.50");
    assert_eq!(merged.routing, host_remote.routing);
}

// ============================================================================
// 2. Low Mode Never Hard-Blocks Normal Ops + Medium Surgical Safety
// ============================================================================

#[test]
fn low_mode_never_hard_blocks_while_routing_trivial_and_easy_locally() {
    let cfg = RoutingConfig::with_mode(RoutingMode::Low);
    let health = RuntimeHealth::default();

    // Normal read (300 lines) -> LocalZeroLlm + Allow (never blocked)
    let normal_read = ToolCallContext {
        tool_name: "read_file".into(),
        file_path: Some("src/app.rs".into()),
        file_lines: Some(300),
        ..Default::default()
    };
    let d_read = decide_route(&cfg, &normal_read, &health, None);
    assert_eq!(d_read.tier, TaskTier::Trivial);
    assert_eq!(d_read.target, RouteTarget::LocalZeroLlm);
    assert_eq!(d_read.hook_action, HookAction::Allow);

    // Blind giant read (>500 lines) -> LocalZeroLlm + SoftHint (NEVER RedirectLocal!)
    let giant_read = ToolCallContext {
        tool_name: "read_file".into(),
        file_path: Some("src/huge.rs".into()),
        file_lines: Some(650),
        ..Default::default()
    };
    let d_giant = decide_route(&cfg, &giant_read, &health, None);
    assert_eq!(d_giant.tier, TaskTier::Trivial);
    assert_eq!(d_giant.target, RouteTarget::LocalZeroLlm);
    assert_eq!(d_giant.hook_action, HookAction::SoftHint);
    assert_eq!(
        d_giant.recommended_tool.as_deref(),
        Some("local_analyze(mode=\"skeleton\")")
    );

    // Easy summary -> LocalGpu + SoftHint (NEVER hard-blocks!)
    let easy_summary = ToolCallContext {
        tool_name: "summarize".into(),
        file_path: Some("src/utils.rs".into()),
        prompt_hint: Some("summarize this helper function".into()),
        ..Default::default()
    };
    let d_easy = decide_route(&cfg, &easy_summary, &health, None);
    assert_eq!(d_easy.tier, TaskTier::Easy);
    assert_eq!(d_easy.target, RouteTarget::LocalGpu);
    assert_eq!(d_easy.hook_action, HookAction::SoftHint);

    // Routine edit, oversized write, and verbose command -> Cloud + Allow!
    let edit_ctx = ToolCallContext {
        tool_name: "edit_file".into(),
        file_path: Some("src/handler.rs".into()),
        file_lines: Some(40),
        ..Default::default()
    };
    let write_ctx = ToolCallContext {
        tool_name: "write_file".into(),
        file_path: Some("src/boilerplate.rs".into()),
        file_lines: Some(250),
        ..Default::default()
    };
    let cmd_ctx = ToolCallContext {
        tool_name: "run_command".into(),
        command: Some("cargo test --workspace".into()),
        ..Default::default()
    };

    for ctx in [&edit_ctx, &write_ctx, &cmd_ctx] {
        let dec = decide_route(&cfg, ctx, &health, None);
        assert_eq!(dec.target, RouteTarget::Cloud, "Low mode must route {:?} to Cloud", ctx.tool_name);
        assert_eq!(dec.hook_action, HookAction::Allow, "Low mode must NEVER block {:?}", ctx.tool_name);
    }
}

#[test]
fn medium_mode_redirects_wasteful_ops_but_never_blocks_narrow_slices_or_surgical_edits() {
    let cfg = RoutingConfig::with_mode(RoutingMode::Medium);
    let health = RuntimeHealth::default();

    // Narrow targeted read (<120 lines) -> Allow
    let narrow_read = ToolCallContext {
        tool_name: "read_file".into(),
        file_path: Some("src/service.rs".into()),
        file_lines: Some(85),
        is_small_targeted_read: true,
        ..Default::default()
    };
    let d_narrow = decide_route(&cfg, &narrow_read, &health, None);
    assert_eq!(d_narrow.target, RouteTarget::LocalZeroLlm);
    assert_eq!(d_narrow.hook_action, HookAction::Allow);

    // Blind large read (>200 lines) -> RedirectLocal to local_file_skeleton
    let large_read = ToolCallContext {
        tool_name: "read_file".into(),
        file_path: Some("src/service.rs".into()),
        file_lines: Some(340),
        ..Default::default()
    };
    let d_large = decide_route(&cfg, &large_read, &health, None);
    assert_eq!(d_large.target, RouteTarget::LocalZeroLlm);
    assert_eq!(d_large.hook_action, HookAction::RedirectLocal);
    assert_eq!(
        d_large.recommended_tool.as_deref(),
        Some("local_analyze(mode=\"skeleton\")")
    );

    // Raw verbose cargo test dump -> LocalGpu + RedirectLocal (local_exec)
    let raw_test = ToolCallContext {
        tool_name: "run_command".into(),
        command: Some("cargo test --all-targets".into()),
        ..Default::default()
    };
    let d_cmd = decide_route(&cfg, &raw_test, &health, None);
    assert_eq!(d_cmd.tier, TaskTier::Routine);
    assert_eq!(d_cmd.target, RouteTarget::LocalGpu);
    assert_eq!(d_cmd.hook_action, HookAction::RedirectLocal);
    assert_eq!(
        d_cmd.recommended_tool.as_deref(),
        Some("local_execute(mode=\"run_triage\")")
    );

    // Narrow surgical edit -> NEVER RedirectLocal (SoftHint only)
    let surgical_edit = ToolCallContext {
        tool_name: "edit_file".into(),
        file_path: Some("src/service.rs".into()),
        file_lines: Some(25),
        file_bytes: Some(800),
        affected_files: 1,
        ..Default::default()
    };
    let d_edit = decide_route(&cfg, &surgical_edit, &health, None);
    assert_eq!(d_edit.target, RouteTarget::LocalGpu);
    assert_ne!(d_edit.hook_action, HookAction::RedirectLocal);

    // Multi-file Complex refactor -> Cloud + Allow in Medium
    let multi_file = ToolCallContext {
        tool_name: "write_file".into(),
        file_path: Some("src/feature_a.rs".into()),
        affected_files: 4,
        prompt_hint: Some("multi-file refactor across modules".into()),
        ..Default::default()
    };
    let d_complex = decide_route(&cfg, &multi_file, &health, None);
    assert_eq!(d_complex.tier, TaskTier::Complex);
    assert_eq!(d_complex.target, RouteTarget::Cloud);
    assert_eq!(d_complex.hook_action, HookAction::Allow);
}

// ============================================================================
// 3. Aggressive Mode Routes Complex Locally & Always Escalates Hard to Cloud
// ============================================================================

#[test]
fn aggressive_mode_offloads_complex_locally_and_keeps_all_hard_tasks_on_cloud() {
    let cfg = RoutingConfig::with_mode(RoutingMode::Aggressive);
    let health = RuntimeHealth::default();

    // Blind read >100 lines -> LocalZeroLlm + RedirectLocal
    let blind_120 = ToolCallContext {
        tool_name: "read_file".into(),
        file_path: Some("src/view.rs".into()),
        file_lines: Some(120),
        ..Default::default()
    };
    let d_120 = decide_route(&cfg, &blind_120, &health, None);
    assert_eq!(d_120.target, RouteTarget::LocalZeroLlm);
    assert_eq!(d_120.hook_action, HookAction::RedirectLocal);

    // Multi-file Complex refactor & full swarm -> LocalGpu + RedirectLocal!
    let complex_refactor = ToolCallContext {
        tool_name: "invoke_subagent".into(),
        file_path: Some("src/formatter.rs".into()),
        affected_files: 5,
        prompt_hint: Some("broad refactor and feature scaffolding across 5 files".into()),
        ..Default::default()
    };
    let d_complex = decide_route(&cfg, &complex_refactor, &health, None);
    assert_eq!(d_complex.tier, TaskTier::Complex);
    assert_eq!(d_complex.target, RouteTarget::LocalGpu);
    assert_eq!(d_complex.hook_action, HookAction::RedirectLocal);

    // High-risk paths MUST ALWAYS be Hard -> Cloud (Allow) even in Aggressive mode!
    let hard_paths = [
        "src/auth/jwt.rs",
        "src/crypto/ed25519.rs",
        "src/security/policy.rs",
        "config/secrets.toml",
        "db/migrations/0042_users.sql",
        "src/payment/stripe.ts",
        "src/billing/ledger.rs",
        "src/kernel/ipc.c",
        "src/sync/rwlock.rs",
        "src/sync/mutex_guard.rs",
    ];
    for p in hard_paths {
        assert!(is_high_risk_path(p), "Expected high-risk path for {p}");
        let ctx = ToolCallContext {
            tool_name: "edit_file".into(),
            file_path: Some(p.into()),
            file_lines: Some(200),
            affected_files: 3,
            ..Default::default()
        };
        let dec = decide_route(&cfg, &ctx, &health, None);
        assert_eq!(dec.tier, TaskTier::Hard, "Path {p} must classify as Hard");
        assert_eq!(dec.target, RouteTarget::Cloud, "Path {p} must route to Cloud");
        assert_eq!(dec.hook_action, HookAction::Allow);
    }

    // Safe paths must NOT trigger false positives (clock/block/author)
    for safe in ["src/clock.rs", "src/block_builder.rs", "src/author_bio.rs", "src/utils/parser.rs"] {
        assert!(!is_high_risk_path(safe), "False positive high-risk path on {safe}");
    }

    // Hard reasoning keywords MUST ALWAYS classify as Hard -> Cloud!
    let hard_prompts = [
        "Design the distributed architecture for the control plane",
        "Debug subtle race condition in worker shutdown",
        "Fix deadlock between cache and scheduler",
        "Run a security audit on our token handling",
        "Verify cryptography key derivation parameters",
        "Resolve ambiguous product tradeoff between latency and consistency",
    ];
    for prompt in hard_prompts {
        assert!(has_hard_reasoning_keywords(prompt));
        assert_eq!(classify_task_prompt(prompt, 1), TaskTier::Hard);
        let ctx = ToolCallContext {
            tool_name: "invoke_subagent".into(),
            prompt_hint: Some(prompt.into()),
            affected_files: 4,
            ..Default::default()
        };
        let dec = decide_route(&cfg, &ctx, &health, None);
        assert_eq!(dec.tier, TaskTier::Hard);
        assert_eq!(dec.target, RouteTarget::Cloud);
        assert_eq!(dec.hook_action, HookAction::Allow);
    }

    // Verify deterministic classifier speed (<0.5 ms per call; 500 calls << 250 ms)
    let start = Instant::now();
    for _ in 0..500 {
        let _ = classify_tool_call(&complex_refactor, RoutingMode::Aggressive);
        let _ = classify_task_prompt("add unit tests for config parser", 1);
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 250.0,
        "1000 classifier invocations took {elapsed_ms:.2} ms (expected well under 0.5 ms/call)"
    );
}

// ============================================================================
// 4. EscalationTracker Auto-Escalation After 1 Failure + 10-Min TTL Expiry
// ============================================================================

#[test]
fn escalation_tracker_persists_escalates_after_1_failure_and_expires_after_ttl() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("state");
    let tracker = EscalationTracker::new(&state_dir);

    let cfg = RoutingConfig::with_mode(RoutingMode::Aggressive);
    let health = RuntimeHealth::default();
    let ctx = ToolCallContext {
        tool_name: "write_file".into(),
        file_path: Some("src/module_a.rs".into()),
        file_lines: Some(150),
        affected_files: 3,
        chat_id: Some("chat-42".into()),
        ..Default::default()
    };

    // Before any failure -> Aggressive routes Complex to LocalGpu
    let before = decide_route(&cfg, &ctx, &health, Some(&tracker));
    assert_eq!(before.target, RouteTarget::LocalGpu);
    assert!(!before.escalated);

    // Record 1 local failure -> persisted to routing-escalations.json & immediately escalates!
    let count = tracker.record_local_failure("chat-42", "src/module_a.rs");
    assert_eq!(count, 1);
    assert!(tracker.file_path().is_file());

    // Fresh tracker instance reading same state dir MUST see the escalation!
    let reloaded_tracker = EscalationTracker::new(&state_dir);
    assert!(reloaded_tracker.is_escalated("chat-42", "src/module_a.rs"));
    let after = decide_route(&cfg, &ctx, &health, Some(&reloaded_tracker));
    assert_eq!(after.target, RouteTarget::Cloud);
    assert_eq!(after.hook_action, HookAction::Allow);
    assert!(after.escalated);

    // Explicit is_retry_or_escalated flag ALSO immediately escalates without tracker
    let mut retry_ctx = ctx.clone();
    retry_ctx.is_retry_or_escalated = true;
    let d_retry = decide_route(&cfg, &retry_ctx, &health, None);
    assert_eq!(d_retry.target, RouteTarget::Cloud);
    assert_eq!(d_retry.hook_action, HookAction::Allow);
    assert!(d_retry.escalated);

    // TTL expiry check: 10-minute (600s) window
    let t0 = Utc::now();
    let ttl_tracker = EscalationTracker::new(tmp.path().join("state_ttl"));
    ttl_tracker.record_local_failure_at("chat-99", "src/task.rs", t0);
    assert!(ttl_tracker.is_escalated_at("chat-99", "src/task.rs", t0 + Duration::seconds(599)));
    assert!(!ttl_tracker.is_escalated_at("chat-99", "src/task.rs", t0 + Duration::seconds(601)));
}

// ============================================================================
// 5. Offline GPU / Active Training / Circuit Open Fail-Open (Zero-LLM Still Works!)
// ============================================================================

#[test]
fn offline_gpu_training_or_circuit_open_fails_open_to_cloud_while_zero_llm_keeps_working() {
    let cfg = RoutingConfig::with_mode(RoutingMode::Aggressive);

    let gpu_ctx = ToolCallContext {
        tool_name: "run_command".into(),
        command: Some("cargo test -p oflo-core".into()),
        ..Default::default()
    };
    let zero_llm_ctx = ToolCallContext {
        tool_name: "read_file".into(),
        file_path: Some("src/large_parser.rs".into()),
        file_lines: Some(320),
        ..Default::default()
    };

    let degraded_states = [
        RuntimeHealth {
            gpu_online: false,
            training_active: false,
            free_slots: 0,
            circuit_open: false,
            ..Default::default()
        },
        RuntimeHealth {
            gpu_online: true,
            training_active: true,
            free_slots: 0,
            circuit_open: false,
            ..Default::default()
        },
        RuntimeHealth {
            gpu_online: true,
            training_active: false,
            free_slots: 4,
            circuit_open: true,
            ..Default::default()
        },
    ];

    for health in degraded_states {
        let gpu_dec = decide_route(&cfg, &gpu_ctx, &health, None);
        assert_eq!(gpu_dec.target, RouteTarget::Cloud, "LocalGpu must fail open for {health:?}");
        assert_eq!(gpu_dec.hook_action, HookAction::Allow);

        let zero_dec = decide_route(&cfg, &zero_llm_ctx, &health, None);
        assert_eq!(
            zero_dec.target,
            RouteTarget::LocalZeroLlm,
            "LocalZeroLlm must STILL work offline/degraded for {health:?}"
        );
        assert_eq!(zero_dec.hook_action, HookAction::RedirectLocal);
    }
}

// ============================================================================
// 6. Live Axum GET/POST /oflo/routing + OfloControlClient + RFC1918/Bearer Auth
// ============================================================================

#[tokio::test]
async fn live_axum_routing_endpoints_control_client_and_lan_auth() {
    let tmp = TempDir::new().unwrap();
    let host_state_dir = tmp.path().join("host_state");
    let cfg_store = Arc::new(OfloConfigStore::new(
        &host_state_dir,
        Some(tmp.path().to_path_buf()),
    ));
    let pairing = Arc::new(LanPairingManager::new(Arc::clone(&cfg_store)));
    let sm = Arc::new(ServerModeController::new(None, Some(tmp.path().join("sm"))));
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

    // Start pairing & claim token into a Client config store
    let pin = pairing.start_pairing(11434, port).pin;
    let client_store = Arc::new(OfloConfigStore::new(
        tmp.path().join("client_state"),
        Some(tmp.path().to_path_buf()),
    ));
    let client = OfloControlClient::new(Some(Arc::clone(&client_store)));
    let claimed = client
        .claim_pair("127.0.0.1", &pin, Some("ClientLaptop"), port, true)
        .await;
    assert!(claimed.ok, "pair claim failed: {}", claimed.error);
    let token = claimed.data.unwrap().token;

    // 1. GET /oflo/routing returns default Medium
    let r_get1 = client.get_routing_config(None, None, None).await;
    assert!(r_get1.ok, "GET /oflo/routing failed: {}", r_get1.error);
    assert_eq!(r_get1.data.unwrap().mode, RoutingMode::Medium);

    // 2. POST /oflo/routing updates to Aggressive
    let agg = RoutingConfig {
        mode: RoutingMode::Aggressive,
        auto_escalate_on_failure: true,
        max_local_retries: 2,
        zero_llm_always_on: true,
        ..Default::default()
    };
    let r_set = client.set_routing_mode(&agg, None, None, None).await;
    assert!(r_set.ok, "POST /oflo/routing failed: {}", r_set.error);
    let resp = r_set.data.unwrap();
    assert!(resp.ok);
    assert_eq!(resp.routing.mode, RoutingMode::Aggressive);
    assert_eq!(resp.routing.max_local_retries, 2);

    // 3. GET /oflo/routing now reflects Aggressive
    let r_get2 = client.get_routing_config(None, None, None).await;
    assert!(r_get2.ok);
    assert_eq!(r_get2.data.unwrap(), agg);

    // 4. Partial JSON update (`{"mode":"low"}`) preserves other fields, invalid mode -> 400
    let http = reqwest::Client::new();
    let partial = http
        .post(format!("http://127.0.0.1:{port}/oflo/routing"))
        .bearer_auth(&token)
        .json(&json!({ "mode": "low" }))
        .send()
        .await
        .unwrap();
    assert!(partial.status().is_success());
    let partial_body: OfloRoutingConfigResponse = partial.json().await.unwrap();
    assert_eq!(partial_body.routing.mode, RoutingMode::Low);
    assert_eq!(partial_body.routing.max_local_retries, 2);

    let invalid = http
        .post(format!("http://127.0.0.1:{port}/oflo/routing"))
        .bearer_auth(&token)
        .json(&json!({ "mode": "turbo_invalid" }))
        .send()
        .await
        .unwrap();
    assert_eq!(invalid.status().as_u16(), 400);

    // 5. Tailscale CGNAT rejected with 403 before network call; RFC1918 requires Bearer token
    let ts_res = client.get_routing_config(Some("100.64.0.1"), Some(port), None).await;
    assert!(!ts_res.ok);
    assert_eq!(ts_res.status_code, 403);

    let lan_ip: IpAddr = "192.168.1.44".parse().unwrap();
    let empty_headers = HeaderMap::new();
    assert!(check_strict_oflo_auth(lan_ip, &empty_headers, Some(&token)).is_err());
    let mut authed_headers = HeaderMap::new();
    authed_headers.insert(
        "authorization",
        HeaderValue::from_str(&format!("Bearer {token}")).unwrap(),
    );
    assert!(check_strict_oflo_auth(lan_ip, &authed_headers, Some(&token)).is_ok());

    let _ = shutdown_tx.send(());
    let _ = srv_handle.await;
}

// ============================================================================
// 7. Native Rust Engine Manager: Dry-Run Plan, Atomic .bak Rollback, Health Probe & Doctor
// ============================================================================

#[tokio::test]
async fn engine_plan_dry_run_atomic_backup_rollback_health_and_doctor() {
    let tmp = TempDir::new().unwrap();
    let state_dir = tmp.path().join("local-aide").join("state");
    let engine_dir = tmp.path().join("local-aide").join("engine");
    let bin_dir = tmp.path().join("local-aide").join("bin");
    let models_dir = tmp.path().join("gguf_models");
    let repo_root = tmp.path().join("repo");
    fs::create_dir_all(&state_dir).unwrap();
    fs::create_dir_all(&engine_dir).unwrap();
    fs::create_dir_all(&bin_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();
    fs::create_dir_all(repo_root.join("graphify-out")).unwrap();

    // Seed native synthetic GGUF v3 file (hybrid SSM + MTP draft head) directly in models_dir
    let model_tag = "qwen4-test-q4".to_string();
    fs::write(
        models_dir.join(format!("{model_tag}.gguf")),
        build_synthetic_gguf_v3(true),
    )
    .unwrap();

    let store = Arc::new(OfloConfigStore::new(&state_dir, Some(repo_root.clone())));
    let mut cfg = OfloConfig::default();
    cfg.model_dirs = vec![models_dir.to_string_lossy().into_owned()];
    cfg.routing.mode = RoutingMode::Medium;
    store.save(cfg.clone(), false).unwrap();

    let catalog = GgufCatalogService::new(Arc::clone(&store));

    // 1. Dry-run build_engine_plan_with_options does NOT write engine-config.json!
    let dry_opts = EnginePlanOptions {
        engine_dir_override: Some(engine_dir.clone()),
        models_dir_override: Some(models_dir.clone()),
        repo_root_override: Some(repo_root.clone()),
        vram_mb_override: Some(24_576),
        kv_cache_type_override: Some("q8_0".into()),
        dry_run: true,
        ..EnginePlanOptions::default()
    };
    let dry_plan = build_engine_plan_with_options(&cfg, &model_tag, Some(4), &catalog, &dry_opts)
        .expect("dry-run engine plan");
    assert!(!dry_plan.wrote_config);
    assert!(!engine_dir.join("engine-config.json").exists());
    assert_eq!(dry_plan.model_tag, model_tag);
    assert_eq!(dry_plan.slot_plan.resolved_count, 4);
    assert!(dry_plan.capabilities.supports_draft_mtp);
    assert_eq!(dry_plan.engine_config["specType"], "draft-mtp");
    assert_eq!(dry_plan.engine_config["nParallel"], 4);
    assert_eq!(dry_plan.engine_mode, "oflo-engine");
    assert!(dry_plan.llama_server_args.iter().any(|a| a == "--ctx-size"));

    // 2. Atomic .bak backup & automatic rollback on failed engine switch!
    let eng_cfg_path = engine_dir.join("engine-config.json");
    let original_cfg = json!({
        "mode": "llama-server",
        "modelTag": "previous-stable:q4",
        "enginePort": 11436,
        "routerPort": 11434,
        "nParallel": 3
    });
    write_engine_config_with_backup(&eng_cfg_path, &original_cfg).unwrap();

    let live_opts = EnginePlanOptions {
        dry_run: false,
        ..dry_opts.clone()
    };
    let failed_switch = switch_engine_atomic_with_starter(
        &store,
        &model_tag,
        Some(4),
        &catalog,
        &live_opts,
        |_plan| async { Err("simulated :11436/health timeout".to_string()) },
    )
    .await
    .expect("switch returned outcome");
    assert!(!failed_switch.ok);
    assert!(failed_switch.rolled_back);
    assert!(eng_cfg_path.with_file_name("engine-config.json.bak").is_file());

    // engine-config.json MUST be restored to previous-stable:q4!
    let restored_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&eng_cfg_path).unwrap()).unwrap();
    assert_eq!(restored_json["modelTag"], "previous-stable:q4");
    assert_eq!(restored_json["nParallel"], 3);
    // OfloConfig active_model MUST remain untouched!
    assert_ne!(store.load().active_model.tag, "qwen4-test:q4");

    // Direct restore helper sanity check
    assert!(restore_engine_config_backup(&eng_cfg_path).unwrap());

    // 3. Successful atomic switch persists OfloConfig + new engine-config.json
    let ok_switch = switch_engine_atomic_with_starter(
        &store,
        &model_tag,
        Some(5),
        &catalog,
        &live_opts,
        |plan| async move {
            Ok(EngineStackStartResult {
                ok: true,
                engine_pid: 4242,
                router_pid: Some(4243),
                engine_port: plan.engine_port,
                router_port: plan.router_port,
                staged_model_path: plan.primary_model_path,
                engine_healthy: true,
                router_healthy: true,
                message: "mock healthy".into(),
            })
        },
    )
    .await
    .expect("ok switch");
    assert!(ok_switch.ok);
    assert!(!ok_switch.rolled_back);
    assert_eq!(store.load().active_model.tag, model_tag);
    assert_eq!(store.load().slots.resolved_count, 5);
    let updated_json: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&eng_cfg_path).unwrap()).unwrap();
    assert_eq!(updated_json["modelTag"], model_tag);
    assert_eq!(updated_json["nParallel"], 5);

    // 4. Health probe test against mock :11436/health & :11434/router/health server
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
        .route("/router/health", get(|| async { Json(json!({ "ok": true })) }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    assert!(probe_http_health(&format!("http://{addr}/health"), std::time::Duration::from_secs(2)).await);
    assert!(probe_http_health(&format!("http://{addr}/router/health"), std::time::Duration::from_secs(2)).await);
    assert!(!probe_http_health(&format!("http://{addr}/missing"), std::time::Duration::from_secs(2)).await);
    srv.abort();

    // 4b. Loading 503 is not ready, then 200 is ready — connection-refused is distinct from loading.
    let ready = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ready_flag = ready.clone();
    let loading_app = Router::new().route(
        "/health",
        get(move || {
            let ready = ready_flag.clone();
            async move {
                if ready.load(std::sync::atomic::Ordering::Acquire) {
                    (axum::http::StatusCode::OK, Json(json!({ "status": "ok" })))
                } else {
                    (
                        axum::http::StatusCode::SERVICE_UNAVAILABLE,
                        Json(json!({ "status": "loading model" })),
                    )
                }
            }
        }),
    );
    let loading_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let loading_addr = loading_listener.local_addr().unwrap();
    let loading_srv = tokio::spawn(async move {
        let _ = axum::serve(loading_listener, loading_app).await;
    });
    let loading_url = format!("http://{loading_addr}/health");
    assert!(
        !probe_http_health(&loading_url, std::time::Duration::from_millis(400)).await,
        "HTTP 503 loading must not count as healthy"
    );
    let wait_handle = tokio::spawn({
        let url = loading_url.clone();
        async move {
            wait_for_health_or_exit(&url, None, std::time::Duration::from_secs(3)).await
        }
    });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    ready.store(true, std::sync::atomic::Ordering::Release);
    let waited = wait_handle.await.expect("join wait").expect("wait result");
    assert!(waited, "wait_for_health_or_exit must succeed after 503 flips to 200");
    loading_srv.abort();
    assert_eq!(health_probe_host("0.0.0.0"), "127.0.0.1");

    // 5. Structured run_doctor diagnostics across all required checks (pure oflo-engine + GGUF catalog)!
    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };
    fs::write(engine_dir.join(format!("oflo-engine{exe_suffix}")), b"stub").unwrap();
    fs::write(engine_dir.join(format!("oflo-rpc{exe_suffix}")), b"stub").unwrap();
    fs::write(bin_dir.join(format!("jstack-router{exe_suffix}")), b"stub").unwrap();
    fs::write(bin_dir.join(format!("oflo-mcp{exe_suffix}")), b"stub").unwrap();
    fs::write(bin_dir.join(format!("jstack-fast{exe_suffix}")), b"stub").unwrap();
    fs::write(repo_root.join("graphify-out").join("graph.json"), r#"{"nodes":[]}"#).unwrap();

    let latest_cfg = store.load();
    let report = run_doctor_with_options(&state_dir, &latest_cfg, Some(&repo_root), Some(&engine_dir));
    assert!(report.ok, "Doctor report had errors: {report:?}");
    assert_eq!(report.routing_mode, RoutingMode::Medium);
    let expected_ids = [
        "config",
        "lan_policy",
        "gguf_models",
        "oflo_engine",
        "oflo_rpc",
        "jstack_router",
        "oflo_mcp",
        "jstack_fast",
        "graphify",
    ];
    for id in expected_ids {
        let chk = report
            .checks
            .iter()
            .find(|c| c.id == id)
            .unwrap_or_else(|| panic!("Missing doctor check '{id}'"));
        assert_eq!(
            chk.status,
            DoctorStatus::Ok,
            "Doctor check '{id}' expected Ok, got {:?}: {}",
            chk.status,
            chk.detail
        );
    }

    // Verify default 2-arg run_doctor works & serializes cleanly to structured JSON
    let default_report = run_doctor(&state_dir, &latest_cfg);
    let serialized = serde_json::to_value(&default_report).unwrap();
    assert_eq!(serialized["routingMode"], "medium");
    assert_eq!(serialized["checks"].as_array().unwrap().len(), 9);
}

#[test]
fn auto_kv_cache_and_manual_context_window_parity_and_never_emit_auto() {
    use oflo_core::cluster::compute_planner::{plan_inference_pool_with_options, InferencePoolOptions};
    use oflo_core::cluster::models::ClusterNodeCapability;
    use oflo_core::strata::{
        calculate_slots_with_context, clamp_manual_context, estimate_worker_kv_cache_mb,
    };
    use oflo_core::{ContextWindowMode, GgufHeaderInfo, SlotAllocationMode, VramFitStatus};

    let gguf_128k = GgufHeaderInfo {
        gguf_version: 3,
        architecture: "qwen2".into(),
        quantization: "Q4_K_M".into(),
        block_count: 32,
        kv_layer_count: 32,
        head_count: 32,
        head_count_kv: 8,
        head_dim_k: 128,
        head_dim_v: 128,
        context_length: 131_072,
        expert_count: 0,
        expert_used_count: 0,
        has_mtp_tensors: false,
        has_chat_template: true,
        param_billions_est: 14.0,
        ..Default::default()
    };

    // 1. Abundant VRAM (48GB + 4GB model) -> Auto KV upgrades to f16
    let abundant = calculate_slots_with_context(
        4 * 1024 * 1024 * 1024,
        Some(&gguf_128k),
        49_152,
        16,
        32_768,
        SlotAllocationMode::Auto,
        4,
        "auto",
        ContextWindowMode::Auto,
        None,
    );
    assert_eq!(abundant.kv_cache_type, "auto");
    assert_eq!(abundant.resolved_kv_cache_type, "f16");
    assert_eq!(abundant.effective_kv_cache_type(), "f16");
    assert_eq!(abundant.fit_status, VramFitStatus::FitsVram);

    // 2. Balanced VRAM (16GB + 8GB model, Auto 32K) -> Auto KV selects q8_0
    let balanced = calculate_slots_with_context(
        8 * 1024 * 1024 * 1024,
        Some(&gguf_128k),
        16_384,
        16,
        32_768,
        SlotAllocationMode::Auto,
        4,
        "auto",
        ContextWindowMode::Auto,
        None,
    );
    assert_eq!(balanced.kv_cache_type, "auto");
    assert_eq!(balanced.resolved_kv_cache_type, "q8_0");
    assert_eq!(balanced.effective_kv_cache_type(), "q8_0");

    // 3. Tight VRAM (12GB + 7.5GB model + Manual 64K ctx) -> Auto KV steps down to q4_0
    let tight = calculate_slots_with_context(
        7_500 * 1024 * 1024,
        Some(&gguf_128k),
        12_288,
        16,
        32_768,
        SlotAllocationMode::Auto,
        4,
        "auto",
        ContextWindowMode::Manual,
        Some(65_536),
    );
    assert_eq!(tight.kv_cache_type, "auto");
    assert_eq!(tight.resolved_kv_cache_type, "q4_0");
    assert_eq!(tight.context_mode, ContextWindowMode::Manual);
    assert_eq!(tight.manual_context_tokens, Some(65_536));
    assert_eq!(tight.kv_per_slot_tokens, 65_536);

    // 4. Context clamping to native max and 4096 multiple
    assert_eq!(clamp_manual_context(131_072, 32_768), 32_768);
    assert_eq!(clamp_manual_context(25_000, 131_072), 24_576);
    assert_eq!(clamp_manual_context(1024, 32_768), 4096);

    // 5. build_llama_server_args NEVER emits "--cache-type-k auto" even if kvType is "auto"
    let args = oflo_core::build_llama_server_args(
        &json!({ "kvType": "auto", "ctxTotal": 65536, "nParallel": 2, "flashAttn": true }),
        "127.0.0.1",
        11436,
        "model.gguf",
    );
    let k_idx = args.iter().position(|a| a == "--cache-type-k").unwrap();
    assert_eq!(args[k_idx + 1], "q8_0");

    // 6. compute_planner topology fingerprint invalidates when kv_cache_type or ctx_size changes
    let primary = ClusterNodeCapability {
        node_id: "srv-1".into(),
        preferred_ip: "192.168.1.10".into(),
        vram_total_mb: 24_576,
        online: true,
        contribute_hardware: true,
        ..Default::default()
    };
    let kv_mb = estimate_worker_kv_cache_mb(Some(&gguf_128k), "q8_0", 2, 32_768);
    assert!(kv_mb > 2048 && kv_mb < 16_384, "unexpected kv_mb={kv_mb}");
    let fp_q8 = plan_inference_pool_with_options(
        1, "192.168.1.10", "tok", &primary, &[], "m:q4", "sha", 8000, kv_mb, 2, 32_768,
        &InferencePoolOptions { kv_cache_type: Some("q8_0".into()), ..Default::default() },
    )
    .desired_topology_fingerprint;
    let fp_f16 = plan_inference_pool_with_options(
        1, "192.168.1.10", "tok", &primary, &[], "m:q4", "sha", 8000, kv_mb, 2, 32_768,
        &InferencePoolOptions { kv_cache_type: Some("f16".into()), ..Default::default() },
    )
    .desired_topology_fingerprint;
    let fp_64k = plan_inference_pool_with_options(
        1, "192.168.1.10", "tok", &primary, &[], "m:q4", "sha", 8000, kv_mb, 2, 65_536,
        &InferencePoolOptions { kv_cache_type: Some("q8_0".into()), ..Default::default() },
    )
    .desired_topology_fingerprint;
    assert_ne!(fp_q8, fp_f16, "KV precision change must invalidate topology fingerprint");
    assert_ne!(fp_q8, fp_64k, "Context window change must invalidate topology fingerprint");

    // 7. Backward-compatible legacy SlotConfig JSON deserialization
    let legacy_json = r#"{"mode":"Auto","manualCount":4,"resolvedCount":4,"kvPerSlotTokens":32768,"ctxTotalTokens":131072,"kvCacheType":"q8_0","fitStatus":"FitsVram","rationale":"legacy"}"#;
    let parsed: SlotConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(parsed.kv_cache_type, "q8_0");
    assert_eq!(parsed.effective_kv_cache_type(), "q8_0");
    assert_eq!(parsed.context_mode, ContextWindowMode::Auto);
    assert_eq!(parsed.manual_context_tokens, None);
}
