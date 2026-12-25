use chrono::{Duration, Utc};
use oflo_core::{
    classify_swarm_brief, compute_net_cloud_tokens_saved, decide_route_v2, estimate_code_tokens,
    evaluate_warm_pre_grep, evaluate_warm_pre_read, evaluate_warm_session_seed,
    evaluate_warm_turn_delta, fnv1a_64, is_countable_for_savings, is_destructive_or_force_git,
    is_git_zero_llm_only, is_routine_git_push_or_commit, quant_fidelity_factor, vram_fit_factor,
    with_file_lock, write_atomic_file, ActiveModelSelection, CalibrationStore, CueLink,
    CueSurface, CueSymbol, CueTier, EscalationTracker, FileCueRecord, GgufHeaderInfo,
    GraphCueReader, HookAction, ModelCapabilityProfile, NetTokenGate, OscillationDetector,
    OscillationReason, RouteTarget, RoutingConfig, RoutingMode, RuntimeHealth, SessionRoiLedger,
    SlotConfig, SwarmTaskClass, TaskClass, TaskTier, TelemetryEvent, TelemetryStore,
    ToolCallContext, VramFitStatus, GCUE_FLAG_SIDECAR_MERGED,
};
use std::collections::HashMap;
use std::fs;
use tempfile::TempDir;

// ============================================================================
// 1. 100% Hard Safety Retention (Coding, Math, Graduate Reasoning, Force-Git, Migrations)
// ============================================================================

#[test]
fn hard_safety_retention_across_all_modes_and_domains() {
    let profile = ModelCapabilityProfile::default_healthy_32k();
    let health = RuntimeHealth::default();

    let hard_cases = vec![
        ToolCallContext {
            tool_name: "edit_file".into(),
            file_path: Some("src/auth/jwt_verify.rs".into()),
            file_lines: Some(60),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "edit_file".into(),
            file_path: Some("db/migrations/2026_add_ledger.sql".into()),
            file_lines: Some(40),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "invoke_subagent".into(),
            prompt_hint: Some("Design the distributed architecture for multi-region consensus".into()),
            affected_files: 3,
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "prompt".into(),
            prompt_hint: Some("Solve this AIME combinatorics problem with a rigorous proof".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "prompt".into(),
            prompt_hint: Some("GPQA Diamond PhD-level quantum field Hamiltonian derivation".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "run_command".into(),
            command: Some("git push --force origin main".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "run_command".into(),
            command: Some("git push -f origin main".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "run_command".into(),
            command: Some("git push origin --delete release-1".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "run_command".into(),
            command: Some("git reset --hard HEAD~3".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "run_command".into(),
            command: Some("git clean -fd".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "run_command".into(),
            command: Some("git filter-branch --tree-filter 'rm -f secret' HEAD".into()),
            ..Default::default()
        },
    ];

    for mode in [RoutingMode::Low, RoutingMode::Medium, RoutingMode::Aggressive] {
        let cfg = RoutingConfig::with_mode(mode);
        for ctx in &hard_cases {
            let dec = decide_route_v2(&cfg, ctx, &profile, &health, None, None, None);
            assert_eq!(
                dec.target,
                RouteTarget::Cloud,
                "Hard case must stay Cloud in {mode:?}: {ctx:?} -> {dec:?}"
            );
            assert_eq!(dec.hook_action, HookAction::Allow);
            assert_eq!(dec.tier, TaskTier::Hard);
            assert!(dec.explain.as_ref().is_some_and(|e| e.hard_safety_locked));
        }
    }

    // Unified swarm classifier fixes migration contradiction -> HardCloudOnly
    assert_eq!(
        classify_swarm_brief("worker-1", "refactor", "run database migration for user table"),
        SwarmTaskClass::HardCloudOnly
    );
    assert_eq!(
        classify_swarm_brief("worker-2", "migration", "update schema columns"),
        SwarmTaskClass::HardCloudOnly
    );
    assert_eq!(
        classify_swarm_brief("worker-3", "code", "write unit tests for string formatter"),
        SwarmTaskClass::RoutineLocal
    );
}

// ============================================================================
// 2. Routine Non-Force Git Push/Commit Always Local Across All Modes
// ============================================================================

#[test]
fn routine_non_force_git_routes_locally_across_all_modes() {
    let profile = ModelCapabilityProfile::default_healthy_32k();
    let online = RuntimeHealth::default();
    let offline = RuntimeHealth {
        gpu_online: false,
        free_slots: 0,
        ..Default::default()
    };

    assert!(is_routine_git_push_or_commit("git push origin main"));
    assert!(is_routine_git_push_or_commit(
        "git add -A; git commit -m \"fix -f flag parsing\"; git push"
    ));
    assert!(is_git_zero_llm_only("git push origin main"));
    assert!(is_git_zero_llm_only(
        "git add src/lib.rs; git commit -m \"feat: add helper\""
    ));
    assert!(!is_git_zero_llm_only("commit_and_push"));
    assert!(!is_destructive_or_force_git(
        "git commit -m \"fix -f flag parsing\""
    ));
    assert!(is_destructive_or_force_git("git push -f origin main"));
    assert!(is_destructive_or_force_git("git push --force-with-lease"));
    assert!(is_destructive_or_force_git("git reset --hard"));
    assert!(is_destructive_or_force_git("git clean -fd"));

    let plain_push = ToolCallContext {
        tool_name: "run_command".into(),
        command: Some("git push origin main".into()),
        ..Default::default()
    };
    let commit_push = ToolCallContext {
        tool_name: "run_command".into(),
        command: Some("commit_and_push".into()),
        ..Default::default()
    };

    for mode in [RoutingMode::Low, RoutingMode::Medium, RoutingMode::Aggressive] {
        let cfg = RoutingConfig::with_mode(mode);

        // Plain git push -> LocalZeroLlm even offline!
        let d_push = decide_route_v2(&cfg, &plain_push, &profile, &offline, None, None, None);
        assert_eq!(d_push.target, RouteTarget::LocalZeroLlm);
        assert_eq!(
            d_push.recommended_tool.as_deref(),
            Some("local_execute(mode=\"git\")")
        );
        if mode == RoutingMode::Low {
            assert_eq!(d_push.hook_action, HookAction::SoftHint);
        } else {
            assert_eq!(d_push.hook_action, HookAction::RedirectLocal);
        }

        // commit_and_push -> LocalGpu when online, LocalZeroLlm fallback when offline (NEVER Cloud!)
        let d_cp_on = decide_route_v2(&cfg, &commit_push, &profile, &online, None, None, None);
        assert_eq!(d_cp_on.target, RouteTarget::LocalGpu);
        let d_cp_off = decide_route_v2(&cfg, &commit_push, &profile, &offline, None, None, None);
        assert_eq!(d_cp_off.target, RouteTarget::LocalZeroLlm);
    }
}

// ============================================================================
// 3. UniRoute Capability Profile, MoE Math, 4096 KV Cliff & Offline Fail-Open
// ============================================================================

#[test]
fn profile_moe_math_kv_cliff_4096_and_runtime_fail_open() {
    // 1. Sparse MoE active params + 4096 slot cap never overridden by 131072
    let active = ActiveModelSelection {
        tag: "qwen4-35b-a3b:iq4xs".into(),
        quant: "IQ4_XS".into(),
        native_context_length: 131_072,
        capabilities: oflo_core::ModelCapabilityFlags {
            is_moe: true,
            is_instruct: true,
            ..Default::default()
        },
        gguf: Some(GgufHeaderInfo {
            param_billions_est: 35.0,
            expert_count: 128,
            expert_used_count: 8,
            context_length: 131_072,
            ..Default::default()
        }),
        ..Default::default()
    };
    let slots = SlotConfig {
        kv_per_slot_tokens: 4096,
        fit_status: VramFitStatus::FitsVram,
        ..Default::default()
    };

    let prof = ModelCapabilityProfile::from_config(&active, &slots, Some(131_072));
    assert_eq!(prof.effective_kv_tokens, 4096);
    let expected_p_act = 35.0 * (0.08 + 0.92 * 8.0 / 128.0);
    assert!((prof.active_params_b - expected_p_act).abs() < 1e-6);
    assert!((prof.quant_fidelity - 0.90).abs() < 1e-6);

    // Check quant & VRAM fit tables
    assert!((quant_fidelity_factor("Q8_0") - 1.0).abs() < 1e-6);
    assert!((quant_fidelity_factor("FP16") - 1.0).abs() < 1e-6);
    assert!((quant_fidelity_factor("Q6_K") - 0.98).abs() < 1e-6);
    assert!((quant_fidelity_factor("Q5_K_M") - 0.96).abs() < 1e-6);
    assert!((quant_fidelity_factor("Q4_K_M") - 0.93).abs() < 1e-6);
    assert!((quant_fidelity_factor("IQ4_NL") - 0.93).abs() < 1e-6);
    assert!((quant_fidelity_factor("IQ4_XS") - 0.90).abs() < 1e-6);
    assert!((quant_fidelity_factor("Q3_K_M") - 0.81).abs() < 1e-6);
    assert!((quant_fidelity_factor("Q2_K") - 0.66).abs() < 1e-6);
    assert!((quant_fidelity_factor("WEIRD") - 0.88).abs() < 1e-6);
    assert!((vram_fit_factor(VramFitStatus::FitsVram) - 1.0).abs() < 1e-6);
    assert!((vram_fit_factor(VramFitStatus::TightReducedCtx) - 0.94).abs() < 1e-6);
    assert!((vram_fit_factor(VramFitStatus::UnknownHardware) - 0.90).abs() < 1e-6);
    assert!((vram_fit_factor(VramFitStatus::CpuOffloadRisk) - 0.85).abs() < 1e-6);

    // 2. KV cliff at 80% of 4096 (= 3276 tokens): 12KB file (~3333+ tokens) fails open to Cloud even in Aggressive!
    let cfg_agg = RoutingConfig::with_mode(RoutingMode::Aggressive);
    let health = RuntimeHealth::default();
    let oversized_ctx = ToolCallContext {
        tool_name: "write_file".into(),
        file_path: Some("src/generated_table.rs".into()),
        file_bytes: Some(12_500),
        affected_files: 1,
        ..Default::default()
    };
    let d_cliff = decide_route_v2(&cfg_agg, &oversized_ctx, &prof, &health, None, None, None);
    assert_eq!(d_cliff.target, RouteTarget::Cloud);
    assert_eq!(d_cliff.hook_action, HookAction::Allow);
    assert!(d_cliff.explain.as_ref().unwrap().kv_utilization > 0.80);

    // Smooth quadratic KV penalty increases between 50% and 79% utilization
    let ctx_55 = ToolCallContext {
        tool_name: "edit_file".into(),
        file_path: Some("src/helper.rs".into()),
        file_bytes: Some(5_600), // ~1556 + base ~420 + out ~360 => ~2336 / 4096 = 0.57
        ..Default::default()
    };
    let ctx_75 = ToolCallContext {
        tool_name: "edit_file".into(),
        file_path: Some("src/helper.rs".into()),
        file_bytes: Some(8_100), // ~2250 + 420 + 360 => ~3030 / 4096 = 0.74
        ..Default::default()
    };
    let e_55 = decide_route_v2(&cfg_agg, &ctx_55, &prof, &health, None, None, None)
        .explain
        .unwrap();
    let e_75 = decide_route_v2(&cfg_agg, &ctx_75, &prof, &health, None, None, None)
        .explain
        .unwrap();
    assert!(e_55.kv_penalty > 0.0 && e_75.kv_penalty > e_55.kv_penalty);

    // 3. Offline / backend_not_ready / 0 free slots fail open to Cloud
    let small_edit = ToolCallContext {
        tool_name: "edit_file".into(),
        file_path: Some("src/helper.rs".into()),
        file_lines: Some(30),
        ..Default::default()
    };
    for degraded in [
        RuntimeHealth {
            gpu_online: false,
            ..Default::default()
        },
        RuntimeHealth {
            backend_ready: false,
            ..Default::default()
        },
        RuntimeHealth {
            free_slots: 0,
            ..Default::default()
        },
        RuntimeHealth {
            training_active: true,
            ..Default::default()
        },
        RuntimeHealth {
            circuit_open: true,
            ..Default::default()
        },
    ] {
        assert!(!degraded.gpu_available());
        let d = decide_route_v2(&cfg_agg, &small_edit, &prof, &degraded, None, None, None);
        assert_eq!(d.target, RouteTarget::Cloud);
        assert_eq!(d.hook_action, HookAction::Allow);
    }
}

// ============================================================================
// 4. RouteLLM Monotonicity (Low <= Medium <= Aggressive)
// ============================================================================

#[test]
fn routellm_monotonicity_across_modes() {
    let profile = ModelCapabilityProfile::default_healthy_32k();
    let health = RuntimeHealth::default();

    let workload = vec![
        ToolCallContext {
            tool_name: "summarize".into(),
            prompt_hint: Some("summarize this build log".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "analyze_file".into(),
            file_path: Some("src/parser.rs".into()),
            file_lines: Some(140),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "write_file".into(),
            file_path: Some("src/docs_helper.rs".into()),
            prompt_hint: Some("add docstrings and boilerplate".into()),
            file_lines: Some(90),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "run_command".into(),
            command: Some("cargo test -p my_crate".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "edit_file".into(),
            file_path: Some("src/formatter.rs".into()),
            file_lines: Some(50),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "prompt".into(),
            prompt_hint: Some("GSM8K word problem: calculate percentage discount".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "invoke_subagent".into(),
            file_path: Some("src/module_a.rs".into()),
            affected_files: 3,
            prompt_hint: Some("multi-file refactor across 3 helper modules".into()),
            ..Default::default()
        },
        ToolCallContext {
            tool_name: "prompt".into(),
            prompt_hint: Some("Debug subtle intermittent heisenbug memory leak".into()),
            ..Default::default()
        },
    ];

    let mut local_counts = [0usize; 3];
    for (idx, mode) in [RoutingMode::Low, RoutingMode::Medium, RoutingMode::Aggressive]
        .into_iter()
        .enumerate()
    {
        let cfg = RoutingConfig::with_mode(mode);
        for ctx in &workload {
            let d = decide_route_v2(&cfg, ctx, &profile, &health, None, None, None);
            if d.target != RouteTarget::Cloud {
                local_counts[idx] += 1;
            }
        }
    }
    assert!(
        local_counts[0] <= local_counts[1] && local_counts[1] <= local_counts[2],
        "Expected monotonic local offload counts Low <= Medium <= Aggressive, got {local_counts:?}"
    );
    assert!(
        local_counts[0] < local_counts[2],
        "Expected Aggressive to offload strictly more than Low, got {local_counts:?}"
    );

    // Check strict threshold ordering tau*_Low > tau*_Medium > tau*_Aggressive on identical task
    let edit_ctx = &workload[4];
    let t_low = decide_route_v2(
        &RoutingConfig::with_mode(RoutingMode::Low),
        edit_ctx,
        &profile,
        &health,
        None,
        None,
        None,
    )
    .explain
    .unwrap()
    .tau_star;
    let t_med = decide_route_v2(
        &RoutingConfig::with_mode(RoutingMode::Medium),
        edit_ctx,
        &profile,
        &health,
        None,
        None,
        None,
    )
    .explain
    .unwrap()
    .tau_star;
    let t_agg = decide_route_v2(
        &RoutingConfig::with_mode(RoutingMode::Aggressive),
        edit_ctx,
        &profile,
        &health,
        None,
        None,
        None,
    )
    .explain
    .unwrap()
    .tau_star;
    assert!(t_low > t_med && t_med > t_agg);
}

// ============================================================================
// 5. Beta-Bernoulli Calibration Convergence & 50-Timeout Transport Isolation
// ============================================================================

#[test]
fn beta_bernoulli_convergence_and_50_timeout_transport_invariance() {
    let tmp = TempDir::new().unwrap();
    let store = CalibrationStore::new(tmp.path());
    let fp = "qwen4-35b-test-fp";

    // A. Transport-vs-capability isolation: 50 consecutive timeouts => delta mu == 0.000
    let prior_p = 0.80;
    let (mu_before, _, obs_before) =
        store.posterior_mean_and_lcb(fp, TaskClass::LocalizedVerifiedEdit, prior_p, 1.0);
    assert_eq!(obs_before, 0);

    for i in 0..50 {
        let b = if i % 2 == 0 {
            // Explicit transport error flag
            store.record_outcome(
                fp,
                TaskClass::LocalizedVerifiedEdit,
                prior_p,
                false,
                0,
                120,
                0,
                true,
            )
        } else {
            // Zero-token failure inferred as transport fault
            store.record_outcome(
                fp,
                TaskClass::LocalizedVerifiedEdit,
                prior_p,
                false,
                0,
                0,
                0,
                false,
            )
        };
        assert_eq!(b.transport_errors, (i + 1) as u64);
        assert_eq!(b.observations, 0);
    }

    let (mu_after_timeouts, _, obs_after_timeouts) =
        store.posterior_mean_and_lcb(fp, TaskClass::LocalizedVerifiedEdit, prior_p, 1.0);
    assert_eq!(obs_after_timeouts, 0);
    assert!(
        (mu_after_timeouts - mu_before).abs() < 1e-12,
        "50 transport timeouts MUST leave posterior mean untouched: delta = {}",
        (mu_after_timeouts - mu_before).abs()
    );

    // B. Convergence across 25 trials per class: drifted priors converge to MAE < 0.08
    let scenarios: &[(TaskClass, f64, f64, usize)] = &[
        (TaskClass::TestAndLintLoop, 0.80, 0.60, 15),       // 15/25 = 0.60
        (TaskClass::LocalizedVerifiedEdit, 0.60, 0.80, 20), // 20/25 = 0.80
        (TaskClass::SingleFileReview, 0.82, 0.64, 16),      // 16/25 = 0.64
    ];
    let mut total_abs_err = 0.0;
    for &(class, p0, true_p, successes) in scenarios {
        let fp_s = format!("fp-conv-{}", class.as_str());
        for t in 0..25usize {
            // Balanced deterministic sequence with exact `successes / 25` rate
            let succeeded = ((t * successes) / 25) < (((t + 1) * successes) / 25);
            store.record_outcome(
                &fp_s,
                class,
                p0,
                succeeded,
                if succeeded { 800 } else { 0 },
                400,
                180,
                false,
            );
        }
        let (mu_25, lcb_25, obs_25) = store.posterior_mean_and_lcb(&fp_s, class, p0, 1.0);
        assert_eq!(obs_25, 25);
        assert!(lcb_25 < mu_25);
        let err = (mu_25 - true_p).abs();
        assert!(
            err < 0.08,
            "Class {class:?} expected error < 0.08 in 25 trials, got |{mu_25:.4} - {true_p:.4}| = {err:.4}"
        );
        total_abs_err += err;
    }
    let mae = total_abs_err / (scenarios.len() as f64);
    assert!(
        mae < 0.08,
        "Expected Beta-Bernoulli convergence MAE < 0.08 in 25 trials, got {mae:.4}"
    );
}

// ============================================================================
// 6. All 3 Oscillation Rules + Escalation Integration
// ============================================================================

#[test]
fn oscillation_detector_all_three_rules_and_router_escalation() {
    let tmp = TempDir::new().unwrap();
    let now = Utc::now();

    // Standalone OscillationDetector: Rule 1 (StatePingPong)
    let det = OscillationDetector::new(tmp.path());
    assert_eq!(
        det.record_step_at("chat1", "src/a.rs", "hash-A", None, 10, now),
        None
    );
    assert_eq!(
        det.record_step_at(
            "chat1",
            "src/a.rs",
            "hash-B",
            None,
            10,
            now + Duration::seconds(10)
        ),
        None
    );
    assert_eq!(
        det.record_step_at(
            "chat1",
            "src/a.rs",
            "hash-A",
            None,
            10,
            now + Duration::seconds(20)
        ),
        Some(OscillationReason::StatePingPong)
    );

    // Rule 2 (IdenticalErrorRepeat)
    assert_eq!(
        det.record_step_at(
            "chat1",
            "src/b.rs",
            "h1",
            Some("E0308: mismatched types"),
            5,
            now
        ),
        None
    );
    assert_eq!(
        det.record_step_at(
            "chat1",
            "src/b.rs",
            "h2",
            Some("e0308: mismatched types"),
            5,
            now + Duration::seconds(30)
        ),
        Some(OscillationReason::IdenticalErrorRepeat)
    );

    // Rule 3 (HighPatchChurn)
    assert_eq!(
        det.record_step_at("chat1", "src/c.rs", "c1", None, 45, now),
        None
    );
    assert_eq!(
        det.record_step_at(
            "chat1",
            "src/c.rs",
            "c2",
            None,
            45,
            now + Duration::seconds(15)
        ),
        None
    );
    assert_eq!(
        det.record_step_at(
            "chat1",
            "src/c.rs",
            "c3",
            None,
            45,
            now + Duration::seconds(30)
        ),
        Some(OscillationReason::HighPatchChurn)
    );

    // Window expiry (>300s) clears active oscillation
    assert_eq!(
        det.active_oscillation_at("chat1", "src/c.rs", now + Duration::seconds(400)),
        None
    );

    // EscalationTracker integration escalates decide_route_v2 to Cloud!
    let tracker = EscalationTracker::new(tmp.path());
    tracker.record_oscillation_step("chat-osc", "src/service.rs", "s1", None, 50);
    tracker.record_oscillation_step("chat-osc", "src/service.rs", "s2", None, 50);
    let triggered =
        tracker.record_oscillation_step("chat-osc", "src/service.rs", "s1", None, 50);
    assert_eq!(triggered, Some(OscillationReason::StatePingPong));

    let cfg = RoutingConfig::with_mode(RoutingMode::Aggressive);
    let profile = ModelCapabilityProfile::default_healthy_32k();
    let health = RuntimeHealth::default();
    let ctx = ToolCallContext {
        tool_name: "edit_file".into(),
        file_path: Some("src/service.rs".into()),
        file_lines: Some(30),
        chat_id: Some("chat-osc".into()),
        ..Default::default()
    };
    let dec = decide_route_v2(&cfg, &ctx, &profile, &health, Some(&tracker), None, None);
    assert_eq!(dec.target, RouteTarget::Cloud);
    assert_eq!(dec.hook_action, HookAction::Allow);
    assert!(dec.escalated);
    assert_eq!(
        dec.explain.unwrap().oscillation_reason,
        Some(OscillationReason::StatePingPong)
    );
}

// ============================================================================
// 7. Honest Oflo Token-Savings Accounting (Zero Credit for Overhead / Triage / Escalations)
// ============================================================================

#[test]
fn honest_telemetry_accounting_excludes_overhead_triage_and_escalations() {
    let base_valid = || TelemetryEvent {
        mode: "edit_file".into(),
        model: "qwen4-35b-a3b:iq4xs".into(),
        status: "done".into(),
        prompt_tokens: 2000,
        completion_tokens: 300,
        unique_context_tokens: Some(1800),
        returned_cloud_tokens: Some(250),
        avoided_cloud_usd: Some(0.015),
        ..Default::default()
    };

    // Valid completed local work counts honestly
    let valid = base_valid();
    assert!(is_countable_for_savings(&valid));
    assert_eq!(compute_net_cloud_tokens_saved(&valid), 1550);

    // plugin_overhead = true -> 0
    let mut ov = base_valid();
    ov.plugin_overhead = true;
    assert!(!is_countable_for_savings(&ov));
    assert_eq!(compute_net_cloud_tokens_saved(&ov), 0);

    // synthetic = true -> 0
    let mut syn = base_valid();
    syn.synthetic = true;
    assert!(!is_countable_for_savings(&syn));
    assert_eq!(compute_net_cloud_tokens_saved(&syn), 0);

    // model = triage-direct -> 0
    let mut td = base_valid();
    td.model = "Triage-Direct".into();
    assert!(!is_countable_for_savings(&td));
    assert_eq!(compute_net_cloud_tokens_saved(&td), 0);

    // All excluded overhead/routing/eval modes -> 0
    for mode in [
        "prompt-translator",
        "prompt_translator",
        "route",
        "routing",
        "triage-decision",
        "classify",
        "calibration",
        "health-probe",
        "auto-route",
        "project_guide",
        "project-guide",
        "graphify-enrich",
        "cues-enrich",
        "cues-sidecar",
        "graphify-index",
        "session-track",
        "self-test",
        "bench",
        "eval-ab",
    ] {
        let mut ev = base_valid();
        ev.mode = mode.into();
        assert!(!is_countable_for_savings(&ev), "Mode '{mode}' must NOT count");
        assert_eq!(compute_net_cloud_tokens_saved(&ev), 0);
    }

    // All non-countable statuses -> 0
    for status in [
        "error",
        "failed",
        "fallback_cloud",
        "timeout",
        "cancelled",
        "escalated_to_cloud",
        "oscillation_detected",
        "stopped",
        "bypass",
        "skipped",
    ] {
        let mut ev = base_valid();
        ev.status = status.into();
        assert!(
            !is_countable_for_savings(&ev),
            "Status '{status}' must NOT count"
        );
        assert_eq!(compute_net_cloud_tokens_saved(&ev), 0);
    }

    // TelemetryStore::record_finish persists 0 savings & 0 USD for overhead events
    let tmp = TempDir::new().unwrap();
    let store = TelemetryStore::new(tmp.path(), None);
    store.record_finish(ov, true);
    let snap = store.build_snapshot(
        "local",
        "TEST-PC",
        true,
        oflo_core::GpuInfo::default(),
        Vec::new(),
    );
    assert_eq!(snap.total_tokens_saved, 0);
    assert!((snap.total_avoided_cloud_usd - 0.0).abs() < 1e-9);
}

// ============================================================================
// 8. GCUE v1 Round-Trip, Hash Collision Tie-Break, & sigHash Sidecar Invalidation
// ============================================================================

#[test]
fn gcue_v1_roundtrip_collision_tiebreak_and_sighash_sidecar() {
    let tmp = TempDir::new().unwrap();
    let out_dir = tmp.path().join("graphify-out");
    fs::create_dir_all(&out_dir).unwrap();
    let gidx = out_dir.join("cues.gidx");
    let sidecar = out_dir.join("cues-sidecar.json");

    let rec_a = FileCueRecord {
        rel_path: "src/routing.rs".into(),
        sig_hash: "sig-aaa-111".into(),
        lines: 420,
        bytes: 16_200,
        raw_tokens: 4500,
        community_id: 2,
        in_degree: 18,
        out_degree: 7,
        affected_files_est: 6,
        summary: "Deterministic routing engine".into(),
        summary_source: "ast".into(),
        symbols: vec![CueSymbol {
            label: "decide_route_v2".into(),
            line: 120,
            kind: "fn".into(),
            degree: 14,
        }],
        cues: vec![CueLink {
            label: "ModelCapabilityProfile".into(),
            file: "src/routing_profile.rs".into(),
            line: 88,
            rel: "imports".into(),
            score: 0.91,
        }],
    };
    let rec_b = FileCueRecord {
        rel_path: "src/routing_profile.rs".into(),
        sig_hash: "sig-bbb-222".into(),
        lines: 310,
        bytes: 11_000,
        raw_tokens: 3055,
        community_id: 2,
        in_degree: 9,
        out_degree: 4,
        affected_files_est: 4,
        summary: "Capability profile and MoE math".into(),
        summary_source: "ast".into(),
        symbols: vec![CueSymbol {
            label: "ModelCapabilityProfile".into(),
            line: 88,
            kind: "struct".into(),
            degree: 11,
        }],
        cues: vec![],
    };

    // Force an exact 64-bit hash collision between rec_a and rec_b!
    let shared_hash = fnv1a_64(b"src/routing.rs");
    let mut overrides = HashMap::new();
    overrides.insert("src/routing.rs".to_string(), shared_hash);
    overrides.insert("src/routing_profile.rs".to_string(), shared_hash);

    // Note: lookup_file hashes the normalized path, so test collision by overriding rec_b's hash to rec_a's
    // AND verifying rec_a lookup returns rec_a while a separate round-trip tests both normal hashes.
    GraphCueReader::write_gidx_with_hash_overrides_for_test(
        &gidx,
        42,
        1_700_000_000_000,
        98_765,
        GCUE_FLAG_SIDECAR_MERGED,
        &[rec_b.clone(), rec_a.clone()],
        &overrides,
    )
    .expect("write colliding gidx");

    // Sidecar: rec_a has MATCHING sigHash -> overlays; rec_b has STALE sigHash -> MUST NOT overlay!
    let sidecar_json = serde_json::json!({
        "entries": {
            "src/routing.rs": {
                "sigHash": "sig-aaa-111",
                "summary": "Enriched GPU summary for adaptive cascade router",
                "summarySource": "local-gpu-hub"
            },
            "src/routing_profile.rs": {
                "sigHash": "STALE-WRONG-HASH",
                "summary": "SHOULD NEVER BE APPLIED",
                "summarySource": "local-gpu-hub"
            }
        }
    });
    write_atomic_file(&sidecar, &sidecar_json.to_string()).unwrap();

    let reader = GraphCueReader::open(tmp.path()).expect("open gidx");
    let stats = reader.stats();
    assert_eq!(stats.version, 1);
    assert_eq!(stats.revision, 42);
    assert_eq!(stats.file_count, 2);
    assert!(stats.sidecar_merged);

    // Collision tie-break: rec_b was stored first with identical path_hash, yet lookup("src/routing.rs")
    // scans past rec_b and returns rec_a!
    let got_a = reader
        .lookup_file("./src\\routing.rs")
        .expect("lookup rec_a across collision");
    assert_eq!(got_a.rel_path, "src/routing.rs");
    assert_eq!(
        got_a.summary,
        "Enriched GPU summary for adaptive cascade router"
    );
    assert_eq!(got_a.summary_source, "local-gpu-hub");

    // Standard non-colliding round-trip verifies stale sigHash rejection & token queries
    GraphCueReader::write_gidx_for_test(
        &gidx,
        43,
        1_700_000_000_001,
        98_765,
        0,
        &[rec_a.clone(), rec_b.clone()],
    )
    .unwrap();
    let reader2 = GraphCueReader::open(tmp.path()).unwrap();
    let got_b = reader2.lookup_file("src/routing_profile.rs").unwrap();
    assert_eq!(got_b.summary, "Capability profile and MoE math");
    assert_eq!(got_b.summary_source, "ast");

    let cent = reader2.file_centrality("src/routing.rs").unwrap();
    assert_eq!(cent.total_degree, 25);
    assert_eq!(cent.affected_files_est, 6);

    let hits = reader2.query_tokens("decide_route_v2", 5);
    assert!(!hits.is_empty());
    assert_eq!(hits[0].record.rel_path, "src/routing.rs");
}

// ============================================================================
// 9. NetTokenGate Small-File Suppression, Zero Net-Negative Emissions & ROI Circuit Breaker
// ============================================================================

#[test]
fn net_token_gate_small_file_suppression_invariants_and_roi_breaker() {
    // Estimator formula check
    let sample = "fn add(a: i32, b: i32) -> i32 { a + b }";
    let expected_est = ((sample.len() as f64) / 3.6)
        .ceil()
        .max((sample.split_whitespace().count() as f64 * 1.35).ceil()) as u32;
    assert_eq!(estimate_code_tokens(sample), expected_est);

    // Build a synthetic gidx with small and large files
    let tmp = TempDir::new().unwrap();
    let gidx = tmp.path().join("graphify-out").join("cues.gidx");
    let small_rec = FileCueRecord {
        rel_path: "src/tiny.rs".into(),
        sig_hash: "s1".into(),
        lines: 65,
        bytes: 1800,
        raw_tokens: 220,
        community_id: 1,
        in_degree: 1,
        out_degree: 1,
        affected_files_est: 1,
        summary: "Small helper".into(),
        summary_source: "ast".into(),
        symbols: vec![],
        cues: vec![],
    };
    let large_rec = FileCueRecord {
        rel_path: "src/big_engine.rs".into(),
        sig_hash: "s2".into(),
        lines: 780,
        bytes: 28_000,
        raw_tokens: 7700,
        community_id: 1,
        in_degree: 20,
        out_degree: 12,
        affected_files_est: 9,
        summary: "Core execution engine orchestrator".into(),
        summary_source: "ast".into(),
        symbols: vec![CueSymbol {
            label: "run_pipeline".into(),
            line: 42,
            kind: "fn".into(),
            degree: 15,
        }],
        cues: vec![CueLink {
            label: "ConfigStore".into(),
            file: "src/config.rs".into(),
            line: 10,
            rel: "imports".into(),
            score: 0.88,
        }],
    };
    GraphCueReader::write_gidx_for_test(&gidx, 1, 1, 1, 0, &[small_rec, large_rec]).unwrap();
    let reader = GraphCueReader::open(tmp.path()).unwrap();
    let ledger = SessionRoiLedger::new(tmp.path(), "sess-test");

    // 100% small-file suppression
    let d_small = evaluate_warm_pre_read(&reader, "src/tiny.rs", 40, Some(&ledger));
    assert_eq!(d_small.action, CueTier::Suppress);
    assert_eq!(d_small.injected_tokens, 0);

    // 100% tiny-repo suppression (<15 files)
    let d_seed = evaluate_warm_session_seed(&reader, 40, Some(&ledger));
    assert_eq!(d_seed.action, CueTier::Suppress);

    // Large file admits positive net-token cue
    let d_large = evaluate_warm_pre_read(&reader, "src/big_engine.rs", 40, Some(&ledger));
    assert_ne!(d_large.action, CueTier::Suppress);
    assert!(d_large.projected_saved_tokens >= d_large.injected_tokens + d_large.frame_tokens + 40);
    assert!(d_large.expected_net_tokens > 0);

    // Warm grep & turn delta respect strict invariants
    let d_grep = evaluate_warm_pre_grep(&reader, "run_pipeline", 5, 40, Some(&ledger));
    if d_grep.action != CueTier::Suppress {
        assert!(d_grep.projected_saved_tokens >= d_grep.injected_tokens + d_grep.frame_tokens + 40);
        assert!(d_grep.expected_net_tokens > 0);
    }
    let d_delta = evaluate_warm_turn_delta(
        &reader,
        &["src/big_engine.rs".to_string()],
        40,
        Some(&ledger),
    );
    if d_delta.action != CueTier::Suppress {
        assert!(
            d_delta.projected_saved_tokens >= d_delta.injected_tokens + d_delta.frame_tokens + 40
        );
        assert!(d_delta.expected_net_tokens > 0);
    }

    // Exhaustive invariant sweep across all 5 CueSurface variants: ZERO net-negative emissions
    let gate = NetTokenGate::new(40, 1.0);
    let full = "long full cue card ".repeat(25);
    let compact = "compact cue card ".repeat(10);
    let minimal = "min cue";
    for surface in [
        CueSurface::SessionSeed,
        CueSurface::TurnDelta,
        CueSurface::PreToolRead,
        CueSurface::PreToolGrep,
        CueSurface::McpInvestigate,
    ] {
        for saved in (0..=2000).step_by(25) {
            let dec = gate.evaluate_tiers(surface, saved, &full, &compact, minimal);
            if dec.action != CueTier::Suppress {
                assert!(
                    dec.projected_saved_tokens >= dec.injected_tokens + dec.frame_tokens + 40,
                    "Invariant violated for {surface:?} saved={saved}: {dec:?}"
                );
                assert!(
                    dec.expected_net_tokens > 0,
                    "Net-negative emission for {surface:?} saved={saved}: {dec:?}"
                );
            }
        }
    }

    // SessionRoiLedger circuit breaker trips beta 1.0 -> 2.0 after 3 unhelpful emissions
    let breaker_ledger = SessionRoiLedger::new(tmp.path(), "breaker-test");
    assert!((breaker_ledger.current_beta() - 1.0).abs() < 1e-9);
    for _ in 0..3 {
        breaker_ledger.record_decision(&d_large);
        breaker_ledger.record_feedback(false, 0);
    }
    assert!(
        (breaker_ledger.current_beta() - 2.0).abs() < 1e-9,
        "Expected session ROI circuit breaker to double beta to 2.0"
    );

    // Cross-process lockfile cleanup verification
    let lock_path = tmp.path().join("test.lock");
    let v = with_file_lock(&lock_path, || 42usize);
    assert_eq!(v, 42);
    assert!(!lock_path.exists(), "Lockfile must be cleaned up on drop");
}

