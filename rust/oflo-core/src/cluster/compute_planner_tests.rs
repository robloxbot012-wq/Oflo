use super::*;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GoldenFixture {
    training_fit_cases: Vec<GoldenFitCase>,
    inference_pool_cases: Vec<GoldenInferenceCase>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GoldenFitCase {
    name: String,
    node: ClusterNodeCapability,
    model: ModelArchitectureSpec,
    lora_r: u32,
    max_seq_len: u32,
    target_effective_batch: u32,
    expected_tier: TrainingTier,
    expect_offload_layers_gt_zero: bool,
    expect_unsloth_native_offload: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GoldenInferenceCase {
    name: String,
    primary: ClusterNodeCapability,
    workers: Vec<ClusterNodeCapability>,
    model_gguf_mb: u64,
    kv_cache_mb: u64,
    expected_pool_mode: InferencePoolMode,
}

fn golden_fixture_path() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests")
        .join("fixtures")
        .join("cluster_fit_golden.json")
}

#[test]
fn golden_fit_matrix_matches_rust_planner_100_percent() {
    let path = golden_fixture_path();
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("Failed reading golden fixture {}: {e}", path.display()));
    let fixture: GoldenFixture = serde_json::from_str(&raw).expect("valid golden json");
    assert!(fixture.training_fit_cases.len() >= 8);
    assert!(fixture.inference_pool_cases.len() >= 4);

    for tc in &fixture.training_fit_cases {
        let fit = classify_node_training_fit(
            &tc.node,
            &tc.model,
            tc.lora_r,
            tc.max_seq_len,
            tc.target_effective_batch,
        );
        assert_eq!(
            fit.tier, tc.expected_tier,
            "Case '{}' expected {:?}, got {:?} (reason: {})",
            tc.name, tc.expected_tier, fit.tier, fit.reason
        );
        assert_eq!(
            fit.offload_layers > 0,
            tc.expect_offload_layers_gt_zero,
            "Case '{}' offload_layers={} mismatch",
            tc.name,
            fit.offload_layers
        );
        assert_eq!(
            fit.use_unsloth_native_offload, tc.expect_unsloth_native_offload,
            "Case '{}' unsloth native offload mismatch",
            tc.name
        );
    }

    for ic in &fixture.inference_pool_cases {
        let ready_workers: Vec<ClusterNodeCapability> = ic
            .workers
            .iter()
            .cloned()
            .map(|mut w| {
                w.llama_cpp_ready = true;
                if w.link_class.is_wired() {
                    w.rpc_server_ready = true;
                }
                w
            })
            .collect();
        let plan = plan_inference_pool(
            1,
            "192.168.137.1",
            "secret-token-12345678901234567890",
            &ic.primary,
            &ready_workers,
            "test-model",
            "digest-abc",
            ic.model_gguf_mb,
            ic.kv_cache_mb,
            4,
            16384,
        );
        assert_eq!(
            plan.pool_mode, ic.expected_pool_mode,
            "Inference case '{}' expected {:?}, got {:?} ({})",
            ic.name, ic.expected_pool_mode, plan.pool_mode, plan.reason
        );
    }
}

#[test]
fn training_round_enforces_unified_lora_shape_and_ema_reweighting() {
    let model = ModelArchitectureSpec {
        model_tag: "qwen4-35b-a3b:iq4xs".into(),
        model_digest: "sha256-35b".into(),
        param_count_b: 35.0,
        active_param_count_b: 3.0,
        num_layers: 40,
        hidden_size: 2048,
        intermediate_size: 1024,
        num_experts: 128,
        active_experts: 8,
        vocab_size: 151_936,
        quant_bits: 4.0,
        gguf_size_mb: 19_400,
    };
    let n1 = ClusterNodeCapability {
        node_id: "server".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 24_467,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        ..ClusterNodeCapability::default()
    };
    let n2 = ClusterNodeCapability {
        node_id: "host".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 16_303,
        ram_total_mb: 65_536,
        ram_free_mb: 48_000,
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        ..ClusterNodeCapability::default()
    };
    let n3 = ClusterNodeCapability {
        node_id: "small-eval".into(),
        role: "node".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 8_192,
        ram_total_mb: 16_384,
        ram_free_mb: 10_000,
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        ..ClusterNodeCapability::default()
    };

    let mut ema = BTreeMap::new();
    ema.insert("server".to_string(), 3.0);
    ema.insert("host".to_string(), 1.0);

    let plan = plan_training_round(
        "sess-ema",
        2,
        "http://192.168.137.1:11438",
        &[n1, n2, n3],
        &model,
        16,
        32,
        vec!["q_proj".into(), "v_proj".into()],
        2048,
        8,
        20,
        1000,
        &ema,
    );

    assert!(!plan.solo_mode);
    let p_srv = plan.participants.iter().find(|p| p.node_id == "server").unwrap();
    let p_host = plan.participants.iter().find(|p| p.node_id == "host").unwrap();
    let p_eval = plan.participants.iter().find(|p| p.node_id == "small-eval").unwrap();

    assert_eq!(p_srv.fit.tier, TrainingTier::FullGpu);
    assert_eq!(p_host.fit.tier, TrainingTier::CpuOffload);
    assert_eq!(p_eval.fit.tier, TrainingTier::EvalOffload);

    // EMA 3:1 split aligned to H_i * B_eff (B_eff=8, S_target=125, reserve 1 base step each -> 123 remaining:
    // 1 + floor(123*0.75)=93 -> 93*8=744, 1 + ceil(123*0.25)=32 -> 32*8=256; sum=1000)
    assert_eq!(p_srv.sample_count, 744);
    assert_eq!(p_host.sample_count, 256);
    assert_eq!(p_srv.sample_count % 8, 0);
    assert_eq!(p_host.sample_count % 8, 0);
    assert_eq!(p_srv.sample_count + p_host.sample_count, 1000);
    assert_eq!(p_srv.assigned_steps + p_host.assigned_steps, 125);

    // Invariant 2: identical LoRA shape across Tier 1 and Tier 2 even though offload_layers differ
    match (&p_srv.work_unit, &p_host.work_unit) {
        (
            WorkUnitSpec::TrainShard {
                lora_r: r1,
                lora_alpha: a1,
                target_modules: m1,
                offload_layers: o1,
                ..
            },
            WorkUnitSpec::TrainShard {
                lora_r: r2,
                lora_alpha: a2,
                target_modules: m2,
                offload_layers: o2,
                ..
            },
        ) => {
            assert_eq!(r1, r2);
            assert_eq!(a1, a2);
            assert_eq!(m1, m2);
            assert_eq!(*o1, 0);
            assert!(*o2 > 0);
        }
        _ => panic!("Expected TrainShard for both server and host"),
    }
    assert!(matches!(p_eval.work_unit, WorkUnitSpec::TrainEvalOffload { .. }));

    // Verify EMA smoothing math
    let updated = update_ema_steps_per_sec(Some(2.0), 4.0, DEFAULT_THROUGHPUT_EMA_ALPHA);
    assert!((updated - 2.7).abs() < 1e-6);
}

#[test]
fn server_24gb_plus_rtx5080_16gb_32gb_ram_on_35b_inflated_manifest_both_get_train_shard() {
    // Inflated multi-blob Ollama manifest (20.51 GB main GGUF + 11.52 GB secondary blob = 32.03 GB)
    let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
        "qwen4-35b-a3b:iq4xs",
        "sha256:7ba9983ad09ee581bd1bd2722d915570b0b1639bf0034cfdbcae944c17f04265",
        32_034_705_728,
    );
    // Must cap inflated 30,550 MiB manifest size down to realistic ~19,600 MiB iq4xs weights
    assert!(
        model.gguf_size_mb <= 21_000 && model.gguf_size_mb >= 18_500,
        "Expected realistic capped gguf_size_mb around 19,600 MiB, got {}",
        model.gguf_size_mb
    );
    assert_eq!(model.num_layers, 40);

    let server = ClusterNodeCapability {
        node_id: "node-serverpc".into(),
        host_name: "ServerPC".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        gpu_bw_gbps: Some(1008.0),
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        ..ClusterNodeCapability::default()
    };
    let host = ClusterNodeCapability {
        node_id: "node-desktop-ug77e1i".into(),
        host_name: "DESKTOP-UG77E1I".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 16_303,
        vram_free_mb: 15_600,
        ram_total_mb: 31_860,
        ram_free_mb: 17_200,
        gpu_bw_gbps: Some(960.0),
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        ..ClusterNodeCapability::default()
    };

    let plan = plan_training_round(
        "sess-live-dual",
        1,
        "http://192.168.137.1:11438",
        &[server, host.clone()],
        &model,
        16,
        32,
        Vec::new(),
        2048,
        8,
        20,
        1000,
        &BTreeMap::new(),
    );

    assert!(!plan.solo_mode, "Dual-GPU cluster must not fall back to solo_mode");
    let p_srv = plan.participants.iter().find(|p| p.node_id == "node-serverpc").unwrap();
    let p_host = plan.participants.iter().find(|p| p.node_id == "node-desktop-ug77e1i").unwrap();

    assert!(
        matches!(p_srv.fit.tier, TrainingTier::FullGpu | TrainingTier::CpuOffload),
        "ServerPC must be FullGpu or CpuOffload, got {:?}",
        p_srv.fit.tier
    );
    assert_eq!(
        p_host.fit.tier,
        TrainingTier::CpuOffload,
        "RTX 5080 must be Tier-2 CpuOffload (NEVER SoloExcluded), reason: {}",
        p_host.fit.reason
    );
    assert!(
        (16..=20).contains(&p_host.fit.offload_layers),
        "Expected 16..=20 offloaded layers out of 40, got {}",
        p_host.fit.offload_layers
    );
    assert!(p_host.fit.offload_embedding);
    assert!(p_host.fit.unsloth_tiled_mlp);
    assert_eq!(p_host.fit.max_seq_len, 1536);
    assert!(
        (0.35..=0.45).contains(&p_host.shard_ratio),
        "Expected RTX 5080 Round-1 shard ratio in 35-45%, got {:.3}",
        p_host.shard_ratio
    );
    assert!(matches!(p_srv.work_unit, WorkUnitSpec::TrainShard { .. }));
    assert!(matches!(p_host.work_unit, WorkUnitSpec::TrainShard { .. }));

    // Also confirm 14 GB free RAM edge case still qualifies as Tier-2 CpuOffload
    let mut host_low_free = host;
    host_low_free.ram_free_mb = 14_000;
    let fit_low = classify_node_training_fit(&host_low_free, &model, 16, 1536, 8);
    assert_eq!(fit_low.tier, TrainingTier::CpuOffload);
}

#[test]
fn wired_worker_without_rpc_or_llama_ready_gets_standby_and_solo_pool() {
    let primary = ClusterNodeCapability {
        node_id: "srv".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 24_467,
        ram_total_mb: 65_536,
        link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        llama_cpp_ready: true,
        rpc_server_ready: true,
        ..ClusterNodeCapability::default()
    };
    let unready_worker = ClusterNodeCapability {
        node_id: "host-16gb".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 16_303,
        ram_total_mb: 65_536,
        link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.2".into(),
        llama_cpp_ready: false,
        rpc_server_ready: false,
        ..ClusterNodeCapability::default()
    };

    // Case 1: Oversized model (!fits_primary_solo) + unready wired worker -> Solo + Standby (never RpcBackbone)
    let oversized_plan = plan_inference_pool(
        1,
        "192.168.137.1",
        "secret-token-12345678901234567890",
        &primary,
        std::slice::from_ref(&unready_worker),
        "big-model",
        "digest-big",
        32_000,
        2_048,
        4,
        16_384,
    );
    assert_eq!(oversized_plan.pool_mode, InferencePoolMode::Solo);
    assert!(oversized_plan.rpc_endpoints.is_empty());
    assert!(oversized_plan.router_payload.workers.is_empty());
    let host_assignment = oversized_plan
        .assignments
        .iter()
        .find(|a| a.node_id == "host-16gb")
        .expect("unready worker must receive explicit Standby assignment");
    assert_eq!(host_assignment.role, InferenceRole::Offline);
    assert_eq!(host_assignment.work_unit, WorkUnitSpec::Standby);

    // Case 2: Model fits primary solo + unready wired worker -> Solo + Standby (never SlotWorker)
    let fits_plan = plan_inference_pool(
        2,
        "192.168.137.1",
        "secret-token-12345678901234567890",
        &primary,
        std::slice::from_ref(&unready_worker),
        "small-model",
        "digest-small",
        19_400,
        1_500,
        4,
        16_384,
    );
    assert_eq!(fits_plan.pool_mode, InferencePoolMode::Solo);
    assert!(fits_plan.router_payload.workers.is_empty());
    let host_fits_assignment = fits_plan
        .assignments
        .iter()
        .find(|a| a.node_id == "host-16gb")
        .expect("unready worker must receive explicit Standby assignment");
    assert_eq!(host_fits_assignment.role, InferenceRole::Offline);
    assert_eq!(host_fits_assignment.work_unit, WorkUnitSpec::Standby);

    // Case 3: Once rpc_server_ready is true on wired worker, oversized model assigns RpcBackbone
    let mut rpc_ready_worker = unready_worker.clone();
    rpc_ready_worker.rpc_server_ready = true;
    let rpc_plan = plan_inference_pool(
        3,
        "192.168.137.1",
        "secret-token-12345678901234567890",
        &primary,
        &[rpc_ready_worker],
        "big-model",
        "digest-big",
        32_000,
        2_048,
        4,
        16_384,
    );
    assert_eq!(rpc_plan.pool_mode, InferencePoolMode::WiredRpc);
    assert_eq!(rpc_plan.rpc_endpoints.len(), 1);
    let rpc_assignment = rpc_plan
        .assignments
        .iter()
        .find(|a| a.node_id == "host-16gb")
        .unwrap();
    assert_eq!(rpc_assignment.role, InferenceRole::RpcBackend);
    assert!(matches!(rpc_assignment.work_unit, WorkUnitSpec::RpcBackbone { .. }));

    // Case 4: Wired worker with llama_cpp_ready=true, rpc_server_ready=false, and >=65% VRAM gets SlotWorker
    let mut slot_only_worker = unready_worker;
    slot_only_worker.vram_total_mb = 32_768;
    slot_only_worker.llama_cpp_ready = true;
    slot_only_worker.rpc_server_ready = false;
    let slot_plan = plan_inference_pool(
        4,
        "192.168.137.1",
        "secret-token-12345678901234567890",
        &primary,
        &[slot_only_worker],
        "big-model",
        "digest-big",
        32_000,
        2_048,
        4,
        16_384,
    );
    assert_eq!(slot_plan.pool_mode, InferencePoolMode::ParallelSlots);
    assert!(slot_plan.rpc_endpoints.is_empty());
    let slot_assignment = slot_plan
        .assignments
        .iter()
        .find(|a| a.node_id == "host-16gb")
        .unwrap();
    assert_eq!(slot_assignment.role, InferenceRole::SlotWorker);
    assert!(matches!(slot_assignment.work_unit, WorkUnitSpec::SlotWorker { .. }));
}

#[test]
fn multi_pcie_expansion_cpu_helper_pipeline_stages_and_cohort_cap() {
    let model = ModelArchitectureSpec {
        model_tag: "qwen4-35b-a3b:iq4xs".into(),
        model_digest: "d35b".into(),
        param_count_b: 35.0,
        active_param_count_b: 3.0,
        num_layers: 40,
        hidden_size: 2048,
        intermediate_size: 1024,
        num_experts: 128,
        active_experts: 8,
        vocab_size: 151_936,
        quant_bits: 4.0,
        gguf_size_mb: 19_400,
    };
    let dual_gpu_host = ClusterNodeCapability {
        node_id: "rig".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 40_960,
        vram_free_mb: 39_000,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        training_venv_ready: true,
        unsloth_available: true,
        gpus: vec![
            crate::cluster::models::GpuDeviceSpec {
                index: 0,
                name: "GPU0".into(),
                vram_total_mb: 24_576,
                vram_free_mb: 23_500,
                mem_bw_gbps: 900.0,
                ..Default::default()
            },
            crate::cluster::models::GpuDeviceSpec {
                index: 1,
                name: "GPU1".into(),
                vram_total_mb: 16_384,
                vram_free_mb: 15_500,
                mem_bw_gbps: 700.0,
                ..Default::default()
            },
        ],
        ..ClusterNodeCapability::default()
    };
    let cpu_helper = ClusterNodeCapability {
        node_id: "cpu-box".into(),
        role: "node".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 0,
        ram_total_mb: 32_768,
        ram_free_mb: 24_000,
        ..ClusterNodeCapability::default()
    };
    let expanded = expand_discrete_compute_devices(&[dual_gpu_host.clone(), cpu_helper.clone()]);
    assert_eq!(expanded.len(), 3);
    assert_eq!(expanded[0].gpu_device_index, Some(0));
    assert_eq!(expanded[1].gpu_device_index, Some(1));

    let cpu_fit = classify_node_training_fit(&cpu_helper, &model, 16, 1024, 8);
    assert_eq!(cpu_fit.tier, TrainingTier::EvalOffload);

    // Asymmetric pipeline stages sum cleanly to total layers with embed on 0 and lm_head on last.
    let s0 = &expanded[0];
    let s1 = &expanded[1];
    let stages = plan_pipeline_stages(&[s0, s1], &model, "192.168.137.1", 29500, 0);
    assert_eq!(stages.len(), 2);
    assert_eq!(stages[0].layer_start, 0);
    assert_eq!(stages[1].layer_end, 40);
    assert_eq!(stages[0].layer_end, stages[1].layer_start);
    assert!(stages[0].has_embed && !stages[0].has_lm_head);
    assert!(!stages[1].has_embed && stages[1].has_lm_head);
    assert!(stages[0].layer_end > 20, "24GB GPU must receive more layers than 16GB GPU");

    // EMA 1e-5 floor (no longer clamped to 0.01)
    let slow = update_ema_samples_per_sec(None, 0.0005, 0.35);
    assert!((slow - 0.0005).abs() < 1e-9);
    assert_eq!(update_ema_samples_per_sec(None, 1e-9, 0.35), MIN_EMA_SAMPLES_PER_SEC);
}

#[test]
fn warm_training_nodes_keep_tiers_and_hamilton_steps_without_self_demotion() {
    let model = ModelArchitectureSpec {
        model_tag: "qwen4-35b-a3b:iq4xs".into(),
        model_digest: "d35b".into(),
        param_count_b: 35.0,
        active_param_count_b: 3.0,
        num_layers: 40,
        hidden_size: 2048,
        intermediate_size: 1024,
        num_experts: 128,
        active_experts: 8,
        vocab_size: 151_936,
        quant_bits: 4.0,
        gguf_size_mb: 19_400,
    };
    let server = ClusterNodeCapability {
        node_id: "node-serverpc".into(),
        host_name: "ServerPC".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 24_576,
        vram_free_mb: 2_200,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        gpu_bw_gbps: Some(1008.0),
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        link_class: WireLinkClass::EthernetDirect,
        ..ClusterNodeCapability::default()
    };
    let host = ClusterNodeCapability {
        node_id: "node-desktop-ug77e1i".into(),
        host_name: "DESKTOP-UG77E1I".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 16_303,
        vram_free_mb: 2_400,
        ram_total_mb: 31_860,
        ram_free_mb: 17_200,
        gpu_bw_gbps: Some(960.0),
        training_venv_ready: true,
        unsloth_available: true,
        llama_cpp_ready: true,
        link_class: WireLinkClass::EthernetDirect,
        ..ClusterNodeCapability::default()
    };
    let mut warm = BTreeSet::new();
    warm.insert("node-serverpc".to_string());
    warm.insert("node-desktop-ug77e1i".to_string());
    let opts = RoundPlanOptions {
        parallelism_mode: ParallelismMode::DataParallel,
        warm_training_nodes: warm,
        pipeline_stage0_supported: false,
        ..RoundPlanOptions::default()
    };
    let plan = plan_training_round_with_options(
        "sess-warm",
        2,
        "http://192.168.137.1:11438",
        &[server, host],
        &model,
        16,
        32,
        Vec::new(),
        2048,
        8,
        20,
        1000,
        &BTreeMap::new(),
        &opts,
    );
    assert!(!plan.solo_mode);
    let p_srv = plan
        .participants
        .iter()
        .find(|p| p.node_id == "node-serverpc")
        .unwrap();
    let p_host = plan
        .participants
        .iter()
        .find(|p| p.node_id == "node-desktop-ug77e1i")
        .unwrap();
    assert_eq!(
        p_srv.fit.tier,
        TrainingTier::FullGpu,
        "warm ServerPC must stay FullGpu, got {:?} ({})",
        p_srv.fit.tier,
        p_srv.fit.reason
    );
    assert_eq!(
        p_host.fit.tier,
        TrainingTier::CpuOffload,
        "warm Host PC must stay CpuOffload (never EvalOffload), got {:?} ({})",
        p_host.fit.tier,
        p_host.fit.reason
    );
    assert!(p_srv.assigned_steps >= 1 && p_host.assigned_steps >= 1);
    let target_steps = 1000u32 / 8u32;
    assert_eq!(p_srv.assigned_steps + p_host.assigned_steps, target_steps);
    assert!(
        p_srv.shard_ratio > 0.2 && p_srv.shard_ratio < 0.8,
        "server shard_ratio out of range: {}",
        p_srv.shard_ratio
    );
    assert!(
        p_host.shard_ratio > 0.2 && p_host.shard_ratio < 0.8,
        "host shard_ratio out of range: {}",
        p_host.shard_ratio
    );
}

#[test]
fn auto_parallelism_gates_pipeline_on_stage0_support() {
    let model = ModelArchitectureSpec {
        model_tag: "qwen4-35b-a3b:iq4xs".into(),
        model_digest: "d35b".into(),
        param_count_b: 35.0,
        active_param_count_b: 3.0,
        num_layers: 40,
        hidden_size: 2048,
        intermediate_size: 1024,
        num_experts: 128,
        active_experts: 8,
        vocab_size: 151_936,
        quant_bits: 4.0,
        gguf_size_mb: 19_400,
    };
    let server = ClusterNodeCapability {
        node_id: "node-serverpc".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        link_class: WireLinkClass::EthernetDirect,
        training_venv_ready: true,
        unsloth_available: true,
        ..ClusterNodeCapability::default()
    };
    let host = ClusterNodeCapability {
        node_id: "node-desktop-ug77e1i".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        vram_total_mb: 16_303,
        vram_free_mb: 15_600,
        ram_total_mb: 31_860,
        ram_free_mb: 17_200,
        link_class: WireLinkClass::EthernetDirect,
        training_venv_ready: true,
        unsloth_available: true,
        ..ClusterNodeCapability::default()
    };
    let nodes = [server, host];

    let dp_plan = plan_training_round_with_options(
        "sess-auto-off",
        1,
        "http://192.168.137.1:11438",
        &nodes,
        &model,
        16,
        32,
        Vec::new(),
        2048,
        8,
        20,
        1000,
        &BTreeMap::new(),
        &RoundPlanOptions {
            parallelism_mode: ParallelismMode::Auto,
            pipeline_stage0_supported: false,
            ..RoundPlanOptions::default()
        },
    );
    assert_eq!(dp_plan.parallelism_mode, ParallelismMode::DataParallel);
    assert!(dp_plan.pipeline_stages.is_empty());

    let pp_plan = plan_training_round_with_options(
        "sess-auto-on",
        1,
        "http://192.168.137.1:11438",
        &nodes,
        &model,
        16,
        32,
        Vec::new(),
        2048,
        8,
        20,
        1000,
        &BTreeMap::new(),
        &RoundPlanOptions {
            parallelism_mode: ParallelismMode::Auto,
            pipeline_stage0_supported: true,
            ..RoundPlanOptions::default()
        },
    );
    assert_eq!(
        pp_plan.parallelism_mode,
        ParallelismMode::PipelineModelParallel
    );
    assert_eq!(pp_plan.pipeline_stages.len(), 2);
}

#[test]
fn mixed_legacy_steps_and_scoped_samples_never_skew_shard_ratio() {
    let model = ModelArchitectureSpec::infer_from_tag_and_bytes("qwen4-35b-a3b:iq4xs", "sha256:mix", 0);
    let nodes = vec![
        ClusterNodeCapability {
            node_id: "node-serverpc".to_string(),
            host_name: "ServerPC".to_string(),
            role: "server".to_string(),
            online: true,
            contribute_hardware: true,
            training_venv_ready: true,
            unsloth_available: true,
            vram_total_mb: 24467,
            vram_free_mb: 2200,
            ram_total_mb: 32768,
            ram_free_mb: 16000,
            ..ClusterNodeCapability::default()
        },
        ClusterNodeCapability {
            node_id: "node-desktop-ug77e1i".to_string(),
            host_name: "DESKTOP-UG77E1I".to_string(),
            role: "host".to_string(),
            online: true,
            contribute_hardware: true,
            training_venv_ready: true,
            unsloth_available: true,
            vram_total_mb: 16303,
            vram_free_mb: 2400,
            ram_total_mb: 32768,
            ram_free_mb: 16000,
            ..ClusterNodeCapability::default()
        },
    ];
    // Reproduces live Run 1 Round 2: ServerPC only had legacy steps/s=0.070, Host had scoped samples/s=0.371.
    let mut legacy_ema = BTreeMap::new();
    legacy_ema.insert("node-serverpc".to_string(), 0.070);
    let mut scoped_ema = BTreeMap::new();
    let host_key = ThroughputMetricKey::new("node-desktop-ug77e1i", &model.model_digest, TrainingTier::CpuOffload);
    scoped_ema.insert(
        host_key,
        NodeThroughputEma {
            ema_samples_per_sec: 0.371,
            ema_steps_per_sec: 0.046,
            ema_tokens_per_sec: 322.9,
            sample_count: 48,
            last_round: 1,
        },
    );
    let mut warm = BTreeSet::new();
    warm.insert("node-serverpc".to_string());
    warm.insert("node-desktop-ug77e1i".to_string());
    let plan = plan_training_round_with_options(
        "sess-mixed-ema",
        2,
        "http://192.168.137.1:11438",
        &nodes,
        &model,
        32,
        16,
        Vec::new(),
        1536,
        8,
        20,
        144,
        &legacy_ema,
        &RoundPlanOptions {
            scoped_ema,
            warm_training_nodes: warm,
            ..RoundPlanOptions::default()
        },
    );
    let srv = plan.participants.iter().find(|p| p.node_id == "node-serverpc").unwrap();
    let host = plan.participants.iter().find(|p| p.node_id == "node-desktop-ug77e1i").unwrap();
    assert_eq!(srv.weight_source, "cohort_prior");
    assert!(
        srv.shard_ratio > host.shard_ratio && host.shard_ratio < 0.50,
        "ServerPC must not be starved by mixed steps/s vs samples/s: srv={} host={}",
        srv.shard_ratio,
        host.shard_ratio
    );
}

#[test]
fn pipeline_master_addr_prefers_explicit_then_direct_ethernet_then_lan_before_loopback() {
    let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
        "qwen4-35b-a3b:iq4xs",
        "sha256:ppmaster",
        19_400 * 1024 * 1024,
    );
    let server_direct = ClusterNodeCapability {
        node_id: "node-serverpc".into(),
        role: "server".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 24_467,
        vram_free_mb: 23_500,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        all_cluster_ips: vec!["192.168.1.50".into(), "192.168.137.1".into()],
        ..ClusterNodeCapability::default()
    };
    let host_direct = ClusterNodeCapability {
        node_id: "node-desktop-ug77e1i".into(),
        role: "host".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 16_303,
        vram_free_mb: 15_600,
        ram_total_mb: 31_860,
        ram_free_mb: 17_200,
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.2".into(),
        ..ClusterNodeCapability::default()
    };

    // 1. Explicit opts.master_addr wins first
    let plan_explicit = plan_training_round_with_options(
        "sess-pp-1",
        1,
        "http://127.0.0.1:11438",
        &[server_direct.clone(), host_direct.clone()],
        &model,
        32,
        64,
        Vec::new(),
        2048,
        8,
        20,
        100,
        &BTreeMap::new(),
        &RoundPlanOptions {
            parallelism_mode: ParallelismMode::Auto,
            pipeline_stage0_supported: true,
            master_addr: Some("10.0.0.9".into()),
            master_port: Some(29555),
            ..RoundPlanOptions::default()
        },
    );
    assert_eq!(plan_explicit.parallelism_mode, ParallelismMode::PipelineModelParallel);
    assert_eq!(plan_explicit.pipeline_stages.len(), 2);
    assert_eq!(plan_explicit.pipeline_stages[0].master_addr, "10.0.0.9");
    assert_eq!(plan_explicit.pipeline_stages[1].master_addr, "10.0.0.9");
    assert_eq!(plan_explicit.pipeline_stages[0].master_port, 29555);

    // 2. Without opts.master_addr, prefers Stage-0 Direct Ethernet IP over loopback/LAN
    let mut server_switch_with_direct = server_direct.clone();
    server_switch_with_direct.link_class = WireLinkClass::EthernetSwitch;
    server_switch_with_direct.preferred_ip = "192.168.1.50".into();
    let plan_direct = plan_training_round_with_options(
        "sess-pp-2",
        1,
        "http://127.0.0.1:11438",
        &[server_switch_with_direct, host_direct.clone()],
        &model,
        32,
        64,
        Vec::new(),
        2048,
        8,
        20,
        100,
        &BTreeMap::new(),
        &RoundPlanOptions {
            parallelism_mode: ParallelismMode::Auto,
            pipeline_stage0_supported: true,
            ..RoundPlanOptions::default()
        },
    );
    assert_eq!(plan_direct.parallelism_mode, ParallelismMode::PipelineModelParallel);
    assert_eq!(plan_direct.pipeline_stages[0].master_addr, "192.168.137.1");

    // 3. Only falls back to 127.0.0.1 when no LAN IP exists anywhere
    let mut server_no_ip = server_direct;
    server_no_ip.preferred_ip = "127.0.0.1".into();
    server_no_ip.all_cluster_ips.clear();
    let plan_loopback = plan_training_round_with_options(
        "sess-pp-3",
        1,
        "http://127.0.0.1:11438",
        &[server_no_ip, host_direct],
        &model,
        32,
        64,
        Vec::new(),
        2048,
        8,
        20,
        100,
        &BTreeMap::new(),
        &RoundPlanOptions {
            parallelism_mode: ParallelismMode::Auto,
            pipeline_stage0_supported: true,
            ..RoundPlanOptions::default()
        },
    );
    assert_eq!(plan_loopback.parallelism_mode, ParallelismMode::PipelineModelParallel);
    assert_eq!(plan_loopback.pipeline_stages[0].master_addr, "127.0.0.1");
}

#[test]
fn wired_pipeline_1f1b_statically_blocks_wifi_including_multigpu_wifi_and_cold_peers() {
    let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
        "qwen4-35b-a3b:iq4xs",
        "d35b",
        20 * 1024 * 1024 * 1024,
    );
    let server_wired = ClusterNodeCapability {
        node_id: "node-serverpc".into(),
        role: "server".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        ..ClusterNodeCapability::default()
    };
    // Remote multi-GPU Wi-Fi peer with gpu_device_index = Some(0) (regression test for L1407 bug!)
    let remote_multigpu_wifi = ClusterNodeCapability {
        node_id: "wifi-multigpu#gpu0".into(),
        role: "host".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 24_576,
        vram_free_mb: 23_500,
        ram_total_mb: 65_536,
        ram_free_mb: 48_000,
        gpu_device_index: Some(0),
        link_class: WireLinkClass::LanWifi,
        preferred_ip: "192.168.1.44".into(),
        estimated_bandwidth_mbps: 300.0,
        ..ClusterNodeCapability::default()
    };
    let mut cold_wired = server_wired.clone();
    cold_wired.node_id = "wired-cold".into();
    cold_wired.role = "host".into();
    cold_wired.preferred_ip = "192.168.137.2".into();
    cold_wired.warm_ready = Some(false);

    assert!(!is_local_coordinator_node(&remote_multigpu_wifi));
    assert!(!is_wired_core_eligible(&remote_multigpu_wifi));

    // Smart constructor rejects Wi-Fi even with gpu_device_index == Some(0)
    assert!(WiredPipeline1F1B::try_new(
        &[&server_wired, &remote_multigpu_wifi],
        &model,
        "192.168.137.1",
        29500,
        0,
        &BTreeSet::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .is_err());

    // Smart constructor rejects cold-loading wired peer until warm_ready
    assert!(WiredPipeline1F1B::try_new(
        &[&server_wired, &cold_wired],
        &model,
        "192.168.137.1",
        29500,
        0,
        &BTreeSet::new(),
        &BTreeMap::new(),
        &BTreeMap::new(),
    )
    .is_err());

    // Forced PipelineModelParallel with 1 wired + 1 multi-GPU Wi-Fi MUST NEVER put Wi-Fi in 1F1B
    let plan = plan_training_round_with_options(
        "sess-no-wifi-pp",
        1,
        "http://192.168.137.1:11438",
        &[server_wired, remote_multigpu_wifi],
        &model,
        16,
        32,
        Vec::new(),
        2048,
        8,
        20,
        80,
        &BTreeMap::new(),
        &RoundPlanOptions {
            parallelism_mode: ParallelismMode::PipelineModelParallel,
            pipeline_stage0_supported: true,
            ..RoundPlanOptions::default()
        },
    );
    assert!(plan.pipeline_stages.is_empty(), "Wi-Fi must never enter 1F1B pipeline_stages");
    let wifi_p = plan.participants.iter().find(|p| p.node_id == "wifi-multigpu#gpu0").unwrap();
    assert_eq!(wifi_p.sync_coupling, SyncCoupling::BoundedAsyncWifi);
    assert!(wifi_p.is_async_replica);
}

#[test]
fn hybrid_2_wired_plus_wifi_keeps_1f1b_routes_per_peer_urls_protects_rank_and_dpo_offload() {
    let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
        "qwen4-35b-a3b:iq4xs",
        "d35b",
        20 * 1024 * 1024 * 1024,
    );
    let server_wired = ClusterNodeCapability {
        node_id: "node-serverpc".into(),
        role: "server".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        ..ClusterNodeCapability::default()
    };
    let host_wired = ClusterNodeCapability {
        node_id: "node-wired-2".into(),
        role: "host".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 16_384,
        vram_free_mb: 15_600,
        ram_total_mb: 32_768,
        ram_free_mb: 24_000,
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.2".into(),
        ..ClusterNodeCapability::default()
    };
    let wifi_gpu = ClusterNodeCapability {
        node_id: "node-wifi-rtx".into(),
        role: "host".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 16_384,
        vram_free_mb: 15_600,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        link_class: WireLinkClass::LanWifi,
        preferred_ip: "192.168.1.44".into(),
        estimated_bandwidth_mbps: 250.0,
        supported_delta_formats: vec!["safetensors+zstd".into(), "safetensors".into()],
        ..ClusterNodeCapability::default()
    };
    let wifi_cpu_eval = ClusterNodeCapability {
        node_id: "node-wifi-cpu".into(),
        role: "host".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: false,
        vram_total_mb: 0,
        vram_free_mb: 0,
        ram_total_mb: 32_768,
        ram_free_mb: 24_000,
        link_class: WireLinkClass::LanWifi,
        preferred_ip: "192.168.1.55".into(),
        estimated_bandwidth_mbps: 150.0,
        ..ClusterNodeCapability::default()
    };

    let mut peer_base_urls = BTreeMap::new();
    peer_base_urls.insert("node-wired-2".into(), "http://192.168.137.1:11438".into());
    peer_base_urls.insert("node-wifi-rtx".into(), "http://192.168.1.10:11438".into());
    peer_base_urls.insert("node-wifi-cpu".into(), "http://192.168.1.10:11438".into());

    for mode in [ParallelismMode::Auto, ParallelismMode::Hybrid] {
        let plan = plan_training_round_with_options(
            "sess-hybrid",
            1,
            "http://192.168.137.1:11438",
            &[
                server_wired.clone(),
                host_wired.clone(),
                wifi_gpu.clone(),
                wifi_cpu_eval.clone(),
            ],
            &model,
            32,
            64,
            Vec::new(),
            2048,
            8,
            20,
            160,
            &BTreeMap::new(),
            &RoundPlanOptions {
                parallelism_mode: mode,
                pipeline_stage0_supported: true,
                peer_base_urls: peer_base_urls.clone(),
                ..RoundPlanOptions::default()
            },
        );
        assert_eq!(plan.parallelism_mode, ParallelismMode::Hybrid);
        assert_eq!(plan.pipeline_stages.len(), 2);
        assert!(plan.pipeline_stages.iter().all(|s| s.node_id != "node-wifi-rtx"));
        assert_eq!(plan.lora_r, 32, "wired core lora_r must stay protected at 32");

        let p_wifi = plan.participants.iter().find(|p| p.node_id == "node-wifi-rtx").unwrap();
        assert_eq!(p_wifi.sync_coupling, SyncCoupling::BoundedAsyncWifi);
        assert!(p_wifi.is_async_replica);
        match &p_wifi.work_unit {
            WorkUnitSpec::TrainShard {
                sync_coupling,
                async_replica,
                max_staleness,
                preferred_delta_format,
                overlap_upload,
                coordinator_base_url,
                shard_url,
                ..
            } => {
                assert_eq!(*sync_coupling, SyncCoupling::BoundedAsyncWifi);
                assert!(*async_replica);
                assert_eq!(*max_staleness, Some(DEFAULT_MAX_ASYNC_STALENESS));
                assert_eq!(preferred_delta_format.as_deref(), Some("safetensors+zstd"));
                assert!(*overlap_upload);
                assert_eq!(coordinator_base_url.as_deref(), Some("http://192.168.1.10:11438"));
                assert!(shard_url.starts_with("http://192.168.1.10:11438/"));
            }
            other => panic!("expected TrainShard for Wi-Fi GPU, got {other:?}"),
        }

        let p_eval = plan.participants.iter().find(|p| p.node_id == "node-wifi-cpu").unwrap();
        match &p_eval.work_unit {
            WorkUnitSpec::TrainEvalOffload {
                task_kinds,
                coordinator_base_url,
                ..
            } => {
                assert!(task_kinds.iter().any(|k| k == "dpo_scoring"));
                assert!(task_kinds.iter().any(|k| k == "anchor_eval"));
                assert!(task_kinds.iter().any(|k| k == "grpo_rollout"));
                assert_eq!(coordinator_base_url.as_deref(), Some("http://192.168.1.10:11438"));
            }
            other => panic!("expected TrainEvalOffload, got {other:?}"),
        }
    }

    // Existing-core rank protection: tiny GPU with max_safe_lora_r < (wired_min_r/2).max(4)
    // must demote to EvalOffload so wired core keeps full lora_r=64!
    let mut big_model = model.clone();
    big_model.hidden_size = 8192;
    big_model.num_layers = 64;
    big_model.param_count_b = 35.0;
    let mut big_wired = server_wired;
    big_wired.vram_total_mb = 49_152;
    big_wired.vram_free_mb = 46_000;
    let mut tiny_wifi = wifi_gpu;
    tiny_wifi.node_id = "node-wifi-tiny".into();
    tiny_wifi.vram_total_mb = 4_096;
    tiny_wifi.vram_free_mb = 3_600;
    tiny_wifi.ram_total_mb = 131_072;
    tiny_wifi.ram_free_mb = 110_000;
    tiny_wifi.unsloth_available = false;
    let tiny_r = compute_max_safe_lora_r(&tiny_wifi, &big_model, 64, 2048);
    let wired_r = compute_max_safe_lora_r(&big_wired, &big_model, 64, 2048);
    assert!(
        tiny_r < (wired_r / 2).max(4),
        "test setup invariant: tiny_r={tiny_r} must be < floor={}",
        (wired_r / 2).max(4)
    );
    let rank_plan = plan_training_round_with_options(
        "sess-rank-protect",
        1,
        "http://192.168.137.1:11438",
        &[big_wired, tiny_wifi],
        &big_model,
        64,
        128,
        Vec::new(),
        2048,
        8,
        20,
        100,
        &BTreeMap::new(),
        &RoundPlanOptions::default(),
    );
    assert_eq!(rank_plan.lora_r, wired_r, "tiny Wi-Fi GPU must never collapse wired core lora_r");
    let tiny_p = rank_plan.participants.iter().find(|p| p.node_id == "node-wifi-tiny").unwrap();
    assert_eq!(tiny_p.fit.tier, TrainingTier::EvalOffload);
    assert!(
        tiny_p.auto_rerouted_reason.as_deref().unwrap_or("").contains("rank_protection"),
        "expected rank_protection reason, got {:?}",
        tiny_p.auto_rerouted_reason
    );
}

#[test]
fn compute_x_vram_pipeline_split_balances_fast_16gb_vs_slow_24gb() {
    let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
        "qwen4-35b-a3b:iq4xs",
        "d35b",
        20 * 1024 * 1024 * 1024,
    );
    let slow_24g = ClusterNodeCapability {
        node_id: "slow-24g".into(),
        role: "server".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        gpu_bw_gbps: Some(360.0),
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        ..ClusterNodeCapability::default()
    };
    let fast_16g = ClusterNodeCapability {
        node_id: "fast-16g".into(),
        role: "host".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        vram_total_mb: 16_384,
        vram_free_mb: 15_600,
        ram_total_mb: 32_768,
        ram_free_mb: 24_000,
        gpu_bw_gbps: Some(1008.0),
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.2".into(),
        ..ClusterNodeCapability::default()
    };
    let mut ema = BTreeMap::new();
    ema.insert("slow-24g".to_string(), 1.0);
    ema.insert("fast-16g".to_string(), 3.0);

    let pp = WiredPipeline1F1B::try_new(
        &[&slow_24g, &fast_16g],
        &model,
        "192.168.137.1",
        29500,
        0,
        &BTreeSet::new(),
        &BTreeMap::new(),
        &ema,
    )
    .expect("wired 1F1B plan");
    let s0_layers = pp.stages[0].layer_end - pp.stages[0].layer_start;
    let s1_layers = pp.stages[1].layer_end - pp.stages[1].layer_start;
    assert_eq!(s0_layers + s1_layers, model.num_layers);
    // Under VRAM-only split (24:16), fast-16g would only get ~40% of layers; under compute x VRAM
    // split (3:1 compute speed up to VRAM ceiling), fast-16g gets strictly more than 45% of layers!
    assert!(
        s1_layers as f64 > (model.num_layers as f64) * 0.45,
        "expected compute-balanced fast-16g to get >45% of {} layers, got s0={s0_layers}, s1={s1_layers}",
        model.num_layers
    );
}

#[test]
fn invariant_0_monotonic_speedup_admission_across_all_4_modes() {
    let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
        "qwen2.5:7b",
        "d7b",
        5 * 1024 * 1024 * 1024,
    );
    let fast_coord = ClusterNodeCapability {
        node_id: "coord-fast".into(),
        role: "server".into(),
        online: true,
        contribute_hardware: true,
        training_venv_ready: true,
        unsloth_available: true,
        vram_total_mb: 24_576,
        vram_free_mb: 23_800,
        ram_total_mb: 65_536,
        ram_free_mb: 50_000,
        gpu_bw_gbps: Some(1008.0),
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.137.1".into(),
        ..ClusterNodeCapability::default()
    };
    let mut cold_syncing = fast_coord.clone();
    cold_syncing.node_id = "peer-syncing".into();
    cold_syncing.role = "host".into();
    cold_syncing.preferred_ip = "192.168.137.2".into();
    cold_syncing.worker_phase = WorkerPhase::SyncingModel;

    let mut cold_loading = fast_coord.clone();
    cold_loading.node_id = "peer-warming".into();
    cold_loading.role = "host".into();
    cold_loading.preferred_ip = "192.168.137.3".into();
    cold_loading.warm_ready = Some(false);

    let mut slow_wired = fast_coord.clone();
    slow_wired.node_id = "peer-slow-wired".into();
    slow_wired.role = "host".into();
    slow_wired.preferred_ip = "192.168.137.4".into();
    slow_wired.gpu_bw_gbps = Some(160.0);

    let mut slow_wifi = fast_coord.clone();
    slow_wifi.node_id = "peer-slow-wifi".into();
    slow_wifi.role = "host".into();
    slow_wifi.link_class = WireLinkClass::LanWifi;
    slow_wifi.preferred_ip = "192.168.1.90".into();
    slow_wifi.measured_goodput_mbps = Some(8.0); // < 15 Mbps -> Tier3Offload

    let mut ema = BTreeMap::new();
    ema.insert("coord-fast".into(), 10.0);
    ema.insert("peer-slow-wired".into(), 0.7); // t_peer_min = 8/0.7 = 11.4s > 1.05 * (56/10 = 5.6s), <= 3*5.6*1.05 = 17.6s -> BoundedAsync

    for mode in [
        ParallelismMode::Auto,
        ParallelismMode::DataParallel,
        ParallelismMode::PipelineModelParallel,
        ParallelismMode::Hybrid,
    ] {
        let plan = plan_training_round_with_options(
            "sess-mono",
            1,
            "http://192.168.137.1:11438",
            &[
                fast_coord.clone(),
                cold_syncing.clone(),
                cold_loading.clone(),
                slow_wired.clone(),
                slow_wifi.clone(),
            ],
            &model,
            16,
            32,
            Vec::new(),
            2048,
            8,
            8,
            64,
            &ema,
            &RoundPlanOptions {
                parallelism_mode: mode,
                pipeline_stage0_supported: true,
                ..RoundPlanOptions::default()
            },
        );

        // (a) SyncingModel peer is excluded from sync barrier & 1F1B in ALL 4 modes
        let p_sync = plan.participants.iter().find(|p| p.node_id == "peer-syncing").unwrap();
        assert_eq!(p_sync.fit.tier, TrainingTier::SoloExcluded, "mode={mode:?}");
        assert_ne!(p_sync.sync_coupling, SyncCoupling::SynchronousWired, "mode={mode:?}");

        // (b) Cold warm_ready==Some(false) peer NEVER enters SynchronousWired or 1F1B in ALL 4 modes
        let p_warm = plan.participants.iter().find(|p| p.node_id == "peer-warming").unwrap();
        assert_ne!(p_warm.sync_coupling, SyncCoupling::SynchronousWired, "mode={mode:?}");
        assert!(plan.pipeline_stages.iter().all(|s| s.node_id != "peer-warming"), "mode={mode:?}");

        // (c) Slow wired straggler auto-decouples out of SynchronousWired & 1F1B in ALL 4 modes
        let p_slow = plan.participants.iter().find(|p| p.node_id == "peer-slow-wired").unwrap();
        assert_eq!(p_slow.sync_coupling, SyncCoupling::BoundedAsyncWifi, "mode={mode:?}");
        assert!(p_slow.is_async_replica, "mode={mode:?}");
        assert!(p_slow.auto_rerouted_reason.is_some(), "mode={mode:?}");
        assert!(plan.pipeline_stages.iter().all(|s| s.node_id != "peer-slow-wired"), "mode={mode:?}");

        // (d) Low-goodput (<15 Mbps) Wi-Fi peer routes cleanly to Tier3Offload in ALL 4 modes
        let p_wifi_low = plan.participants.iter().find(|p| p.node_id == "peer-slow-wifi").unwrap();
        assert_eq!(p_wifi_low.fit.tier, TrainingTier::EvalOffload, "mode={mode:?}");
        assert_eq!(p_wifi_low.sync_coupling, SyncCoupling::Tier3Offload, "mode={mode:?}");
    }
}

#[test]
fn inference_pool_supports_wifi_and_lan_pipeline_device_order_and_full_gpu_gating() {
    let primary = ClusterNodeCapability {
        node_id: "server-1".into(),
        host_name: "SERVERPC".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "GPU-24GB".into(),
        vram_total_mb: 24576,
        vram_free_mb: 23000,
        gpu_bw_gbps: Some(672.0),
        link_class: WireLinkClass::LanWifi,
        preferred_ip: "192.168.1.10".into(),
        llama_cpp_ready: true,
        rpc_server_ready: true,
        ..Default::default()
    };
    let wifi_host = ClusterNodeCapability {
        node_id: "host-1".into(),
        host_name: "HOSTPC".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "GPU-16GB-Fast".into(),
        vram_total_mb: 16384,
        vram_free_mb: 14500,
        gpu_bw_gbps: Some(960.0),
        ram_total_mb: 65536,
        link_class: WireLinkClass::LanWifi,
        preferred_ip: "192.168.1.20".into(),
        llama_cpp_ready: true,
        rpc_server_ready: true,
        ..Default::default()
    };

    // 1. Oversized 31 GB model over Wi-Fi+Wi-Fi -> pools via WiredRpc with explicit CUDA0,RPC0 order
    let pp = plan_inference_pool_with_options(
        1,
        "192.168.1.10",
        "tok",
        &primary,
        std::slice::from_ref(&wifi_host),
        "muse-glimmer-1.5:q8_0",
        "sha256-glimmer",
        31_000,
        2048,
        4,
        16384,
        &InferencePoolOptions {
            model_layers: Some(52),
            ..Default::default()
        },
    );
    assert_eq!(pp.pool_mode, InferencePoolMode::WiredRpc);
    assert_eq!(pp.device_order, vec!["CUDA0", "RPC0"]);
    assert_eq!(pp.split_mode.as_deref(), Some("layer"));
    assert_eq!(pp.tensor_split.len(), 2);
    assert!(pp.tensor_split[0] > pp.tensor_split[1], "24GB ServerPC gets larger share than 16GB Display Host");
    assert_eq!(pp.per_node_layers.len(), 2);
    assert_eq!(pp.per_node_layers[0].layer_start, 0);
    assert_eq!(pp.per_node_layers[1].layer_end, 52);
    assert_eq!(pp.node_activities.len(), 2);
    assert!(pp.node_activities[0].precise_activity.contains("Pipeline Stage 1/2"));
    assert!(pp.node_activities[1].precise_activity.contains("Pipeline Stage 2/2"));

    // 2. 18 GB model fits 24GB ServerPC solo, overflows 16GB Host -> partial offload Host MUST NOT outrank ServerPC!
    let partial_gate = plan_inference_pool_with_options(
        2,
        "192.168.1.10",
        "tok",
        &primary,
        std::slice::from_ref(&wifi_host),
        "model-18gb:q6_k",
        "sha256-18gb",
        18_000,
        2048,
        4,
        16384,
        &InferencePoolOptions::default(),
    );
    assert_eq!(partial_gate.pool_mode, InferencePoolMode::ParallelSlots);
    assert_eq!(partial_gate.fastest_primary_node_id.as_deref(), Some("server-1"));
    assert!(partial_gate.router_payload.workers[0].weight < 0.15);

    // 3. Force Pipeline Pool ON forces WiredRpc even on a small 8 GB solo-fit model
    let forced = plan_inference_pool_with_options(
        3,
        "192.168.1.10",
        "tok",
        &primary,
        &[wifi_host],
        "small-8gb:q8_0",
        "sha256-8gb",
        8_000,
        2048,
        4,
        16384,
        &InferencePoolOptions {
            force_pipeline_pool: true,
            model_layers: Some(32),
            ..Default::default()
        },
    );
    assert_eq!(forced.pool_mode, InferencePoolMode::WiredRpc);
    assert_eq!(forced.device_order, vec!["CUDA0", "RPC0"]);
}

#[test]
fn six_mode_matrix_wifi_lan_ethernet_training_and_model_parallelization() {
    use crate::cluster::lease::resolve_lease_ttl_for_link;
    let model = ModelArchitectureSpec::infer_from_tag_and_bytes(
        "qwen4-35b-a3b:iq4xs",
        "sha256-matrix",
        32_034_705_728,
    );

    let links = [
        (WireLinkClass::LanWifi, "192.168.1.29", "192.168.1.28", 350.0, 35u64, SyncCoupling::BoundedAsyncWifi),
        (WireLinkClass::EthernetSwitch, "192.168.1.29", "192.168.1.30", 1000.0, 20u64, SyncCoupling::SynchronousWired),
        (WireLinkClass::EthernetDirect, "192.168.137.1", "192.168.137.2", 2500.0, 20u64, SyncCoupling::SynchronousWired),
    ];

    for (link, server_ip, worker_ip, bw_mbps, expected_ttl, expected_coupling) in links {
        assert_eq!(resolve_lease_ttl_for_link(link, None, 20), expected_ttl);

        let server = ClusterNodeCapability {
            node_id: "server-pc".into(),
            host_name: "ServerPC".into(),
            role: "server".into(),
            online: true,
            contribute_hardware: true,
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            rpc_server_ready: true,
            vram_total_mb: 24_467,
            vram_free_mb: 23_600,
            ram_total_mb: 65_536,
            ram_free_mb: 48_000,
            gpu_name: "RTX PRO 4000 Blackwell".into(),
            gpu_bw_gbps: Some(672.0),
            link_class: link,
            preferred_ip: server_ip.into(),
            estimated_bandwidth_mbps: bw_mbps,
            ..ClusterNodeCapability::default()
        };
        let worker = ClusterNodeCapability {
            node_id: "host-pc".into(),
            host_name: "HostPC".into(),
            role: "host".into(),
            online: true,
            contribute_hardware: true,
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            rpc_server_ready: true,
            rpc_server_port: 50052,
            vram_total_mb: 16_303,
            vram_free_mb: 14_200,
            ram_total_mb: 32_768,
            ram_free_mb: 20_000,
            gpu_name: "NVIDIA GeForce RTX 5080".into(),
            gpu_bw_gbps: Some(960.0),
            link_class: link,
            preferred_ip: worker_ip.into(),
            estimated_bandwidth_mbps: bw_mbps,
            ..ClusterNodeCapability::default()
        };

        // 1. Training mode (Wi-Fi -> BoundedAsyncWifi, LAN/Ethernet -> SynchronousWired)
        let train_plan = plan_training_round_with_options(
            "sess-matrix",
            1,
            &format!("http://{server_ip}:11438"),
            &[server.clone(), worker.clone()],
            &model,
            16,
            32,
            Vec::new(),
            2048,
            8,
            20,
            80,
            &BTreeMap::new(),
            &RoundPlanOptions::default(),
        );
        assert_eq!(train_plan.participants.len(), 2, "Both GPUs must train in {link:?}");
        let w_part = train_plan
            .participants
            .iter()
            .find(|p| p.node_id == "host-pc")
            .expect("worker participant present");
        assert_eq!(w_part.sync_coupling, expected_coupling);
        assert!(
            matches!(
                w_part.work_unit,
                WorkUnitSpec::TrainShard { .. }
                    | WorkUnitSpec::TrainPipelineStage { .. }
                    | WorkUnitSpec::TrainEvalOffload { .. }
            ),
            "Worker must receive active training work unit in {link:?}, got {:?}",
            w_part.work_unit
        );

        // 2. Model Parallelization / Inference Pool (all 3 transports split 30.5 GB model across CUDA0 + RPC0)
        let inf_plan = plan_inference_pool_with_options(
            1,
            server_ip,
            "tok",
            &server,
            std::slice::from_ref(&worker),
            "qwen4-35b-a3b:iq4xs",
            "sha256-matrix",
            30_550,
            2048,
            3,
            32768,
            &InferencePoolOptions {
                model_layers: Some(48),
                ..Default::default()
            },
        );
        assert_eq!(inf_plan.pool_mode, InferencePoolMode::WiredRpc, "Expected WiredRpc in {link:?}");
        assert_eq!(inf_plan.device_order, vec!["CUDA0", "RPC0"]);
        assert_eq!(inf_plan.rpc_endpoints, vec![format!("{worker_ip}:50052")]);
        assert_eq!(inf_plan.split_mode.as_deref(), Some("layer"));
        assert_eq!(inf_plan.tensor_split.len(), 2);
        assert_eq!(inf_plan.per_node_layers.len(), 2);
        assert_eq!(inf_plan.node_activities.len(), 2);
        assert!(inf_plan.node_activities[0].precise_activity.contains("Pipeline Stage 1/2"));
        assert!(inf_plan.node_activities[1].precise_activity.contains("Pipeline Stage 2/2"));
    }
}

#[test]
fn generalized_moe_architectures_size_stage_and_match_drafts_across_all_families() {
    let cases = [
        ("qwen4-35b-a3b:iq4xs", 32_034_705_728u64, 18_000u64, 21_500u64, true),
        ("mixtral:8x7b-q4_k_m", 26_000_000_000u64, 23_000u64, 29_000u64, true),
        ("mixtral:8x22b-iq3_xs", 60_000_000_000u64, 52_000u64, 65_000u64, true),
        ("llama-4-scout-16x17b:q4_k_m", 65_000_000_000u64, 55_000u64, 72_000u64, true),
        ("qwen3-coder-next-80b-a3b:iq4_xs", 46_000_000_000u64, 42_000u64, 48_000u64, true),
        ("glm-4.5-air-106b-a12b:mxfp4", 60_000_000_000u64, 55_000u64, 66_000u64, true),
        ("deepseek-v2-lite-16b-a2.4b:q4_k_m", 10_000_000_000u64, 8_500u64, 11_000u64, true),
        ("gpt-oss-20b:mxfp4", 12_000_000_000u64, 10_500u64, 13_000u64, true),
    ];
    for (tag, bytes, min_mb, max_mb, expect_moe) in cases {
        let spec = ModelArchitectureSpec::infer_from_tag_and_bytes(tag, "sha256:gen", bytes);
        assert_eq!(spec.is_moe(), expect_moe, "is_moe mismatch for {tag}");
        let mb = spec.effective_gguf_size_mb();
        assert!(
            (min_mb..=max_mb).contains(&mb),
            "{tag} expected gguf_mb in [{min_mb}, {max_mb}], got {mb}"
        );
    }

    // Cross-family draft matching works for Mixtral -> Mistral draft & Qwen4 -> Qwen3.5 draft
    let worker = ClusterNodeCapability {
        available_draft_models: vec![
            DraftModelDescriptor {
                tag: "mistral-0.5b:q4_k_m".into(),
                family: "mistral".into(),
                path: "C:\\drafts\\mistral-0.5b.gguf".into(),
                size_mb: 512,
                digest: "sha256:mistral-draft".into(),
            },
            DraftModelDescriptor {
                tag: "qwen3.5-0.8b:q4_k_m".into(),
                family: "qwen3.5".into(),
                path: "C:\\drafts\\qwen35-0.8b.gguf".into(),
                size_mb: 700,
                digest: "sha256:qwen35-draft".into(),
            },
        ],
        ..Default::default()
    };
    let m_draft = find_compatible_draft_model(&worker, "mixtral:8x7b-q4_k_m", None)
        .expect("Mixtral must match Mistral draft");
    assert_eq!(m_draft.tag, "mistral-0.5b:q4_k_m");
    let q_draft = find_compatible_draft_model(&worker, "qwen4-35b-a3b:iq4xs", None)
        .expect("Qwen4 must match Qwen3.5 draft");
    assert_eq!(q_draft.tag, "qwen3.5-0.8b:q4_k_m");
}

#[test]
fn roofline_guard_blocks_auto_speculative_on_hybrid_and_sparse_moe_but_allows_dense() {
    let default_opts = InferencePoolOptions::default();
    let moe_opts = InferencePoolOptions {
        is_moe: true,
        ..Default::default()
    };
    assert!(!speculative_draft_beats_solo("qwen4-35b-a3b:iq4xs", &moe_opts));
    assert!(!speculative_draft_beats_solo("qwen3.5-27b:q4_k_m", &default_opts));
    assert!(!speculative_draft_beats_solo("qwen3-30b-a3b:q4_k_m", &moe_opts));
    assert!(!speculative_draft_beats_solo("deepseek-v2-lite-16b-a2.4b:q4_k_m", &moe_opts));
    assert!(!speculative_draft_beats_solo("glm-4.5-air-106b-a12b:mxfp4", &moe_opts));
    assert!(!speculative_draft_beats_solo("mixtral:8x7b-q4_k_m", &moe_opts));

    // Dense pure-Transformer models remain auto-enabled
    assert!(speculative_draft_beats_solo("qwen3-32b:q4_k_m", &default_opts));
    assert!(speculative_draft_beats_solo("muse-glimmer-1.5:q8_0", &default_opts));
    assert!(speculative_draft_beats_solo("gemma-3-27b:q4_k_m", &default_opts));
    assert!(speculative_draft_beats_solo("llama-3.3-70b:q4_k_m", &default_opts));

    // Explicit manual draft_model_hint override always opts in
    let manual_opts = InferencePoolOptions {
        is_moe: true,
        draft_model_hint: Some("qwen3.5-0.8b".to_string()),
        ..Default::default()
    };
    assert!(speculative_draft_beats_solo("qwen4-35b-a3b:iq4xs", &manual_opts));
}

#[test]
fn five_pc_mixed_link_matrix_achieves_positive_scaling_with_zero_wifi_latency_regression() {
    use crate::cluster::models::DraftModelDescriptor;

    let big_server = ClusterNodeCapability {
        node_id: "server-main".into(),
        host_name: "SERVERPC".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "RTX-5090-32GB".into(),
        vram_total_mb: 32_768,
        vram_free_mb: 31_000,
        ram_total_mb: 131_072,
        gpu_bw_gbps: Some(1_792.0),
        link_class: WireLinkClass::EthernetDirect,
        preferred_ip: "192.168.0.101".into(),
        llama_cpp_ready: true,
        rpc_server_ready: true,
        ..Default::default()
    };

    let make_worker = |id: &str,
                       ip: &str,
                       vram_mb: u64,
                       ram_mb: u64,
                       bw_gbps: f64,
                       link: WireLinkClass,
                       rtt_ms: Option<f64>,
                       has_draft: bool| {
        ClusterNodeCapability {
            node_id: id.into(),
            host_name: id.to_uppercase(),
            role: "host".into(),
            contribute_hardware: true,
            online: true,
            gpu_name: format!("GPU-{}GB", vram_mb / 1024),
            vram_total_mb: vram_mb,
            vram_free_mb: vram_mb.saturating_sub(512),
            ram_total_mb: ram_mb,
            gpu_bw_gbps: Some(bw_gbps),
            link_class: link,
            estimated_bandwidth_mbps: match link {
                WireLinkClass::EthernetDirect => 2500.0,
                WireLinkClass::EthernetSwitch => 1000.0,
                WireLinkClass::LanWifi => if rtt_ms.unwrap_or(14.0) < 10.0 { 700.0 } else { 300.0 },
            },
            preferred_ip: ip.into(),
            llama_cpp_ready: true,
            rpc_server_ready: true,
            available_draft_models: if has_draft {
                vec![DraftModelDescriptor {
                    tag: "deepseek-draft-1.5b:q4_k_m".into(),
                    family: "deepseek".into(),
                    path: "C:\\models\\deepseek-draft-1.5b.gguf".into(),
                    size_mb: 1100,
                    digest: "sha256:ds-draft".into(),
                }]
            } else {
                Vec::new()
            },
            ..Default::default()
        }
    };

    // Scenario A: 5 PCs — 1 Big Server + 1 Direct Ethernet + 2 LAN Switches (2 subnets) + 1 small Wi-Fi Laptop
    // Running oversized DeepSeek-V3 MoE (56 GB): wired peers relieve VRAM via RpcBackbone, while
    // the Wi-Fi laptop NEVER gets placed on serial RpcBackbone (zero Wi-Fi RTT penalty) and instead
    // accelerates asynchronously as DraftHelper!
    let mixed_5 = vec![
        make_worker("pc2-eth-direct", "169.254.10.2", 16_384, 65_536, 960.0, WireLinkClass::EthernetDirect, Some(0.35), false),
        make_worker("pc3-lan-a", "192.168.0.50", 16_384, 65_536, 760.0, WireLinkClass::EthernetSwitch, Some(0.8), false),
        make_worker("pc4-lan-b", "10.0.0.22", 12_288, 32_768, 504.0, WireLinkClass::EthernetSwitch, Some(0.9), false),
        make_worker("pc5-wifi-tiny", "192.168.0.88", 3_072, 16_384, 180.0, WireLinkClass::LanWifi, Some(15.0), true),
    ];
    let plan_mixed = plan_inference_pool_with_options(
        10,
        "192.168.0.101",
        "tok",
        &big_server,
        &mixed_5,
        "deepseek-v3-671b-moe:iq1_s",
        "sha256:dsv3",
        56_000,
        4_096,
        4,
        32_768,
        &InferencePoolOptions {
            model_layers: Some(40),
            is_moe: true,
            ..Default::default()
        },
    );
    assert_eq!(plan_mixed.pool_mode, InferencePoolMode::Hybrid);
    assert!(
        !plan_mixed.rpc_endpoints.iter().any(|ep| ep.starts_with("192.168.0.88:")),
        "Wi-Fi laptop MUST NOT be added to serial MoE RpcBackbone (would add 30ms/tok latency): {:?}",
        plan_mixed.rpc_endpoints
    );
    assert!(
        plan_mixed.rpc_endpoints.len() >= 2,
        "Wired Ethernet peers should pool VRAM to eliminate spill: {:?}",
        plan_mixed.rpc_endpoints
    );
    let wifi_assign = plan_mixed
        .assignments
        .iter()
        .find(|a| a.node_id == "pc5-wifi-tiny")
        .expect("3GB Wi-Fi laptop must be eligible and assigned");
    assert_eq!(
        wifi_assign.role,
        InferenceRole::DraftHelper,
        "3GB Wi-Fi laptop with draft model should accelerate as zero-latency DraftHelper"
    );

    // Scenario B: 5 PCs — ALL Wi-Fi (1 Big Server + 4 Mixed Wi-Fi clients, including tiny 3GB laptop)
    // Solo-fit 14 GB dense model: ALL 4 Wi-Fi helpers contribute positively (1 DraftHelper + 3 SlotWorkers)
    // with ZERO serial RpcBackbone hops and every Wi-Fi SlotWorker weight capped below primary so
    // single-request latency stays identical to solo (0.0 ms network overhead)!
    let all_wifi = vec![
        make_worker("wifi-2-16g", "192.168.0.61", 16_384, 65_536, 960.0, WireLinkClass::LanWifi, Some(12.0), false),
        make_worker("wifi-3-16g", "192.168.0.62", 16_384, 65_536, 672.0, WireLinkClass::LanWifi, Some(14.0), false),
        make_worker("wifi-4-8g", "192.168.0.63", 8_192, 32_768, 360.0, WireLinkClass::LanWifi, Some(16.0), false),
        make_worker("wifi-5-3g", "192.168.0.64", 3_072, 16_384, 180.0, WireLinkClass::LanWifi, Some(18.0), true),
    ];
    let plan_wifi = plan_inference_pool_with_options(
        11,
        "192.168.0.101",
        "tok",
        &big_server,
        &all_wifi,
        "deepseek-r1-14b:q4_k_m",
        "sha256:ds14b",
        10_000,
        2_048,
        4,
        16_384,
        &InferencePoolOptions {
            model_layers: Some(40),
            is_moe: false,
            ..Default::default()
        },
    );
    assert!(plan_wifi.rpc_endpoints.is_empty(), "All-Wi-Fi solo-fit must use 0 serial RPC hops");
    assert_eq!(plan_wifi.pool_mode, InferencePoolMode::Hybrid);
    assert_eq!(
        plan_wifi.draft_assignment.as_ref().map(|d| d.node_id.as_str()),
        Some("wifi-5-3g")
    );
    assert_eq!(
        plan_wifi.router_payload.workers.len(),
        3,
        "Remaining 3 Wi-Fi PCs must all scale parallel slots"
    );
    for rw in &plan_wifi.router_payload.workers {
        assert!(
            rw.weight < plan_wifi.router_payload.primary.weight,
            "Wi-Fi worker {} weight ({}) must stay strictly below primary ({}) for 0ms single-chat latency",
            rw.node_id,
            rw.weight,
            plan_wifi.router_payload.primary.weight
        );
    }

    // Scenario C: 5 PCs — ALL Ethernet (2 LANs + direct cables, 1 Big Server + 4 Ethernet PCs)
    // Oversized 68 GB dense model: pools wired VRAM until model fits, then remaining wired PC becomes SlotWorker!
    let all_eth = vec![
        make_worker("eth-2", "169.254.10.2", 24_576, 65_536, 1_008.0, WireLinkClass::EthernetDirect, Some(0.3), false),
        make_worker("eth-3", "192.168.0.51", 24_576, 65_536, 960.0, WireLinkClass::EthernetSwitch, Some(0.7), false),
        make_worker("eth-4", "10.0.0.52", 16_384, 65_536, 760.0, WireLinkClass::EthernetSwitch, Some(0.8), true),
        make_worker("eth-5", "10.0.0.53", 8_192, 32_768, 448.0, WireLinkClass::EthernetSwitch, Some(0.9), false),
    ];
    let plan_eth = plan_inference_pool_with_options(
        12,
        "192.168.0.101",
        "tok",
        &big_server,
        &all_eth,
        "llama-70b:q4_k_m",
        "sha256:l70b",
        42_000,
        4_096,
        4,
        16_384,
        &InferencePoolOptions {
            model_layers: Some(80),
            is_moe: false,
            ..Default::default()
        },
    );
    // 32GB primary + 24GB eth-2 = 56GB > 46.5GB needed -> ONLY eth-2 needed for RpcBackbone (no pointless extra hops!)
    assert_eq!(plan_eth.rpc_endpoints.len(), 1);
    assert!(plan_eth.rpc_endpoints[0].starts_with("169.254.10.2:"));
    // Remaining Ethernet PCs contribute via SlotWorker without adding serial pipeline hops!
    assert!(
        !plan_eth.router_payload.workers.is_empty(),
        "Surplus Ethernet PCs beyond pooled VRAM need should scale parallel slots"
    );
}

#[test]
fn dsv41_oversized_assigns_remote_moe_vram_tier_to_16gb_and_8gb_workers_without_disk_copy() {
    let server = ClusterNodeCapability {
        node_id: "server-pro4000".into(),
        host_name: "SERVERPC".into(),
        role: "server".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "NVIDIA RTX PRO 4000 Blackwell".into(),
        vram_total_mb: 24_467,
        vram_free_mb: 22_000,
        ram_total_mb: 32_768,
        link_class: WireLinkClass::EthernetSwitch,
        preferred_ip: "192.168.0.101".into(),
        llama_cpp_ready: true,
        rpc_server_ready: true,
        ..Default::default()
    };

    let worker_5080 = ClusterNodeCapability {
        node_id: "worker-5080".into(),
        host_name: "DESKTOP-UG77E1I".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "NVIDIA GeForce RTX 5080".into(),
        vram_total_mb: 16_303,
        vram_free_mb: 14_500,
        ram_total_mb: 32_768,
        free_disk_gb: 100.0, // Way smaller than 465 GB model!
        link_class: WireLinkClass::EthernetSwitch,
        preferred_ip: "192.168.0.49".into(),
        llama_cpp_ready: true,
        rpc_server_ready: true,
        ..Default::default()
    };

    let worker_8gb_wifi = ClusterNodeCapability {
        node_id: "worker-8gb-wifi".into(),
        host_name: "LAPTOP-8GB".into(),
        role: "host".into(),
        contribute_hardware: true,
        online: true,
        gpu_name: "RTX 4060 8GB".into(),
        vram_total_mb: 8_192,
        vram_free_mb: 7_200,
        ram_total_mb: 16_384,
        free_disk_gb: 40.0,
        link_class: WireLinkClass::LanWifi,
        preferred_ip: "192.168.0.55".into(),
        llama_cpp_ready: true,
        rpc_server_ready: true,
        ..Default::default()
    };

    let plan = plan_inference_pool_with_options(
        1,
        "192.168.0.101",
        "tok-dsv41",
        &server,
        &[worker_5080, worker_8gb_wifi],
        "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S",
        "sha256:dsv41",
        477_000, // 465.9 GB oversized MoE
        2_048,
        1,
        8_192,
        &InferencePoolOptions {
            model_layers: Some(40),
            is_moe: true,
            ..Default::default()
        },
    );

    assert_eq!(plan.rpc_endpoints.len(), 2, "Both 16GB wired and 8GB Wi-Fi workers must join Remote MoE VRAM Tier");
    assert!(plan.rpc_endpoints.iter().any(|ep| ep == "192.168.0.49:50052"));
    assert!(plan.rpc_endpoints.iter().any(|ep| ep == "192.168.0.55:50052"));
    for a in plan.assignments.iter().filter(|a| a.node_id != "server-pro4000") {
        assert!(
            matches!(a.work_unit, WorkUnitSpec::RpcBackbone { .. }),
            "Worker {} must get RpcBackbone (zero 465GB disk copy), got {:?}",
            a.node_id,
            a.work_unit
        );
    }
    let w5080_act = plan
        .node_activities
        .iter()
        .find(|n| n.node_id == "worker-5080")
        .expect("worker-5080 activity");
    assert!(
        w5080_act.precise_activity.contains("Remote MoE VRAM Tier"),
        "Expected Remote MoE VRAM Tier label, got: {}",
        w5080_act.precise_activity
    );
}
