pub mod auto_packs;
pub mod cluster;
pub mod confidence_escalation;
pub mod config;
pub mod connectors;
pub mod control_client;
pub mod control_plane;
pub mod diagnostics;
pub mod discovery;
pub mod dpapi;
pub mod engine;
pub mod gguf;
pub mod gguf_catalog;
pub mod github;
pub mod graph_cues;
pub mod graph_engine;
pub mod harnesses;
pub mod hf_downloader;
pub mod http_clients;
pub mod lan_discovery;
pub mod lan_pairing;
pub mod lan_policy;
pub mod models;
pub mod path_guard;
pub mod pricing;
pub mod python_env;
pub mod resilience;
pub mod routing;
pub mod routing_calibration;
pub mod routing_profile;
pub mod schedule;
pub mod server_mode;
pub mod sessions;
pub mod strata;
pub mod telemetry;
pub mod training_advisor;
pub mod usage;

pub use cluster::slot_guard::bind_tuned_tcp_listener;
pub use cluster::{
    build_cluster_router, plan_cluster_training_shards, start_cluster_daemon,
    ClusterActionResponse, ClusterConfig, ClusterMachineRole, ClusterNetworkLinkMode,
    ClusterNodeRole, ClusterStatusSnapshot, ClusterSupervisorState,
    ClusterTrainCheckpointResponse, ClusterTrainDeltaUploadRequest,
    ClusterTrainDeltaUploadResponse, ClusterTrainParticipant, ClusterTrainSyncStrategy,
    ClusterTrainingActionResponse, ClusterTrainingConfig, ClusterTrainingPlan,
    ClusterTrainingPlanRequest, ClusterTrainingStatusSnapshot, ClusterTransportMode,
    ElasticCapability, FastestDrivePolicy, GpuDeviceSpec, LinkClass, MoEModelProfile,
    NetcodeCoordinator, NetcodeTelemetry, NodeHardwareProfile, PeerLinkMetrics, PlacementPlan,
    RooflineEstimate, StorageDriveProfile, TensorOverrideRule, WorkerLease,
};
pub use config::{
    allows_wired_link_local, build_lan_host_binding_with_policy, compute_semantic_hash,
    merge_remote_host_config, resolve_engine_target_mode, with_file_lock, write_atomic_file,
    OfloConfigStore,
};
pub use connectors::{
    contrast_ratio, dynamic_tier1_gap_px, parse_hex_rgb, relative_luminance,
    route_workflow_connectors, ConnectorPolyline, ConnectorRoutePlan, LeadAnchor, Point2D, Rect2D,
    SlotAnchor,
};
pub use control_client::{OfloApiResult, OfloControlClient};
pub use control_plane::{
    build_control_plane_snapshot, ensure_engine_with_self_heal, live_os_machine_name,
    run_real_micro_probe, ControlPlaneEventHub, DaemonProcessSupervisor,
};
pub use diagnostics::{OfloDiagnosticError, OfloErrorCode};
pub use discovery::discover_environment;
pub use engine::{
    apply_jstack_router_connection_env, build_engine_plan, build_engine_plan_with_options,
    build_llama_server_args, connect_host_for_upstream, format_upstream_http_base,
    probe_http_health, resolve_rpc_server_exe, resolve_verifyd_exe, restore_engine_config_backup,
    run_doctor, run_doctor_with_options, stage_model_shards_atomic, start_engine_stack,
    stop_engine_stack, switch_engine_atomic, switch_engine_atomic_with_recovery,
    switch_engine_atomic_with_starter, write_engine_config_with_backup, DoctorCheck, DoctorReport,
    DoctorStatus, EnginePlanOptions, EngineRuntimePlan, EngineStackStartResult, EngineStopResult,
    SwitchEngineOutcome,
};
pub use github::{DeviceFlowPollOutcome, DeviceFlowStartResponse, GitHubAuthService, GitHubCollector};
pub use harnesses::{embedded_registry, EnvPathOverrides, HarnessRegistryService};
pub use gguf_catalog::{
    default_models_dir, inspect_shard_paths_state, parse_split_gguf_filename,
    resolve_configured_model_dirs, scan_gguf_directories, GgufCatalogService,
};
pub use hf_downloader::{inspect_hf_repo, HfDownloadManager, DEFAULT_HF_BASE_URL};
pub use lan_discovery::LanDiscoveryService;
pub use lan_pairing::{LanPairingManager, PairClaimOutcome, PairClaimResult};
pub use lan_policy::{
    check_lan_boundary, check_loopback_only, check_policy_oflo_auth, check_strict_oflo_auth,
    filter_advertisable_peer_ips, LanAddressPolicy,
};
pub use graph_cues::{
    estimate_code_tokens, evaluate_warm_pre_grep, evaluate_warm_pre_read,
    evaluate_warm_session_seed, evaluate_warm_turn_delta, fnv1a_64, normalize_rel_path,
    tokenize_cue_query, CueLink, CueQueryHit, CueSurface, CueSymbol, CueTier, FileCentrality,
    FileCueRecord, GraphCueReader, GraphCueStats, NetTokenDecision, NetTokenGate, SessionRoiLedger,
    SessionRoiState, FNV1A_64_OFFSET, FNV1A_64_PRIME, GCUE_FLAG_SIDECAR_MERGED, GCUE_HEADER_SIZE,
    GCUE_MAGIC, GCUE_VERSION,
};
pub use models::*;
pub use path_guard::{is_sensitive_write_path, restrict_owner_only_file, write_owner_only_file};
pub use pricing::ModelPricingService;
pub use resilience::{
    cleanup_stale_pid_file, is_pid_alive, is_process_alive, probe_port_bindable,
    read_json_or_restore_backup, remediate_port_squatter, spawn_child_pipe_drainers,
    write_atomic_file_safe, write_atomic_with_backup, write_pid_file, CachedJsonFile,
    CircuitBreaker, CircuitState, CrashWatchdog, CrashWatchdogConfig, CrashWatchdogSnapshot,
    PidFileCleanupResult, PipeRingBuffer, PortRemediationOutcome, PortSquatterProcess,
    TrainingLockState, WatchdogDecision,
};
pub use routing::{
    classify_prompt_class, classify_task_class, classify_task_prompt, classify_tool_call,
    decide_route, decide_route_for_tier, decide_route_v2, derive_escalation_key,
    extract_task_features, has_hard_reasoning_keywords, is_high_risk_path, resolve_lambda,
    EscalationTracker, HookAction, RouteDecision, RouteExplanation, RouteTarget, RuntimeHealth,
    TaskFeatureVector, TaskTier, ToolCallContext, DEFAULT_ESCALATION_TTL_SECS,
};
pub use routing_calibration::{
    evaluate_oscillation_samples, CalibrationBucket, CalibrationSnapshot, CalibrationStore,
    OscillationDetector, OscillationHistory, OscillationReason, OscillationSample,
    CALIBRATION_SCHEMA_VERSION, DEFAULT_DECAY_GAMMA, DEFAULT_LCB_Z,
    DEFAULT_OSCILLATION_WINDOW_SECS, DEFAULT_PRIOR_STRENGTH_KAPPA, MAX_OSCILLATION_RING_LEN,
};
pub use routing_profile::{
    classify_swarm_brief, has_frontier_math_or_reasoning_keywords, is_destructive_or_force_git,
    is_git_zero_llm_only, is_routine_git_push_or_commit, quant_fidelity_factor, vram_fit_factor,
    ModelCapabilityProfile, SwarmTaskClass, TaskClass,
};
pub use schedule::{
    is_within_window, is_within_window_naive, schedule_status, schedule_status_naive,
    ScheduleAction, ScheduleSupervisor,
};
pub use server_mode::ServerModeController;
pub use strata::{
    apply_plan_to_engine_config, emit_llama_server_args, emit_llama_server_env, emit_verifyd_args,
    forecast_strata_plan, probe_binary_caps, rebalance_topology_after_node_drop,
    resolve_strata_or_standard_exe, solve_topology_plan, ClusterTopology, MoeCacheSplitBehavior,
    NvmeGen, StrataBinaryCaps, StrataCalibrationEntry, StrataCalibrationStore, StrataFitTier,
    StrataForecast, StrataLazyMode, StrataLoadMode, StrataMode, StrataModelGeometry,
    StrataOffloadDirective, StrataPlanSummary, StrataSolvePolicy, StrataTelemetrySample,
    StrataTopologyPlan, TopologyNode,
};
pub use sessions::{SafeSqliteSnapshot, ScanSnapshot, SessionUsageScanner};
pub use telemetry::{
    compute_net_cloud_tokens_saved, is_countable_for_savings, TelemetryStore,
};
pub use usage::aggregate_dashboard;
