pub mod compute_planner;
pub mod container_train;
pub mod inference_orchestrator;
pub mod lease;
pub mod model_relay;
pub mod models;
pub mod netcode;
pub mod profiler;
pub mod rpc_guard;
pub mod slot_guard;
pub mod staging;
pub mod supervisor;
pub mod target_spec;
pub mod train_coordinator;
pub mod worker_agent;

pub use compute_planner::{
    classify_node_training_fit, default_lora_target_modules, estimate_sku_free_throughput_weight,
    estimate_training_memory_mb, is_local_coordinator_node, is_wired_core_eligible,
    plan_cluster_training_shards, plan_inference_pool, plan_inference_pool_with_options,
    plan_training_round, safe_usable_vram_mb, update_ema_steps_per_sec, InferencePoolOptions,
    InferencePoolPlan, ModelArchitectureSpec, NodeTrainingFit, PlannedInferenceNode,
    PlannedRoundParticipant, TrainingMemoryBudget, TrainingRoundPlan, WiredPipeline1F1B,
    DEFAULT_THROUGHPUT_EMA_ALPHA,
};
pub use inference_orchestrator::{
    estimate_link_bytes_per_sec, requires_llama_server_restart, ActiveTopology,
    InferenceOrchestratorActor, InferenceOrchestratorHandle, InferenceOrchestratorSnapshot,
    LiveOrchestratorHooks, OrchestratorEvent, OrchestratorRuntimeHooks, OrchestratorState,
    ReconcileInput, TransitionReason,
};
pub use container_train::{
    build_container_launch_spec, classify_gpu_vendor_name, compute_restart_backoff_ms,
    de_flexible_layer_range, detect_local_hardware, discover_ranked_physical_nics,
    drain_cluster_inference_before_launch, drain_local_inference_processes,
    evaluate_linux_ufw_output, evaluate_windows_firewall_rules, fetch_remote_telemetry_status,
    force_remove_docker_container, generate_cluster_token_hex, is_virtual_or_vpn_adapter,
    normalize_container_parallelism, normalize_trainer_backend, normalize_workload,
    parallelism_mode_to_container_arg, parse_sse_frame, parse_sse_telemetry_event,
    post_remote_stop, probe_docker_runtime, rank_physical_nics_from, remove_run_lock,
    resolve_effective_hf_cache_dir, resolve_native_python_exe, resolve_resume_checkpoint_path,
    resolve_training_cluster_dir,
    run_firewall_preflight, run_train_doctor, select_runtime_mode, spawn_launch_spec,
    spawn_sse_telemetry_subscriber, spawn_sse_telemetry_subscriber_with_options,
    write_private_token_env_file, write_run_lock_atomic,
    write_training_status_from_telemetry, ClusterDrainReceipt, ContainerLaunchRequest,
    ContainerLaunchRole, ContainerLaunchSpec, ContainerNodeTelemetry, ContainerNodeTelemetryDto,
    ContainerOrchestratorSnapshot, ContainerProcessLauncher, ContainerRunLock,
    ContainerRuntimeMode, ContainerTelemetrySnapshot, ContainerTrainDoctorReport,
    ContainerTrainFsm, ContainerTrainLaunchConfig, ContainerTrainOrchestrator, ContainerTrainState,
    ContainerWorkloadMetrics, DetectedHardwareDevice, DockerRuntimeProbe, FirewallPortStatus,
    FirewallPreflightReport, FsmHistoryEntry, FsmTransitionError, HardwareBackend,
    HardwareProbeReport, InferenceDrainGuard, InferenceDrainHooks, InferenceDrainResult,
    LiveContainerProcessLauncher, LiveInferenceDrainHooks, NoopInferenceDrainHooks,
    PhysicalLinkRank, PortAvailabilityCheck, RankedNicEndpoint, SseFrame, TerminalCleanupCallback,
    WorkerDrainTarget, WorkerRewakeCallback, DEFAULT_COLLECTIVE_FAST_PORT, DEFAULT_CONTROL_PORT,
    DEFAULT_IMAGE_CPU, DEFAULT_IMAGE_CUDA, DEFAULT_IMAGE_ROCM, DEFAULT_IMAGE_XPU,
    DEFAULT_TELEMETRY_PORT, DEFAULT_TENSOR_PORT, VALID_TRAINER_BACKENDS, VALID_WORKLOADS,
};
pub use crate::strata::{
    rank_drives_fastest_first, rebalance_after_node_drop, select_coordinator_drive,
    solve_placement,
};
pub use lease::{
    clamp_lease_ttl_sec, grace_reconnect_window_for_link, resolve_lease_ttl_for_link,
    send_worker_wake, ClusterLeaseRegistry, LeaseFenceError, TopologyChangedEvent,
    GRACE_RECONNECT_WINDOW_SEC, REAPER_INTERVAL_MS,
};
pub use model_relay::{
    download_file_resumable, extract_ustar_archive, parse_http_range, stream_file_response,
    streaming_file_sha256, write_ustar_archive, CachedModelEntry, ModelCacheManager,
    ModelFileEntry, ModelManifest, ModelRelayStore, RangeError, TrainingBundleManifest,
    STREAM_CHUNK_BYTES,
};
pub use models::{
    BoundListenerMeta, ClusterConfig, ClusterConfigPatchRequest, ClusterErrorEntry,
    ClusterLeaseRecord, ClusterMachineRole, ClusterNetworkLinkMode, ClusterNodeCapability,
    ClusterNodeRole, ClusterPeerOverride, ClusterTrainCheckpointResponse,
    ClusterTrainDeltaUploadRequest, ClusterTrainDeltaUploadResponse, ClusterTrainParticipant,
    ClusterTrainSyncStrategy, ClusterTrainingActionResponse, ClusterTrainingConfig,
    ClusterTrainingPlan, ClusterTrainingPlanRequest, ClusterTrainingStatusSnapshot,
    ClusterTransportMode, ContributingGpuNode, DraftHelperAssignment, DraftModelDescriptor,
    DriveSelectionResult, ElasticCapability, FastestDrivePolicy, GpuDeviceSpec,
    HeartbeatDirective, HeartbeatRequest, HostContributionReport, HostContributionResponse,
    InferencePoolMode, InferenceRole, LeaseReleaseRequest, LeaseState, LinkClass, MoEModelProfile,
    NetcodeTelemetry, NodeActivitySummary, NodeHardwareProfile, NodePlacementAssignment,
    PeerLinkMetrics, PipelineInferenceStage, PlacementPlan, RooflineEstimate, RouterBackendEntry, RouterBackendsPushPayload, SessionPhase, StorageBusType,
    StorageDriveProfile, SyncCoupling, TensorOverrideRule, TrainingTier, WireLinkClass,
    WorkUnitSpec, WorkerErrorDomain, WorkerLease, WorkerPhase, WorkerPhaseUpdateRequest,
    WorkerWakeRequest,
    DEFAULT_CLUSTER_DAEMON_PORT, DEFAULT_CLUSTER_LEASE_TTL_MS, DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_HELPER_DRAFT_PORT, DEFAULT_LEASE_TTL_SEC, DEFAULT_MAX_ASYNC_STALENESS,
    DEFAULT_MODEL_CACHE_CAP_GB, DEFAULT_RPC_BACKEND_PORT, DEFAULT_RPC_GUARD_PORT,
    DEFAULT_SLOT_GUARD_PORT, DEFAULT_VERIFYD_PORT, DEFAULT_WIFI_LEASE_TTL_SEC, MAX_LEASE_TTL_SEC,
    MAX_WIFI_LEASE_TTL_SEC, MIN_LEASE_TTL_SEC, MIN_WIFI_LEASE_TTL_SEC,
    WIFI_GRACE_RECONNECT_WINDOW_SEC,
};
pub use netcode::controller::{adaptive_helper_timeout_ms, HelperCircuitBreaker, OnlineKController};
pub use netcode::engram_prefetch::{
    EngramPrefetchHook, NoopEngramPrefetcher, OsEngramPrefetcher, ReadOnlyFileSpanPrefetcher,
};
pub use netcode::prespec::{plan_saguaro_fanout, PreSpecCache, PreSpecTarget};
pub use netcode::rejection::{
    compute_target_probs, greedy_argmax, verify_chunk_lossless, verify_single_stochastic_step,
};
pub use netcode::state::{
    ActiveSamplerState, DraftChain, DraftTokenDist, PrefixCommitmentHash, SamplerConfig,
    VerifyVerdict,
};
pub use netcode::transport::{
    verify_tokenizer_parity, DraftBackend, HttpDraftHelperBackend, HttpVerifydBackend,
    LocalNgramDraftBackend, NetcodeError, SimRttDraftBackend, SimRttProfile, SimRttVerifyBackend,
    SimTargetModel, StockLlamaFallbackBackend, VerifyBackend, TOKENIZER_CANARY_PHRASES,
};
pub use netcode::{NetcodeCoordinator, NetcodeCoordinatorConfig, NetcodeGenerationResult};
pub use profiler::{
    build_local_node_capability, estimate_sku_free_gpu_bw_gbps, micro_bench_ddr_read_gbps,
    micro_bench_directory_io, probe_fixed_storage_drives, probe_free_system_ram_mb, probe_gpus,
    probe_live_gpu_telemetry, probe_local_gpu_total_vram_mb, probe_local_node_hardware,
    probe_peer_link, probe_ram_profile, probe_total_and_free_ram_mb, query_all_nvidia_gpus,
    query_nvidia_smi, resolve_gpu_memory_bandwidth_gbps, select_fastest_drive_for_model,
    summarize_rtt_samples, GOODPUT_PROBE_BYTES,
};
pub use crate::strata::{
    engram_exposed_latency_ms, expected_tokens_per_step, find_moe_preset as find_preset,
    lookup_gpu_bandwidth_gbps, preset_catalog_moe as preset_catalog, saguaro_fanout_budget, u_eff,
    u_eff_ratio, u_uniform, RooflineParams,
};
pub use rpc_guard::{start_rpc_guard, RpcGuardConfig, RpcGuardHandle, RpcGuardStatsSnapshot};
pub use slot_guard::{start_slot_guard, SlotGuardConfig, SlotGuardHandle, SlotGuardStatsSnapshot};
pub use staging::{
    compute_file_sha256, download_and_verify_artifact, extract_archives_atomic,
    fetch_artifact_from_coordinator, is_valid_sha256_hex, plan_fastest_drive_model_staging,
    read_staged_build_lock, verify_file_sha256, ArtifactRelayStore, FastestDriveStagePlan,
    LlamaReleaseAsset, LlamaReleaseManifest, StagedBuildLock, PINNED_CUDART_WIN_CUDA12_SHA256,
    PINNED_LLAMA_BUILD_REV, PINNED_LLAMA_WIN_CUDA12_SHA256,
};
pub use supervisor::{
    build_cluster_router, check_cluster_auth, check_cluster_lan_boundary, start_cluster_daemon,
    start_cluster_daemon_multi_bind, start_control_plane_daemon, ClusterActionResponse,
    ClusterPeerSummary, ClusterPlanRequest, ClusterRebalanceRequest, ClusterRoleUpdateRequest,
    ClusterStatusSnapshot, ClusterSupervisorState, NodeApplianceStatusDto, NodeCommandResultDto,
    NodeGpuCapabilitiesDto, WorkerLeaseRequest, WorkerLeaseResponse, ZeroZombieChildGuard,
};
pub use target_spec::{
    ClusterTargetOverrides, ClusterTargetSpec, EndpointSource, NodeEndpointSpec,
    DEFAULT_NODE_MONITOR_PORT, DEFAULT_NODE_ROUTER_PORT, DEFAULT_UDP_BEACON_TIMEOUT_MS,
    ENV_OFLO_CONFIG, ENV_OFLO_MODEL_DIR, ENV_OFLO_PEER_URLS,
};
pub use train_coordinator::{
    is_valid_zstd_magic, AsyncCommitTelemetry, BarrierStatusResponse, BeginRoundRequest,
    BeginRoundResponse, GuardLadderLevel, MonotonicSpeedupGuard, MonotonicSpeedupSnapshot,
    PeerMonotonicRecord, RoundDeltaResponse, RoundDeltaSubmission, ShardAssignmentResponse,
    StoredRoundCheckpointMeta, Tier3WorkUnitRecord, Tier3WorkUnitSpec, TrainRoundCoordinator,
    WorkUnitClaimRequest, WorkUnitCompleteRequest, ZSTD_FRAME_MAGIC,
};
pub use worker_agent::{
    probe_worker_venv, select_worker_workspace_root, spawn_worker_agent, WorkerAgent,
    WorkerAgentConfig, WorkerRuntimeSnapshot,
};
