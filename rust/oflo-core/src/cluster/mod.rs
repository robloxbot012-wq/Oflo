pub mod halda;
pub mod models;
pub mod netcode;
pub mod profiler;
pub mod roofline;
pub mod rpc_guard;
pub mod staging;
pub mod supervisor;

pub use halda::{
    plan_cluster_training_shards, rank_drives_fastest_first, rebalance_after_node_drop,
    select_coordinator_drive, solve_placement,
};
pub use models::{
    ClusterConfig, ClusterMachineRole, ClusterNetworkLinkMode, ClusterNodeRole,
    ClusterPeerOverride, ClusterTrainCheckpointResponse, ClusterTrainDeltaUploadRequest,
    ClusterTrainDeltaUploadResponse, ClusterTrainParticipant, ClusterTrainSyncStrategy,
    ClusterTrainingActionResponse, ClusterTrainingConfig, ClusterTrainingPlan,
    ClusterTrainingPlanRequest, ClusterTrainingStatusSnapshot, ClusterTransportMode,
    ContributingGpuNode, DriveSelectionResult, ElasticCapability, FastestDrivePolicy,
    GpuDeviceSpec, HostContributionReport, HostContributionResponse, LinkClass, MoEModelProfile,
    NetcodeTelemetry, NodeHardwareProfile, NodePlacementAssignment, PeerLinkMetrics, PlacementPlan,
    RooflineEstimate, SessionPhase, StorageBusType, StorageDriveProfile, TensorOverrideRule,
    WorkerLease, DEFAULT_CLUSTER_DAEMON_PORT, DEFAULT_CLUSTER_LEASE_TTL_MS,
    DEFAULT_HELPER_DRAFT_PORT, DEFAULT_RPC_BACKEND_PORT, DEFAULT_RPC_GUARD_PORT,
    DEFAULT_VERIFYD_PORT,
};
pub use netcode::controller::{adaptive_helper_timeout_ms, HelperCircuitBreaker, OnlineKController};
pub use netcode::engram_prefetch::{EngramPrefetchHook, NoopEngramPrefetcher, OsEngramPrefetcher};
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
    micro_bench_ddr_read_gbps, micro_bench_directory_io, probe_fixed_storage_drives, probe_gpus,
    probe_local_node_hardware, probe_peer_link, probe_ram_profile, select_fastest_drive_for_model,
    summarize_rtt_samples, GOODPUT_PROBE_BYTES,
};
pub use roofline::{
    engram_exposed_latency_ms, estimate_roofline_for_stages, evaluate_stage,
    expected_tokens_per_step, find_preset, lookup_gpu_bandwidth_gbps, preset_catalog,
    saguaro_fanout_budget, u_eff, u_eff_ratio, u_uniform, RooflineParams,
};
pub use rpc_guard::{start_rpc_guard, RpcGuardConfig, RpcGuardHandle, RpcGuardStatsSnapshot};
pub use staging::{
    compute_file_sha256, download_and_verify_artifact, extract_archives_atomic,
    fetch_artifact_from_coordinator, is_valid_sha256_hex, plan_fastest_drive_model_staging,
    read_staged_build_lock, verify_file_sha256, ArtifactRelayStore, FastestDriveStagePlan,
    LlamaReleaseAsset, LlamaReleaseManifest, StagedBuildLock, PINNED_CUDART_WIN_CUDA12_SHA256,
    PINNED_LLAMA_BUILD_REV, PINNED_LLAMA_WIN_CUDA12_SHA256,
};
pub use supervisor::{
    build_cluster_router, check_cluster_auth, check_cluster_lan_boundary, start_cluster_daemon,
    ClusterActionResponse, ClusterPeerSummary, ClusterPlanRequest, ClusterRebalanceRequest,
    ClusterRoleUpdateRequest, ClusterStatusSnapshot, ClusterSupervisorState,
    NodeApplianceStatusDto, NodeCommandResultDto, WorkerLeaseRequest, WorkerLeaseResponse,
    ZeroZombieChildGuard,
};
