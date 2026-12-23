pub mod auto_packs;
pub mod cluster;
pub mod config;
pub mod connectors;
pub mod control_client;
pub mod discovery;
pub mod dpapi;
pub mod engine;
pub mod gguf;
pub mod github;
pub mod graph_engine;
pub mod harnesses;
pub mod lan_discovery;
pub mod lan_pairing;
pub mod lan_policy;
pub mod lan_server;
pub mod models;
pub mod ollama;
pub mod pricing;
pub mod routing;
pub mod schedule;
pub mod server_mode;
pub mod sessions;
pub mod slots;
pub mod telemetry;
pub mod training_advisor;
pub mod usage;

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
    allows_wired_link_local, compute_semantic_hash, merge_remote_host_config,
    resolve_engine_target_mode, OfloConfigStore,
};
pub use connectors::{
    contrast_ratio, dynamic_tier1_gap_px, parse_hex_rgb, relative_luminance,
    route_workflow_connectors, ConnectorPolyline, ConnectorRoutePlan, LeadAnchor, Point2D, Rect2D,
    SlotAnchor,
};
pub use control_client::{OfloApiResult, OfloControlClient};
pub use discovery::discover_environment;
pub use engine::{
    build_engine_plan, build_engine_plan_with_options, build_llama_server_args,
    probe_http_health, resolve_rpc_server_exe, resolve_verifyd_exe, restore_engine_config_backup,
    run_doctor, run_doctor_with_options, stage_model_shards_atomic, start_engine_stack,
    stop_engine_stack, switch_engine_atomic, switch_engine_atomic_with_starter,
    write_engine_config_with_backup, DoctorCheck, DoctorReport, DoctorStatus, EnginePlanOptions,
    EngineRuntimePlan, EngineStackStartResult, EngineStopResult, SwitchEngineOutcome,
};
pub use github::{DeviceFlowPollOutcome, DeviceFlowStartResponse, GitHubAuthService, GitHubCollector};
pub use harnesses::{embedded_registry, EnvPathOverrides, HarnessRegistryService};
pub use lan_discovery::LanDiscoveryService;
pub use lan_pairing::{LanPairingManager, PairClaimOutcome, PairClaimResult};
pub use lan_server::{
    build_lan_router, start_lan_server, InferenceWatchdogState, LanServerState,
    WatchdogRecoveryDecision, DEFAULT_LAN_PORT,
};
pub use models::*;
pub use ollama::{pull_via_http_endpoint, OllamaCatalogService, PipeRingBuffer};
pub use pricing::ModelPricingService;
pub use routing::{
    classify_task_prompt, classify_tool_call, decide_route, decide_route_for_tier,
    derive_escalation_key, has_hard_reasoning_keywords, is_high_risk_path, EscalationTracker,
    HookAction, RouteDecision, RouteTarget, RuntimeHealth, TaskTier, ToolCallContext,
    DEFAULT_ESCALATION_TTL_SECS,
};
pub use schedule::{
    is_within_window, is_within_window_naive, schedule_status, schedule_status_naive,
    ScheduleAction, ScheduleSupervisor,
};
pub use server_mode::ServerModeController;
pub use sessions::{SafeSqliteSnapshot, ScanSnapshot, SessionUsageScanner};
pub use telemetry::TelemetryStore;
pub use usage::aggregate_dashboard;
