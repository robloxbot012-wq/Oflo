pub mod auto_packs;
pub mod config;
pub mod connectors;
pub mod control_client;
pub mod discovery;
pub mod dpapi;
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
pub mod schedule;
pub mod server_mode;
pub mod sessions;
pub mod slots;
pub mod telemetry;
pub mod training_advisor;
pub mod usage;

pub use config::{
    compute_semantic_hash, merge_remote_host_config, resolve_engine_target_mode, OfloConfigStore,
};
pub use connectors::{
    contrast_ratio, dynamic_tier1_gap_px, parse_hex_rgb, relative_luminance,
    route_workflow_connectors, ConnectorPolyline, ConnectorRoutePlan, LeadAnchor, Point2D, Rect2D,
    SlotAnchor,
};
pub use control_client::{OfloApiResult, OfloControlClient};
pub use discovery::discover_environment;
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
pub use schedule::{
    is_within_window, is_within_window_naive, schedule_status, schedule_status_naive,
    ScheduleAction, ScheduleSupervisor,
};
pub use server_mode::ServerModeController;
pub use sessions::{SafeSqliteSnapshot, ScanSnapshot, SessionUsageScanner};
pub use telemetry::TelemetryStore;
pub use usage::aggregate_dashboard;
