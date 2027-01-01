use chrono::{DateTime, Utc};
use serde::{Deserialize, Deserializer, Serialize};
use std::fmt;

fn de_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn de_u64_from_num_or_null_default_100<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    let val = serde_json::Value::deserialize(deserializer)?;
    match val {
        serde_json::Value::Null => Ok(DEFAULT_MODEL_CACHE_CAP_GB),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Ok(u)
            } else if let Some(f) = n.as_f64() {
                if f.is_finite() && f >= 0.0 {
                    Ok(f.round() as u64)
                } else {
                    Ok(DEFAULT_MODEL_CACHE_CAP_GB)
                }
            } else {
                Ok(DEFAULT_MODEL_CACHE_CAP_GB)
            }
        }
        _ => Ok(DEFAULT_MODEL_CACHE_CAP_GB),
    }
}

// ============================================================================
// Storage & Fastest-Drive Routing Models
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum StorageBusType {
    #[default]
    Unknown,
    Hdd,
    SataSsd,
    Nvme,
}

impl StorageBusType {
    pub fn rank(self) -> u8 {
        match self {
            StorageBusType::Nvme => 3,
            StorageBusType::SataSsd => 2,
            StorageBusType::Unknown => 1,
            StorageBusType::Hdd => 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct StorageDriveProfile {
    #[serde(default)]
    pub drive_root: String,
    #[serde(default)]
    pub volume_label: String,
    #[serde(default)]
    pub bus_type: StorageBusType,
    #[serde(default)]
    pub seq_read_mbps: f64,
    #[serde(default)]
    pub rand4k_iops: f64,
    #[serde(default)]
    pub total_bytes: u64,
    #[serde(default)]
    pub free_bytes: u64,
    #[serde(default)]
    pub is_selected_fastest: bool,
    #[serde(default = "default_estimated")]
    pub provenance: String,
}

fn default_estimated() -> String {
    "estimated".to_string()
}

fn default_modeled() -> String {
    "modeled".to_string()
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "camelCase")]
pub enum FastestDrivePolicy {
    #[default]
    Auto,
    #[serde(rename_all = "camelCase")]
    Manual {
        drive_root: String,
    },
}

// ============================================================================
// Network Transport & Link Classification
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ClusterTransportMode {
    #[default]
    Auto,
    EthernetDirect,
    EthernetSwitch,
    MixedLan,
    WifiLan,
}

impl ClusterTransportMode {
    pub fn allows_wired_link_local(self) -> bool {
        matches!(
            self,
            ClusterTransportMode::Auto
                | ClusterTransportMode::EthernetDirect
                | ClusterTransportMode::EthernetSwitch
                | ClusterTransportMode::MixedLan
        )
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_', ' '], "")
            .as_str()
        {
            "auto" | "lan" => Some(ClusterTransportMode::Auto),
            "ethernetdirect" | "direct" | "ethernet" => Some(ClusterTransportMode::EthernetDirect),
            "ethernetswitch" | "switch" => Some(ClusterTransportMode::EthernetSwitch),
            "wifilan" | "wifi" | "wireless" => Some(ClusterTransportMode::WifiLan),
            "mixedlan" | "mixed" => Some(ClusterTransportMode::MixedLan),
            _ => None,
        }
    }

    pub fn network_link_mode(self) -> ClusterNetworkLinkMode {
        ClusterNetworkLinkMode::from_transport_mode(self)
    }
}

/// Fault domain attached to `ClusterNodeCapability::worker_error` so inference banners
/// never display unrelated training or Python venv failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum WorkerErrorDomain {
    #[default]
    Inference,
    Training,
    Network,
    System,
}

/// High-level Cluster Machine Role toggleable in Connect & Server Settings:
/// - `Server`: Main AI Server PC coordinating the cluster pool (`is_coordinator == true`).
/// - `Host`: Workstation Host PC consuming the cluster, with optional local GPU & RAM contribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ClusterMachineRole {
    #[default]
    #[serde(alias = "Server", alias = "SERVER", alias = "coordinator", alias = "Coordinator")]
    Server,
    #[serde(alias = "Host", alias = "HOST", alias = "worker", alias = "Worker")]
    Host,
}

impl ClusterMachineRole {
    pub fn is_server(self) -> bool {
        matches!(self, ClusterMachineRole::Server)
    }

    pub fn is_host(self) -> bool {
        matches!(self, ClusterMachineRole::Host)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ClusterMachineRole::Server => "server",
            ClusterMachineRole::Host => "host",
        }
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "server" | "coordinator" | "main" => Some(ClusterMachineRole::Server),
            "host" | "workstation" | "worker" => Some(ClusterMachineRole::Host),
            _ => None,
        }
    }
}

/// Simplified `LAN` vs `Ethernet` vs `Wi-Fi` link mode in Cluster Settings, mapped 1-to-1 with
/// `ClusterTransportMode` (`Ethernet` <=> `EthernetDirect`/`EthernetSwitch`,
/// `Wifi` <=> `WifiLan`, `Lan` <=> `Auto`/`MixedLan`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ClusterNetworkLinkMode {
    #[default]
    #[serde(alias = "Lan", alias = "LAN", alias = "mixedLan", alias = "MixedLan", alias = "auto", alias = "Auto")]
    Lan,
    #[serde(alias = "Ethernet", alias = "ETHERNET", alias = "wired", alias = "Wired")]
    Ethernet,
    #[serde(alias = "Wifi", alias = "WIFI", alias = "WiFi", alias = "wifiLan", alias = "WifiLan", alias = "wireless", alias = "Wireless")]
    Wifi,
}

impl ClusterNetworkLinkMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ClusterNetworkLinkMode::Lan => "lan",
            ClusterNetworkLinkMode::Ethernet => "ethernet",
            ClusterNetworkLinkMode::Wifi => "wifi",
        }
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_'], "")
            .as_str()
        {
            "lan" | "mixedlan" | "auto" => Some(ClusterNetworkLinkMode::Lan),
            "wifi" | "wifilan" | "wireless" => Some(ClusterNetworkLinkMode::Wifi),
            "ethernet" | "wired" | "ethernetdirect" | "ethernetswitch" | "direct" | "switch" => {
                Some(ClusterNetworkLinkMode::Ethernet)
            }
            _ => None,
        }
    }

    /// Maps fine-grained `ClusterTransportMode` into high-level `ClusterNetworkLinkMode`.
    pub fn from_transport_mode(mode: ClusterTransportMode) -> Self {
        match mode {
            ClusterTransportMode::EthernetDirect | ClusterTransportMode::EthernetSwitch => {
                ClusterNetworkLinkMode::Ethernet
            }
            ClusterTransportMode::WifiLan => ClusterNetworkLinkMode::Wifi,
            ClusterTransportMode::Auto | ClusterTransportMode::MixedLan => {
                ClusterNetworkLinkMode::Lan
            }
        }
    }

    /// Maps `ClusterNetworkLinkMode` to a compatible `ClusterTransportMode`, preserving a
    /// matching fine-grained setting (`EthernetDirect`/`EthernetSwitch`, `WifiLan`, or `Auto`/`MixedLan`).
    pub fn to_transport_mode(self, current: ClusterTransportMode) -> ClusterTransportMode {
        match self {
            ClusterNetworkLinkMode::Ethernet => match current {
                ClusterTransportMode::EthernetDirect | ClusterTransportMode::EthernetSwitch => {
                    current
                }
                ClusterTransportMode::Auto
                | ClusterTransportMode::MixedLan
                | ClusterTransportMode::WifiLan => ClusterTransportMode::EthernetDirect,
            },
            ClusterNetworkLinkMode::Wifi => ClusterTransportMode::WifiLan,
            ClusterNetworkLinkMode::Lan => match current {
                ClusterTransportMode::Auto | ClusterTransportMode::MixedLan => current,
                ClusterTransportMode::EthernetDirect
                | ClusterTransportMode::EthernetSwitch
                | ClusterTransportMode::WifiLan => ClusterTransportMode::Auto,
            },
        }
    }

    /// Default `ClusterTransportMode` for this link mode.
    pub fn default_transport_mode(self) -> ClusterTransportMode {
        match self {
            ClusterNetworkLinkMode::Ethernet => ClusterTransportMode::EthernetDirect,
            ClusterNetworkLinkMode::Wifi => ClusterTransportMode::WifiLan,
            ClusterNetworkLinkMode::Lan => ClusterTransportMode::Auto,
        }
    }
}

/// Multi-GPU / Multi-PC distributed LoRA synchronization strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum ClusterTrainSyncStrategy {
    #[default]
    #[serde(alias = "DiLoCo", alias = "diloco", alias = "DILOCO", alias = "fedlora", alias = "FedLoRA")]
    DiLoCo,
    #[serde(alias = "SyncDdpGloo", alias = "sync_ddp_gloo", alias = "ddp", alias = "DDP", alias = "syncddp")]
    SyncDdpGloo,
}

impl ClusterTrainSyncStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            ClusterTrainSyncStrategy::DiLoCo => "diLoCo",
            ClusterTrainSyncStrategy::SyncDdpGloo => "syncDdpGloo",
        }
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_'], "")
            .as_str()
        {
            "diloco" | "fedlora" | "async" | "asynclora" => Some(ClusterTrainSyncStrategy::DiLoCo),
            "syncddpgloo" | "syncddp" | "ddp" | "gloo" | "nccl" => {
                Some(ClusterTrainSyncStrategy::SyncDdpGloo)
            }
            _ => None,
        }
    }
}

fn default_sync_every_steps() -> u32 {
    8
}

fn default_outer_lr() -> f64 {
    0.7
}

fn default_outer_momentum() -> f64 {
    0.9
}

fn default_train_method() -> String {
    "sft".to_string()
}

fn default_trainer_backend() -> String {
    "native".to_string()
}

fn default_container_parallelism() -> String {
    "auto".to_string()
}

fn default_control_port() -> u16 {
    crate::cluster::container_train::DEFAULT_CONTROL_PORT
}

fn default_tensor_port() -> u16 {
    crate::cluster::container_train::DEFAULT_TENSOR_PORT
}

fn default_telemetry_port() -> u16 {
    crate::cluster::container_train::DEFAULT_TELEMETRY_PORT
}

fn default_steps_per_round() -> u32 {
    20
}

fn default_max_consecutive_restarts() -> u32 {
    5
}

fn default_restart_backoff_base_ms() -> u64 {
    2000
}

fn default_restart_backoff_max_ms() -> u64 {
    30000
}

fn default_rollback_eval_tolerance() -> f64 {
    0.05
}

/// Multi-GPU / Multi-PC cluster training configuration mirrored 1-to-1 in C# and Python.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainingConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub sync_strategy: ClusterTrainSyncStrategy,
    #[serde(default)]
    pub parallelism_mode: ParallelismMode,
    #[serde(default)]
    pub require_cluster: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_degraded_solo: Option<bool>,
    #[serde(default)]
    pub fresh_session: bool,
    #[serde(default = "default_true")]
    pub container_engine: bool,
    #[serde(default = "default_trainer_backend")]
    pub trainer_backend: String,
    #[serde(default = "default_sync_every_steps")]
    pub sync_every_steps: u32,
    #[serde(default = "default_outer_lr")]
    pub outer_lr: f64,
    #[serde(default = "default_outer_momentum")]
    pub outer_momentum: f64,
    #[serde(default = "default_true")]
    pub include_contributing_host: bool,
    #[serde(default = "default_true")]
    pub continuous: bool,
    #[serde(default = "default_steps_per_round")]
    pub steps_per_round: u32,
    #[serde(default, deserialize_with = "de_null_default")]
    pub max_rounds: u32,
    #[serde(default = "default_max_consecutive_restarts")]
    pub max_consecutive_restarts: u32,
    #[serde(default = "default_restart_backoff_base_ms")]
    pub restart_backoff_base_ms: u64,
    #[serde(default = "default_restart_backoff_max_ms")]
    pub restart_backoff_max_ms: u64,
    #[serde(default = "default_rollback_eval_tolerance")]
    pub rollback_eval_tolerance: f64,
    #[serde(default, flatten)]
    pub strata: crate::strata::StrataTrainingPolicy,
}

impl Default for ClusterTrainingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            sync_strategy: ClusterTrainSyncStrategy::DiLoCo,
            parallelism_mode: ParallelismMode::Auto,
            require_cluster: false,
            allow_degraded_solo: None,
            fresh_session: false,
            container_engine: true,
            trainer_backend: default_trainer_backend(),
            sync_every_steps: default_sync_every_steps(),
            outer_lr: default_outer_lr(),
            outer_momentum: default_outer_momentum(),
            include_contributing_host: true,
            continuous: true,
            steps_per_round: default_steps_per_round(),
            max_rounds: 0,
            max_consecutive_restarts: default_max_consecutive_restarts(),
            restart_backoff_base_ms: default_restart_backoff_base_ms(),
            restart_backoff_max_ms: default_restart_backoff_max_ms(),
            rollback_eval_tolerance: default_rollback_eval_tolerance(),
            strata: crate::strata::StrataTrainingPolicy::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainParticipant {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub host_name: String,
    #[serde(default)]
    pub lan_ip: String,
    #[serde(default)]
    pub node_mode: ClusterMachineRole,
    #[serde(default = "default_true")]
    pub contribute_host_hardware: bool,
    #[serde(default)]
    pub is_dedicated_node: bool,
    #[serde(default)]
    pub link_class: LinkClass,
    #[serde(default)]
    pub gpu_name: String,
    #[serde(default)]
    pub gpu_count: u32,
    #[serde(default)]
    pub vram_total_mb: u64,
    #[serde(default)]
    pub est_fp16_tflops: f64,
    #[serde(default)]
    pub shard_percent: f64,
    #[serde(default)]
    pub shard_index: usize,
    #[serde(default)]
    pub included: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excluded_reason: Option<String>,
    #[serde(default)]
    pub last_completed_round: u32,
    #[serde(default)]
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_link_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goodput_mbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub utilization_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_used_mb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_total_mb: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_index: Option<u32>,
    #[serde(
        default,
        deserialize_with = "crate::cluster::container_train::de_flexible_layer_range",
        skip_serializing_if = "Option::is_none"
    )]
    pub layer_range: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainingStatusSnapshot {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub base_model: String,
    #[serde(default = "default_train_method")]
    pub method: String,
    #[serde(default)]
    pub sync_strategy: ClusterTrainSyncStrategy,
    #[serde(default)]
    pub current_round: u32,
    #[serde(default)]
    pub total_rounds: u32,
    #[serde(default = "default_sync_every_steps")]
    pub sync_every_steps: u32,
    #[serde(default)]
    pub participants: Vec<ClusterTrainParticipant>,
    #[serde(default)]
    pub combined_vram_mb: u64,
    #[serde(default)]
    pub merged_adapter_path: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_utc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallelism_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    #[serde(default)]
    pub container_engine: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainer_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_link_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goodput_mbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded_solo_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub devices: Vec<crate::cluster::container_train::ContainerNodeTelemetryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_accepted_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_rejected_stale_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_rejected_cosine_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_pending_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_staleness_tau: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_compression_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_stack_sps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_stack_sps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monotonic_speedup_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_rerouted_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_coordinator_endpoints: Vec<BoundListenerMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuous_enabled: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub round: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_rounds: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loop_health: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_eval_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_adapter_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollback_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consecutive_failures: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consecutive_rejections: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restart_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strata_training: Option<crate::strata::StrataTrainingTelemetryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exported_gguf_lora_path: Option<String>,
}

impl Default for ClusterTrainingStatusSnapshot {
    fn default() -> Self {
        Self {
            active: false,
            base_model: String::new(),
            method: default_train_method(),
            sync_strategy: ClusterTrainSyncStrategy::DiLoCo,
            current_round: 0,
            total_rounds: 0,
            sync_every_steps: default_sync_every_steps(),
            participants: Vec::new(),
            combined_vram_mb: 0,
            merged_adapter_path: None,
            last_error: None,
            updated_utc: None,
            parallelism_mode: None,
            run_id: None,
            state: None,
            container_engine: false,
            trainer_backend: None,
            hardware_backend: None,
            runtime_mode: None,
            active_link_class: None,
            rtt_ms: None,
            goodput_mbps: None,
            telemetry_url: None,
            cluster_error: None,
            degraded_solo_reason: None,
            step: None,
            total_steps: None,
            loss: None,
            eval_loss: None,
            tokens_per_sec: None,
            devices: Vec::new(),
            async_accepted_count: None,
            async_rejected_stale_count: None,
            async_rejected_cosine_count: None,
            async_pending_count: None,
            last_staleness_tau: None,
            delta_compression_ratio: None,
            baseline_stack_sps: None,
            current_stack_sps: None,
            monotonic_speedup_pct: None,
            auto_rerouted_reason: None,
            bound_coordinator_endpoints: Vec::new(),
            continuous_enabled: None,
            round: None,
            completed_rounds: None,
            loop_health: None,
            pause_reason: None,
            best_eval_loss: None,
            best_adapter_version: None,
            rollback_count: None,
            consecutive_failures: None,
            consecutive_rejections: None,
            restart_count: None,
            strata_training: None,
            exported_gguf_lora_path: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainingPlanRequest {
    #[serde(default)]
    pub base_model: Option<String>,
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub sync_strategy: Option<ClusterTrainSyncStrategy>,
    #[serde(default)]
    pub parallelism_mode: Option<String>,
    #[serde(default)]
    pub container_engine: Option<bool>,
    #[serde(default)]
    pub trainer_backend: Option<String>,
    #[serde(default)]
    pub require_cluster: Option<bool>,
    #[serde(default)]
    pub fresh_session: Option<bool>,
    #[serde(default)]
    pub allow_degraded: Option<bool>,
    #[serde(default)]
    pub sync_every_steps: Option<u32>,
    #[serde(default)]
    pub total_rounds: Option<u32>,
    #[serde(default)]
    pub include_contributing_host: Option<bool>,
    #[serde(default)]
    pub dataset_path: Option<String>,
    #[serde(default)]
    pub output_dir: Option<String>,
    #[serde(default)]
    pub reward_plugin: Option<String>,
    #[serde(default)]
    pub nodes: Option<Vec<NodeHardwareProfile>>,
    #[serde(default)]
    pub continuous: Option<bool>,
    #[serde(default)]
    pub steps_per_round: Option<u32>,
    #[serde(default)]
    pub max_rounds: Option<u32>,
    #[serde(default)]
    pub max_consecutive_restarts: Option<u32>,
    #[serde(default)]
    pub restart_backoff_base_ms: Option<u64>,
    #[serde(default)]
    pub restart_backoff_max_ms: Option<u64>,
    #[serde(default)]
    pub rollback_eval_tolerance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainingPlan {
    #[serde(default)]
    pub plan_id: String,
    #[serde(default)]
    pub base_model: String,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub sync_strategy: ClusterTrainSyncStrategy,
    #[serde(default = "default_sync_every_steps")]
    pub sync_every_steps: u32,
    #[serde(default)]
    pub total_rounds: u32,
    #[serde(default = "default_outer_lr")]
    pub outer_lr: f64,
    #[serde(default = "default_outer_momentum")]
    pub outer_momentum: f64,
    #[serde(default)]
    pub network_link_mode: ClusterNetworkLinkMode,
    #[serde(default)]
    pub active_gpu_count: u32,
    #[serde(default)]
    pub combined_vram_mb: u64,
    #[serde(default)]
    pub participants: Vec<ClusterTrainParticipant>,
    #[serde(default)]
    pub excluded_nodes: Vec<ClusterTrainParticipant>,
    #[serde(default)]
    pub advisories: Vec<String>,
    #[serde(default = "default_true")]
    pub container_engine: bool,
    #[serde(default = "default_trainer_backend")]
    pub trainer_backend: String,
    #[serde(default = "default_container_parallelism")]
    pub parallelism_mode: String,
    #[serde(default)]
    pub hardware_backend: String,
    #[serde(default)]
    pub runtime_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_link_class: Option<String>,
    #[serde(default)]
    pub require_cluster: bool,
    #[serde(default = "default_control_port")]
    pub control_port: u16,
    #[serde(default = "default_tensor_port")]
    pub tensor_port: u16,
    #[serde(default = "default_telemetry_port")]
    pub telemetry_port: u16,
    #[serde(default = "default_true")]
    pub continuous: bool,
    #[serde(default = "default_steps_per_round")]
    pub steps_per_round: u32,
    #[serde(default, deserialize_with = "de_null_default")]
    pub max_rounds: u32,
    #[serde(default = "default_max_consecutive_restarts")]
    pub max_consecutive_restarts: u32,
    #[serde(default = "default_restart_backoff_base_ms")]
    pub restart_backoff_base_ms: u64,
    #[serde(default = "default_restart_backoff_max_ms")]
    pub restart_backoff_max_ms: u64,
    #[serde(default = "default_rollback_eval_tolerance")]
    pub rollback_eval_tolerance: f64,
}

impl Default for ClusterTrainingPlan {
    fn default() -> Self {
        Self {
            plan_id: String::new(),
            base_model: String::new(),
            method: String::new(),
            sync_strategy: ClusterTrainSyncStrategy::DiLoCo,
            sync_every_steps: default_sync_every_steps(),
            total_rounds: 0,
            outer_lr: default_outer_lr(),
            outer_momentum: default_outer_momentum(),
            network_link_mode: ClusterNetworkLinkMode::Lan,
            active_gpu_count: 0,
            combined_vram_mb: 0,
            participants: Vec::new(),
            excluded_nodes: Vec::new(),
            advisories: Vec::new(),
            container_engine: true,
            trainer_backend: default_trainer_backend(),
            parallelism_mode: default_container_parallelism(),
            hardware_backend: "cpu".to_string(),
            runtime_mode: "native".to_string(),
            active_link_class: None,
            require_cluster: false,
            control_port: default_control_port(),
            tensor_port: default_tensor_port(),
            telemetry_port: default_telemetry_port(),
            continuous: true,
            steps_per_round: default_steps_per_round(),
            max_rounds: 0,
            max_consecutive_restarts: default_max_consecutive_restarts(),
            restart_backoff_base_ms: default_restart_backoff_base_ms(),
            restart_backoff_max_ms: default_restart_backoff_max_ms(),
            rollback_eval_tolerance: default_rollback_eval_tolerance(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainingActionResponse {
    pub ok: bool,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<ClusterTrainingStatusSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<ClusterTrainingPlan>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainDeltaUploadRequest {
    pub round: u32,
    pub node_id: String,
    pub sample_count: u64,
    pub sha256: String,
    pub payload_base64: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainDeltaUploadResponse {
    pub ok: bool,
    pub round: u32,
    pub node_id: String,
    pub sample_count: u64,
    pub sha256: String,
    pub bytes_stored: usize,
    pub deltas_received_for_round: usize,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterTrainCheckpointResponse {
    pub ok: bool,
    pub round: u32,
    pub sha256: String,
    pub byte_length: usize,
    pub payload_base64: String,
    pub contributor_node_ids: Vec<String>,
    pub total_sample_count: u64,
    #[serde(default)]
    pub merged_adapter_path: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum LinkClass {
    Loopback,
    WiredEthernet,
    Wifi,
    #[default]
    Unknown,
}

impl LinkClass {
    pub fn is_wired_or_loopback(self) -> bool {
        matches!(self, LinkClass::WiredEthernet | LinkClass::Loopback)
    }

    pub fn priority_rank(self) -> u8 {
        match self {
            LinkClass::WiredEthernet => 3,
            LinkClass::Loopback => 2,
            LinkClass::Wifi => 1,
            LinkClass::Unknown => 0,
        }
    }
}

// ============================================================================
// Hardware & Peer Link Profiles
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct GpuDeviceSpec {
    #[serde(default)]
    pub index: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub vram_total_mb: u64,
    #[serde(default)]
    pub vram_free_mb: u64,
    /// Raw memory bandwidth in GB/s (roofline applies empirical 0.80x derating).
    #[serde(default)]
    pub mem_bw_gbps: f64,
    #[serde(default)]
    pub compute_tflops_fp16: f64,
    #[serde(default)]
    pub pcie_gen: u8,
    #[serde(default)]
    pub pcie_lanes: u8,
    #[serde(default = "default_estimated")]
    pub bw_provenance: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeerLinkMetrics {
    #[serde(default)]
    pub from_node_id: String,
    #[serde(default)]
    pub to_node_id: String,
    #[serde(default)]
    pub link_class: LinkClass,
    #[serde(default)]
    pub link_speed_mbps: u64,
    #[serde(default)]
    pub rtt_ms_p50: f64,
    #[serde(default)]
    pub rtt_ms_p95: f64,
    #[serde(default)]
    pub jitter_ms: f64,
    #[serde(default)]
    pub goodput_mbps: f64,
    #[serde(default = "Utc::now")]
    pub measured_at_utc: DateTime<Utc>,
}

impl Default for PeerLinkMetrics {
    fn default() -> Self {
        Self {
            from_node_id: String::new(),
            to_node_id: String::new(),
            link_class: LinkClass::Unknown,
            link_speed_mbps: 0,
            rtt_ms_p50: 1.0,
            rtt_ms_p95: 1.5,
            jitter_ms: 0.2,
            goodput_mbps: 900.0,
            measured_at_utc: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeHardwareProfile {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub host_name: String,
    #[serde(default)]
    pub lan_ip: String,
    #[serde(default)]
    pub is_coordinator: bool,
    #[serde(default)]
    pub node_mode: ClusterMachineRole,
    #[serde(default = "default_true")]
    pub contribute_host_hardware: bool,
    #[serde(default)]
    pub link_class: LinkClass,
    #[serde(default)]
    pub link_speed_mbps: u64,
    #[serde(default)]
    pub gpus: Vec<GpuDeviceSpec>,
    #[serde(default)]
    pub ram_total_mb: u64,
    #[serde(default)]
    pub ram_free_mb: u64,
    /// Raw host DDR bandwidth in GB/s (roofline applies empirical 0.65x GEMV derating).
    #[serde(default = "default_ddr5_bw")]
    pub ram_bw_gbps: f64,
    #[serde(default = "default_estimated")]
    pub bw_provenance: String,
    #[serde(default)]
    pub storage_drives: Vec<StorageDriveProfile>,
    #[serde(default)]
    pub selected_model_drive: Option<String>,
    #[serde(default)]
    pub llama_build_rev: String,
    #[serde(default)]
    pub peer_links: Vec<PeerLinkMetrics>,
    #[serde(default = "default_true")]
    pub online: bool,
}

fn default_ddr5_bw() -> f64 {
    80.0
}

impl Default for NodeHardwareProfile {
    fn default() -> Self {
        Self {
            node_id: String::new(),
            host_name: String::new(),
            lan_ip: String::new(),
            is_coordinator: false,
            node_mode: ClusterMachineRole::Server,
            contribute_host_hardware: true,
            link_class: LinkClass::Unknown,
            link_speed_mbps: 0,
            gpus: Vec::new(),
            ram_total_mb: 0,
            ram_free_mb: 0,
            ram_bw_gbps: default_ddr5_bw(),
            bw_provenance: default_estimated(),
            storage_drives: Vec::new(),
            selected_model_drive: None,
            llama_build_rev: String::new(),
            peer_links: Vec::new(),
            online: true,
        }
    }
}

impl NodeHardwareProfile {
    pub fn effective_node_mode(&self) -> ClusterMachineRole {
        if self.is_coordinator {
            ClusterMachineRole::Server
        } else {
            self.node_mode
        }
    }

    /// Returns `true` when this node is allowed to contribute its local GPU & RAM to
    /// cluster Backbone inference, ElasticHelper drafting, and Multi-GPU Cluster Training.
    /// Any `Host` node with `contribute_host_hardware == false` is strictly excluded.
    pub fn contributes_hardware(&self) -> bool {
        !(self.node_mode == ClusterMachineRole::Host && !self.contribute_host_hardware)
    }

    pub fn total_vram_mb(&self) -> u64 {
        self.gpus.iter().map(|g| g.vram_total_mb).sum()
    }

    pub fn usable_vram_mb(&self) -> u64 {
        let raw_free: u64 = self
            .gpus
            .iter()
            .map(|g| {
                if g.vram_free_mb > 0 {
                    g.vram_free_mb
                } else {
                    g.vram_total_mb
                }
            })
            .sum();
        // Reserve ~10% (min 768 MiB, max 2048 MiB) for CUDA context, compute scratch, and KV buffers.
        let reserve = (raw_free / 10).clamp(768, 2048);
        raw_free.saturating_sub(reserve)
    }

    pub fn usable_ram_mb(&self) -> u64 {
        let base = if self.ram_free_mb > 0 {
            self.ram_free_mb
        } else {
            self.ram_total_mb
        };
        // Keep at least 4 GiB headroom for OS & runtime buffers.
        let reserve = (base / 8).clamp(2048, 8192);
        base.saturating_sub(reserve)
    }

    /// Weighted average raw GPU memory bandwidth (GB/s) across this node's GPUs.
    pub fn raw_gpu_bw_gbps(&self) -> f64 {
        if self.gpus.is_empty() {
            return 0.0;
        }
        let total_vram: f64 = self.gpus.iter().map(|g| g.vram_total_mb as f64).sum();
        if total_vram <= 0.0 {
            let sum: f64 = self.gpus.iter().map(|g| g.mem_bw_gbps).sum();
            return sum / self.gpus.len() as f64;
        }
        self.gpus
            .iter()
            .map(|g| g.mem_bw_gbps * (g.vram_total_mb as f64 / total_vram))
            .sum()
    }

    /// Best local storage sequential read bandwidth in GB/s.
    pub fn fastest_storage_gbps(&self) -> f64 {
        let mbps = self
            .storage_drives
            .iter()
            .map(|d| d.seq_read_mbps)
            .fold(0.0_f64, f64::max);
        if mbps > 0.0 {
            mbps / 1000.0
        } else {
            // Conservative Gen3 NVMe default when unprobed.
            2.5
        }
    }

    /// Link RTT to coordinator (or default class-based RTT if unmeasured).
    pub fn estimated_rtt_ms(&self) -> f64 {
        if self.is_coordinator || self.link_class == LinkClass::Loopback {
            return 0.0;
        }
        if let Some(link) = self.peer_links.first() {
            if link.rtt_ms_p50 > 0.0 {
                return link.rtt_ms_p50;
            }
        }
        match self.link_class {
            LinkClass::Loopback => 0.0,
            LinkClass::WiredEthernet => {
                if self.link_speed_mbps >= 10_000 {
                    0.35
                } else if self.link_speed_mbps >= 2_500 {
                    0.65
                } else {
                    1.1
                }
            }
            LinkClass::Wifi => 10.0,
            LinkClass::Unknown => 6.0,
        }
    }

    /// Link goodput in Mbps (or class-based conservative default).
    pub fn estimated_goodput_mbps(&self) -> f64 {
        if self.is_coordinator || self.link_class == LinkClass::Loopback {
            return 100_000.0;
        }
        if let Some(link) = self.peer_links.first() {
            if link.goodput_mbps > 0.0 {
                return link.goodput_mbps;
            }
        }
        match self.link_class {
            LinkClass::Loopback => 100_000.0,
            LinkClass::WiredEthernet => {
                let speed = if self.link_speed_mbps > 0 {
                    self.link_speed_mbps as f64
                } else {
                    1_000.0
                };
                speed * 0.88
            }
            LinkClass::Wifi => {
                let speed = if self.link_speed_mbps > 0 {
                    (self.link_speed_mbps as f64) * 0.45
                } else {
                    250.0
                };
                speed.clamp(50.0, 1200.0)
            }
            LinkClass::Unknown => 300.0,
        }
    }
}

// ============================================================================
// Cluster Roles & Elastic Capabilities
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ElasticCapability {
    DraftSpeculator,
    PrefillAssist,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "camelCase")]
pub enum ClusterNodeRole {
    #[serde(rename_all = "camelCase")]
    Coordinator {
        stage_index: usize,
        layer_start: u32,
        layer_end: u32,
        vram_budget_mb: u64,
        ram_budget_mb: u64,
        model_drive_root: Option<String>,
    },
    #[serde(rename_all = "camelCase")]
    Backbone {
        stage_index: usize,
        layer_start: u32,
        layer_end: u32,
        vram_budget_mb: u64,
        ram_budget_mb: u64,
        rpc_port: u16,
        manual_wifi_override: bool,
    },
    #[serde(rename_all = "camelCase")]
    ElasticHelper {
        capabilities: Vec<ElasticCapability>,
        draft_port: u16,
        draft_model_tag: String,
    },
    #[serde(rename_all = "camelCase")]
    Offline {
        reason: String,
    },
}

// ============================================================================
// MoE / Engram Model Profile, Tensor Overrides, Roofline & Halda Plan
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct MoEModelProfile {
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub quantization: String,
    #[serde(default)]
    pub total_params_b: f64,
    #[serde(default)]
    pub active_params_b: f64,
    #[serde(default)]
    pub total_layers: u32,
    #[serde(default)]
    pub kv_layer_count: u32,
    #[serde(default)]
    pub embedding_length: u32,
    #[serde(default)]
    pub expert_count: u32,
    #[serde(default)]
    pub expert_used_count: u32,
    #[serde(default)]
    pub expert_shared_count: u32,
    #[serde(default)]
    pub encoder_block_count: u32,
    #[serde(default)]
    pub has_mtp_tensors: bool,
    #[serde(default)]
    pub has_engram: bool,
    #[serde(default)]
    pub engram_bytes: u64,
    #[serde(default)]
    pub engram_tensor_names: Vec<String>,
    #[serde(default)]
    pub total_model_bytes: u64,
    #[serde(default)]
    pub routed_expert_bytes: u64,
    #[serde(default)]
    pub non_expert_bytes: u64,
    #[serde(default)]
    pub backbone_bytes: u64,
    #[serde(default)]
    pub bytes_per_layer_routed: u64,
    #[serde(default)]
    pub bytes_per_layer_non_expert: u64,
    #[serde(default)]
    pub activation_bytes_per_token: u64,
    #[serde(default)]
    pub engram_lookup_bytes_per_token: u64,
}

impl MoEModelProfile {
    pub fn is_moe(&self) -> bool {
        self.expert_count > 1 && self.expert_used_count > 0
    }

    /// Bytes read for a single token (m = 1) across the entire backbone.
    pub fn active_backbone_bytes_1tok(&self) -> u64 {
        if self.is_moe() {
            let active_routed = (self.routed_expert_bytes as f64)
                * (self.expert_used_count as f64 / self.expert_count as f64);
            self.non_expert_bytes.saturating_add(active_routed.round() as u64)
        } else {
            self.backbone_bytes.max(self.non_expert_bytes)
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct TensorOverrideRule {
    pub pattern: String,
    pub device: String,
    #[serde(default)]
    pub reason: String,
}

impl TensorOverrideRule {
    pub fn to_cli_value(&self) -> String {
        format!("{}={}", self.pattern, self.device)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RooflineEstimate {
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub optimal_k: usize,
    #[serde(default)]
    pub acceptance_alpha: f64,
    #[serde(default)]
    pub expected_tokens_per_step: f64,
    #[serde(default)]
    pub u_eff_ratio: f64,
    #[serde(default)]
    pub naive_weight_stream_tps: f64,
    #[serde(default)]
    pub sync_1tok_rpc_tps: f64,
    #[serde(default)]
    pub sync_spec_tps: f64,
    #[serde(default)]
    pub netcode_async_tps: f64,
    #[serde(default)]
    pub verify_step_ms: f64,
    #[serde(default)]
    pub comm_ms_per_step: f64,
    #[serde(default)]
    pub engram_exposed_ms: f64,
    #[serde(default)]
    pub saguaro_fanout_budget: usize,
    #[serde(default)]
    pub prespec_hit_rate_est: f64,
    #[serde(default)]
    pub vram_coverage_ratio: f64,
    #[serde(default)]
    pub ram_coverage_ratio: f64,
    #[serde(default)]
    pub ssd_spill_ratio: f64,
    #[serde(default)]
    pub primary_bottleneck: String,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default = "default_modeled")]
    pub provenance: String,
}

impl Default for RooflineEstimate {
    fn default() -> Self {
        Self {
            model_id: String::new(),
            optimal_k: 0,
            acceptance_alpha: 0.78,
            expected_tokens_per_step: 1.0,
            u_eff_ratio: 1.0,
            naive_weight_stream_tps: 0.0,
            sync_1tok_rpc_tps: 0.0,
            sync_spec_tps: 0.0,
            netcode_async_tps: 0.0,
            verify_step_ms: 0.0,
            comm_ms_per_step: 0.0,
            engram_exposed_ms: 0.0,
            saguaro_fanout_budget: 1,
            prespec_hit_rate_est: 0.0,
            vram_coverage_ratio: 0.0,
            ram_coverage_ratio: 0.0,
            ssd_spill_ratio: 0.0,
            primary_bottleneck: String::new(),
            warnings: Vec::new(),
            provenance: default_modeled(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodePlacementAssignment {
    pub node_id: String,
    pub host_name: String,
    pub lan_ip: String,
    pub link_class: LinkClass,
    pub role: ClusterNodeRole,
    pub vram_assigned_bytes: u64,
    pub ram_assigned_bytes: u64,
    #[serde(default)]
    pub rpc_endpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DriveSelectionResult {
    #[serde(default)]
    pub selected_drive_root: Option<String>,
    #[serde(default)]
    pub policy_used: FastestDrivePolicy,
    #[serde(default)]
    pub required_bytes: u64,
    #[serde(default)]
    pub available_bytes: u64,
    #[serde(default)]
    pub is_fastest_drive: bool,
    #[serde(default)]
    pub low_space_advisory: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PlacementPlan {
    #[serde(default)]
    pub plan_id: String,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub assignments: Vec<NodePlacementAssignment>,
    #[serde(default)]
    pub rpc_endpoints: Vec<String>,
    #[serde(default)]
    pub tensor_split: Vec<f64>,
    #[serde(default)]
    pub tensor_overrides: Vec<TensorOverrideRule>,
    #[serde(default)]
    pub cli_args: Vec<String>,
    #[serde(default)]
    pub drive_selection: DriveSelectionResult,
    #[serde(default)]
    pub roofline: RooflineEstimate,
    #[serde(default)]
    pub advisories: Vec<String>,
    #[serde(default)]
    pub has_wifi_backbone_override: bool,
    #[serde(default)]
    pub solve_time_us: u64,
}

// ============================================================================
// Worker Leases, Cluster Configuration & Netcode Telemetry
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerLease {
    pub lease_id: String,
    pub node_id: String,
    pub coordinator_ip: String,
    pub cluster_epoch: u64,
    pub ttl_ms: u64,
    pub issued_at_utc: DateTime<Utc>,
    pub expires_at_utc: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterPeerOverride {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub lan_ip: String,
    /// `"auto" | "backbone" | "helper" | "disabled"`
    #[serde(default)]
    pub preferred_role: Option<String>,
    #[serde(default)]
    pub manual_wifi_override: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contribute_host_hardware: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub node_mode: ClusterMachineRole,
    #[serde(default = "default_true")]
    pub is_coordinator: bool,
    #[serde(default = "default_true")]
    pub contribute_host_hardware: bool,
    #[serde(default)]
    pub network_link_mode: ClusterNetworkLinkMode,
    #[serde(default)]
    pub transport_mode: ClusterTransportMode,
    #[serde(default)]
    pub training: ClusterTrainingConfig,
    #[serde(default)]
    pub preferred_nic_name: Option<String>,
    #[serde(default)]
    pub fastest_drive_policy: FastestDrivePolicy,
    #[serde(default = "default_true")]
    pub auto_role_assignment: bool,
    #[serde(default = "default_true")]
    pub auto_halda_placement: bool,
    #[serde(default = "default_true")]
    pub auto_speculative_netcode: bool,
    #[serde(default = "default_true")]
    pub auto_binary_relay: bool,
    #[serde(default)]
    pub allow_wifi_backbone_override: bool,
    #[serde(default)]
    pub manual_k_override: Option<usize>,
    #[serde(default = "default_coordinator_port")]
    pub coordinator_port: u16,
    #[serde(default = "default_rpc_guard_port")]
    pub rpc_guard_port: u16,
    #[serde(default = "default_rpc_backend_port")]
    pub rpc_backend_port: u16,
    #[serde(default = "default_helper_draft_port")]
    pub helper_draft_port: u16,
    #[serde(default = "default_verifyd_port")]
    pub verifyd_port: u16,
    #[serde(default = "default_lease_ttl_ms")]
    pub lease_ttl_ms: u64,
    #[serde(default, deserialize_with = "de_null_default")]
    pub peer_overrides: Vec<ClusterPeerOverride>,
    #[serde(default, deserialize_with = "de_null_default")]
    pub manual_peer_ips: Vec<String>,
    #[serde(default = "default_lease_ttl_sec")]
    pub lease_ttl_sec: u64,
    #[serde(
        default = "default_model_cache_cap_gb",
        deserialize_with = "de_u64_from_num_or_null_default_100"
    )]
    pub model_cache_cap_gb: u64,
    #[serde(default)]
    pub force_pipeline_pool: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model_path: Option<String>,
}

pub const DEFAULT_CLUSTER_DAEMON_PORT: u16 = 11438;
pub const DEFAULT_RPC_GUARD_PORT: u16 = 50052;
pub const DEFAULT_RPC_BACKEND_PORT: u16 = 50053;
pub const DEFAULT_HELPER_DRAFT_PORT: u16 = 11440;
pub const DEFAULT_VERIFYD_PORT: u16 = 11441;
pub const DEFAULT_SLOT_GUARD_PORT: u16 = 11442;
pub const DEFAULT_CLUSTER_LEASE_TTL_MS: u64 = 20_000;
pub const DEFAULT_HEARTBEAT_INTERVAL_SEC: u64 = 3;
pub const DEFAULT_HEARTBEAT_TIMEOUT_SEC: u64 = 5;
pub const MIN_LEASE_TTL_SEC: u64 = 10;
pub const MAX_LEASE_TTL_SEC: u64 = 30;
pub const DEFAULT_LEASE_TTL_SEC: u64 = 20;
pub const MIN_WIFI_LEASE_TTL_SEC: u64 = 20;
pub const DEFAULT_WIFI_LEASE_TTL_SEC: u64 = 35;
pub const MAX_WIFI_LEASE_TTL_SEC: u64 = 45;
pub const WIFI_GRACE_RECONNECT_WINDOW_SEC: i64 = 20;
pub const DEFAULT_MAX_ASYNC_STALENESS: u32 = 2;
pub const DEFAULT_MODEL_CACHE_CAP_GB: u64 = 100;

fn default_coordinator_port() -> u16 {
    DEFAULT_CLUSTER_DAEMON_PORT
}
fn default_rpc_guard_port() -> u16 {
    DEFAULT_RPC_GUARD_PORT
}
fn default_rpc_backend_port() -> u16 {
    DEFAULT_RPC_BACKEND_PORT
}
fn default_helper_draft_port() -> u16 {
    DEFAULT_HELPER_DRAFT_PORT
}
fn default_verifyd_port() -> u16 {
    DEFAULT_VERIFYD_PORT
}
fn default_lease_ttl_ms() -> u64 {
    DEFAULT_CLUSTER_LEASE_TTL_MS
}
fn default_lease_ttl_sec() -> u64 {
    DEFAULT_LEASE_TTL_SEC
}
fn default_model_cache_cap_gb() -> u64 {
    DEFAULT_MODEL_CACHE_CAP_GB
}
fn default_slot_guard_port() -> u16 {
    DEFAULT_SLOT_GUARD_PORT
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            node_mode: ClusterMachineRole::Server,
            is_coordinator: true,
            contribute_host_hardware: true,
            network_link_mode: ClusterNetworkLinkMode::Lan,
            transport_mode: ClusterTransportMode::Auto,
            training: ClusterTrainingConfig::default(),
            preferred_nic_name: None,
            fastest_drive_policy: FastestDrivePolicy::Auto,
            auto_role_assignment: true,
            auto_halda_placement: true,
            auto_speculative_netcode: true,
            auto_binary_relay: true,
            allow_wifi_backbone_override: false,
            manual_k_override: None,
            coordinator_port: DEFAULT_CLUSTER_DAEMON_PORT,
            rpc_guard_port: DEFAULT_RPC_GUARD_PORT,
            rpc_backend_port: DEFAULT_RPC_BACKEND_PORT,
            helper_draft_port: DEFAULT_HELPER_DRAFT_PORT,
            verifyd_port: DEFAULT_VERIFYD_PORT,
            lease_ttl_ms: DEFAULT_CLUSTER_LEASE_TTL_MS,
            peer_overrides: Vec::new(),
            manual_peer_ips: Vec::new(),
            lease_ttl_sec: DEFAULT_LEASE_TTL_SEC,
            model_cache_cap_gb: DEFAULT_MODEL_CACHE_CAP_GB,
            force_pipeline_pool: false,
            draft_model_tag: None,
            draft_model_path: None,
        }
    }
}

impl ClusterConfig {
    /// Returns the effective `ClusterMachineRole`, keeping backward compatibility with
    /// legacy configs where only `is_coordinator` was set to `false`.
    pub fn effective_node_mode(&self) -> ClusterMachineRole {
        if self.node_mode == ClusterMachineRole::Host || !self.is_coordinator {
            ClusterMachineRole::Host
        } else {
            ClusterMachineRole::Server
        }
    }

    /// Sets `node_mode` and keeps `is_coordinator` strictly synced (`node_mode == Server`).
    pub fn set_node_mode(&mut self, mode: ClusterMachineRole) {
        self.node_mode = mode;
        self.is_coordinator = mode.is_server();
    }

    /// Sets `network_link_mode` (`Lan` vs `Ethernet`) and updates `transport_mode` cleanly.
    pub fn set_network_link_mode(&mut self, mode: ClusterNetworkLinkMode) {
        self.network_link_mode = mode;
        self.transport_mode = mode.to_transport_mode(self.transport_mode);
    }

    /// Sets fine-grained `transport_mode` and keeps `network_link_mode` cleanly synced.
    pub fn set_transport_mode(&mut self, mode: ClusterTransportMode) {
        self.transport_mode = mode;
        self.network_link_mode = ClusterNetworkLinkMode::from_transport_mode(mode);
    }

    /// Returns `true` when this local PC contributes its GPU & RAM to the cluster pool.
    /// `Server` always contributes; `Host` contributes iff `contribute_host_hardware == true`.
    pub fn local_contributes_hardware(&self) -> bool {
        self.effective_node_mode().is_server() || self.contribute_host_hardware
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum SessionPhase {
    #[default]
    Idle,
    Prefill,
    Speculating,
    Verifying,
    Rollback,
    DegradedFallback,
    Complete,
}

/// Live GPU contribution entry in the active cluster capacity pool.
/// Strictly populated from Main Server PC + active `OfloNode` PCs + paired Host PCs with
/// `contributeHostHardware == true` (exact `camelCase` parity with C# `ContributingGpuNodeDto`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContributingGpuNode {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub machine_name: String,
    /// `"server"` | `"host"` | `"node"`
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub gpu_name: String,
    #[serde(default)]
    pub vram_total_mb: u64,
    #[serde(default)]
    pub vram_used_mb: u64,
    #[serde(default)]
    pub ram_total_mb: u64,
    #[serde(default)]
    pub util_pct: f64,
    #[serde(default = "default_true")]
    pub online: bool,
    #[serde(default)]
    pub is_local_machine: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_class: Option<WireLinkClass>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_coupling: Option<SyncCoupling>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_ttl_sec: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallelism_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_accepted_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_rejected_stale_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_rejected_cosine_count: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_pending_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_staleness_tau: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_compression_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_stack_sps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current_stack_sps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monotonic_speedup_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_rerouted_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_coordinator_endpoints: Vec<BoundListenerMeta>,
}

impl Default for ContributingGpuNode {
    fn default() -> Self {
        Self {
            node_id: String::new(),
            machine_name: String::new(),
            role: String::new(),
            gpu_name: String::new(),
            vram_total_mb: 0,
            vram_used_mb: 0,
            ram_total_mb: 0,
            util_pct: 0.0,
            online: true,
            is_local_machine: false,
            link_class: None,
            sync_coupling: None,
            lease_ttl_sec: None,
            parallelism_mode: None,
            async_accepted_count: None,
            async_rejected_stale_count: None,
            async_rejected_cosine_count: None,
            async_pending_count: None,
            last_staleness_tau: None,
            delta_compression_ratio: None,
            baseline_stack_sps: None,
            current_stack_sps: None,
            monotonic_speedup_pct: None,
            auto_rerouted_reason: None,
            bound_coordinator_endpoints: Vec::new(),
        }
    }
}

/// Payload sent by a paired Cluster Host PC to `POST /oflo/cluster/peers/contribute`
/// to upsert (`contributeHostHardware == true`, 30s TTL) or immediately remove
/// (`contributeHostHardware == false`) its GPU from the Main Server PC's contributing pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct HostContributionReport {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub machine_name: String,
    #[serde(default)]
    pub lan_ip: String,
    #[serde(default)]
    pub contribute_host_hardware: bool,
    #[serde(default)]
    pub gpu_name: String,
    #[serde(default)]
    pub vram_total_mb: u64,
    #[serde(default)]
    pub vram_used_mb: u64,
    #[serde(default)]
    pub ram_total_mb: u64,
    #[serde(default)]
    pub util_pct: f64,
}

/// Response returned by `POST /oflo/cluster/peers/contribute`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct HostContributionResponse {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub contributing: bool,
    #[serde(default)]
    pub message: String,
    #[serde(default)]
    pub contributing_nodes: Vec<ContributingGpuNode>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NetcodeTelemetry {
    #[serde(default)]
    pub active: bool,
    #[serde(default)]
    pub cluster_epoch: u64,
    #[serde(default)]
    pub phase: SessionPhase,
    #[serde(default)]
    pub verify_backend: String,
    #[serde(default)]
    pub active_backbone_nodes: usize,
    #[serde(default)]
    pub active_helper_nodes: usize,
    #[serde(default)]
    pub current_k: usize,
    #[serde(default)]
    pub ema_acceptance_alpha: f64,
    #[serde(default)]
    pub ema_verify_ms: f64,
    #[serde(default)]
    pub helper_timeout_ms: u64,
    #[serde(default)]
    pub prespec_hits: u64,
    #[serde(default)]
    pub prespec_misses: u64,
    #[serde(default)]
    pub prespec_hit_rate: f64,
    #[serde(default)]
    pub committed_tokens: u64,
    #[serde(default)]
    pub accepted_draft_tokens: u64,
    #[serde(default)]
    pub rejected_draft_tokens: u64,
    #[serde(default)]
    pub rollbacks: u64,
    #[serde(default)]
    pub helper_timeouts: u64,
    #[serde(default)]
    pub helper_failovers: u64,
    #[serde(default)]
    pub engram_prefetches: u64,
    #[serde(default)]
    pub live_tps: f64,
    #[serde(default)]
    pub predicted_tps: f64,
    #[serde(default)]
    pub degraded_reason: Option<String>,
}

impl Default for NetcodeTelemetry {
    fn default() -> Self {
        Self {
            active: false,
            cluster_epoch: 0,
            phase: SessionPhase::Idle,
            verify_backend: String::new(),
            active_backbone_nodes: 0,
            active_helper_nodes: 0,
            current_k: 0,
            ema_acceptance_alpha: 0.0,
            ema_verify_ms: 0.0,
            helper_timeout_ms: 50,
            prespec_hits: 0,
            prespec_misses: 0,
            prespec_hit_rate: 0.0,
            committed_tokens: 0,
            accepted_draft_tokens: 0,
            rejected_draft_tokens: 0,
            rollbacks: 0,
            helper_timeouts: 0,
            helper_failovers: 0,
            engram_prefetches: 0,
            live_tps: 0.0,
            predicted_tps: 0.0,
            degraded_reason: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cluster_models_serialize_strictly_camel_case_and_round_trip() {
        let drive = StorageDriveProfile {
            drive_root: "C:\\".into(),
            volume_label: "NVME-OS".into(),
            bus_type: StorageBusType::Nvme,
            seq_read_mbps: 6800.0,
            rand4k_iops: 950_000.0,
            total_bytes: 2_000_000_000_000,
            free_bytes: 900_000_000_000,
            is_selected_fastest: true,
            provenance: "measured".into(),
        };
        let d_json = serde_json::to_string(&drive).unwrap();
        assert!(d_json.contains("\"driveRoot\""));
        assert!(d_json.contains("\"busType\":\"nvme\""));
        assert!(d_json.contains("\"seqReadMbps\""));
        assert!(d_json.contains("\"isSelectedFastest\":true"));
        assert_eq!(serde_json::from_str::<StorageDriveProfile>(&d_json).unwrap(), drive);

        let role = ClusterNodeRole::Backbone {
            stage_index: 1,
            layer_start: 16,
            layer_end: 40,
            vram_budget_mb: 22_000,
            ram_budget_mb: 40_000,
            rpc_port: 50052,
            manual_wifi_override: false,
        };
        let r_json = serde_json::to_string(&role).unwrap();
        assert!(r_json.contains("\"role\":\"backbone\""));
        assert!(r_json.contains("\"stageIndex\":1"));
        assert!(r_json.contains("\"manualWifiOverride\":false"));
        assert_eq!(serde_json::from_str::<ClusterNodeRole>(&r_json).unwrap(), role);

        let policy = FastestDrivePolicy::Manual {
            drive_root: "D:\\".into(),
        };
        let p_json = serde_json::to_string(&policy).unwrap();
        assert!(p_json.contains("\"mode\":\"manual\""));
        assert!(p_json.contains("\"driveRoot\":\"D:\\\\\""));
        assert_eq!(serde_json::from_str::<FastestDrivePolicy>(&p_json).unwrap(), policy);

        let cfg = ClusterConfig::default();
        let c_json = serde_json::to_string(&cfg).unwrap();
        assert!(c_json.contains("\"nodeMode\":\"server\""));
        assert!(c_json.contains("\"isCoordinator\":true"));
        assert!(c_json.contains("\"contributeHostHardware\":true"));
        assert!(c_json.contains("\"networkLinkMode\":\"lan\""));
        assert!(c_json.contains("\"transportMode\":\"auto\""));
        assert!(c_json.contains("\"rpcGuardPort\":50052"));
        assert!(c_json.contains("\"verifydPort\":11441"));
        assert!(c_json.contains("\"training\":{"));
        assert!(c_json.contains("\"syncStrategy\":\"diLoCo\""));
        assert!(c_json.contains("\"syncEverySteps\":8"));
        assert!(c_json.contains("\"outerLr\":0.7"));
        assert!(c_json.contains("\"outerMomentum\":0.9"));
        assert!(c_json.contains("\"includeContributingHost\":true"));
        assert_eq!(serde_json::from_str::<ClusterConfig>(&c_json).unwrap(), cfg);
    }

    #[test]
    fn lan_vs_ethernet_mapping_and_machine_role_sync_round_trip() {
        assert_eq!(
            ClusterNetworkLinkMode::from_transport_mode(ClusterTransportMode::EthernetDirect),
            ClusterNetworkLinkMode::Ethernet
        );
        assert_eq!(
            ClusterNetworkLinkMode::from_transport_mode(ClusterTransportMode::EthernetSwitch),
            ClusterNetworkLinkMode::Ethernet
        );
        assert_eq!(
            ClusterNetworkLinkMode::from_transport_mode(ClusterTransportMode::Auto),
            ClusterNetworkLinkMode::Lan
        );
        assert_eq!(
            ClusterNetworkLinkMode::from_transport_mode(ClusterTransportMode::MixedLan),
            ClusterNetworkLinkMode::Lan
        );

        let mut cfg = ClusterConfig::default();
        cfg.set_network_link_mode(ClusterNetworkLinkMode::Ethernet);
        assert_eq!(cfg.network_link_mode, ClusterNetworkLinkMode::Ethernet);
        assert_eq!(cfg.transport_mode, ClusterTransportMode::EthernetDirect);

        // Switching to EthernetSwitch preserves Ethernet link mode
        cfg.set_transport_mode(ClusterTransportMode::EthernetSwitch);
        assert_eq!(cfg.network_link_mode, ClusterNetworkLinkMode::Ethernet);
        assert_eq!(
            ClusterNetworkLinkMode::Ethernet.to_transport_mode(cfg.transport_mode),
            ClusterTransportMode::EthernetSwitch
        );

        // Switching back to LAN maps cleanly to Auto
        cfg.set_network_link_mode(ClusterNetworkLinkMode::Lan);
        assert_eq!(cfg.network_link_mode, ClusterNetworkLinkMode::Lan);
        assert_eq!(cfg.transport_mode, ClusterTransportMode::Auto);

        // Switching to Wi-Fi maps cleanly to WifiLan (no link-local)
        cfg.set_network_link_mode(ClusterNetworkLinkMode::Wifi);
        assert_eq!(cfg.network_link_mode, ClusterNetworkLinkMode::Wifi);
        assert_eq!(cfg.transport_mode, ClusterTransportMode::WifiLan);
        assert!(!cfg.transport_mode.allows_wired_link_local());
        assert_eq!(
            ClusterNetworkLinkMode::from_transport_mode(ClusterTransportMode::WifiLan),
            ClusterNetworkLinkMode::Wifi
        );
        cfg.set_network_link_mode(ClusterNetworkLinkMode::Lan);
        assert_eq!(cfg.transport_mode, ClusterTransportMode::Auto);

        // Machine role sync & contribute_host_hardware behavior
        cfg.set_node_mode(ClusterMachineRole::Host);
        assert!(!cfg.is_coordinator);
        assert!(cfg.local_contributes_hardware());
        cfg.contribute_host_hardware = false;
        assert!(!cfg.local_contributes_hardware());

        cfg.training.enabled = true;
        cfg.training.sync_strategy = ClusterTrainSyncStrategy::SyncDdpGloo;
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("\"nodeMode\":\"host\""));
        assert!(json.contains("\"contributeHostHardware\":false"));
        assert!(json.contains("\"networkLinkMode\":\"lan\""));
        assert!(json.contains("\"syncStrategy\":\"syncDdpGloo\""));
        assert_eq!(serde_json::from_str::<ClusterConfig>(&json).unwrap(), cfg);
    }

    #[test]
    fn contributing_gpu_node_and_host_contribution_report_serialize_exact_camel_case() {
        let node = ContributingGpuNode {
            node_id: "host-workstation".into(),
            machine_name: "WORKSTATION-PC".into(),
            role: "host".into(),
            gpu_name: "RTX 5070 Ti".into(),
            vram_total_mb: 16_384,
            vram_used_mb: 2_048,
            ram_total_mb: 65_536,
            util_pct: 37.5,
            online: true,
            is_local_machine: false,
            ..ContributingGpuNode::default()
        };
        let n_json = serde_json::to_string(&node).unwrap();
        for key in [
            "\"nodeId\":\"host-workstation\"",
            "\"machineName\":\"WORKSTATION-PC\"",
            "\"role\":\"host\"",
            "\"gpuName\":\"RTX 5070 Ti\"",
            "\"vramTotalMb\":16384",
            "\"vramUsedMb\":2048",
            "\"ramTotalMb\":65536",
            "\"utilPct\":37.5",
            "\"online\":true",
            "\"isLocalMachine\":false",
        ] {
            assert!(n_json.contains(key), "Missing {key} in {n_json}");
        }
        assert_eq!(
            serde_json::from_str::<ContributingGpuNode>(&n_json).unwrap(),
            node
        );

        let report = HostContributionReport {
            node_id: "host-workstation".into(),
            machine_name: "WORKSTATION-PC".into(),
            lan_ip: "192.168.1.25".into(),
            contribute_host_hardware: true,
            gpu_name: "RTX 5070 Ti".into(),
            vram_total_mb: 16_384,
            vram_used_mb: 2_048,
            ram_total_mb: 65_536,
            util_pct: 25.0,
        };
        let r_json = serde_json::to_string(&report).unwrap();
        for key in [
            "\"nodeId\":\"host-workstation\"",
            "\"machineName\":\"WORKSTATION-PC\"",
            "\"lanIp\":\"192.168.1.25\"",
            "\"contributeHostHardware\":true",
            "\"gpuName\":\"RTX 5070 Ti\"",
            "\"vramTotalMb\":16384",
            "\"vramUsedMb\":2048",
            "\"ramTotalMb\":65536",
            "\"utilPct\":25.0",
        ] {
            assert!(r_json.contains(key), "Missing {key} in {r_json}");
        }
        assert_eq!(
            serde_json::from_str::<HostContributionReport>(&r_json).unwrap(),
            report
        );
    }

    #[test]
    fn canonical_wire_enums_and_work_unit_spec_match_locked_contract() {
        assert_eq!(serde_json::to_string(&WireLinkClass::EthernetDirect).unwrap(), "\"ethernetDirect\"");
        assert_eq!(serde_json::to_string(&WireLinkClass::EthernetSwitch).unwrap(), "\"ethernetSwitch\"");
        assert_eq!(serde_json::to_string(&WireLinkClass::LanWifi).unwrap(), "\"lanWifi\"");

        assert_eq!(serde_json::to_string(&LeaseState::Active).unwrap(), "\"active\"");
        assert_eq!(serde_json::to_string(&LeaseState::Draining).unwrap(), "\"draining\"");
        assert_eq!(serde_json::to_string(&LeaseState::Expired).unwrap(), "\"expired\"");
        assert_eq!(serde_json::to_string(&LeaseState::OptedOut).unwrap(), "\"opted_out\"");

        assert_eq!(serde_json::to_string(&TrainingTier::FullGpu).unwrap(), "\"full_gpu\"");
        assert_eq!(serde_json::to_string(&TrainingTier::CpuOffload).unwrap(), "\"cpu_offload\"");
        assert_eq!(serde_json::to_string(&TrainingTier::EvalOffload).unwrap(), "\"eval_offload\"");
        assert_eq!(serde_json::to_string(&TrainingTier::SoloExcluded).unwrap(), "\"solo_excluded\"");

        assert_eq!(serde_json::to_string(&InferenceRole::Primary).unwrap(), "\"primary\"");
        assert_eq!(serde_json::to_string(&InferenceRole::RpcBackend).unwrap(), "\"rpc_backend\"");
        assert_eq!(serde_json::to_string(&InferenceRole::SlotWorker).unwrap(), "\"slot_worker\"");
        assert_eq!(serde_json::to_string(&InferenceRole::DraftHelper).unwrap(), "\"draft_helper\"");
        assert_eq!(serde_json::to_string(&InferenceRole::Offline).unwrap(), "\"offline\"");

        assert_eq!(serde_json::to_string(&InferencePoolMode::Solo).unwrap(), "\"solo\"");
        assert_eq!(serde_json::to_string(&InferencePoolMode::WiredRpc).unwrap(), "\"wired_rpc\"");
        assert_eq!(serde_json::to_string(&InferencePoolMode::ParallelSlots).unwrap(), "\"parallel_slots\"");
        assert_eq!(serde_json::to_string(&InferencePoolMode::Hybrid).unwrap(), "\"hybrid\"");

        for (phase, expected) in [
            (WorkerPhase::Idle, "\"idle\""),
            (WorkerPhase::Probing, "\"probing\""),
            (WorkerPhase::SyncingScripts, "\"syncing_scripts\""),
            (WorkerPhase::ProvisioningVenv, "\"provisioning_venv\""),
            (WorkerPhase::SyncingModel, "\"syncing_model\""),
            (WorkerPhase::Ready, "\"ready\""),
            (WorkerPhase::PullingShard, "\"pulling_shard\""),
            (WorkerPhase::Training, "\"training\""),
            (WorkerPhase::UploadingDelta, "\"uploading_delta\""),
            (WorkerPhase::EvalOffload, "\"eval_offload\""),
            (WorkerPhase::RpcServing, "\"rpc_serving\""),
            (WorkerPhase::SlotServing, "\"slot_serving\""),
            (WorkerPhase::Draining, "\"draining\""),
            (WorkerPhase::OfflineSolo, "\"offline_solo\""),
            (WorkerPhase::Error, "\"error\""),
        ] {
            assert_eq!(serde_json::to_string(&phase).unwrap(), expected);
        }

        let slot = WorkUnitSpec::SlotWorker {
            model_tag: "qwen4-35b-a3b:iq4xs".into(),
            model_digest: "deadbeef".into(),
            slot_guard_port: DEFAULT_SLOT_GUARD_PORT,
            local_llama_port: 11436,
            parallel_slots: 4,
            ctx_size: 32768,
            gpu_layers: 99,
            coordinator_ip: "192.168.137.1".into(),
            kv_cache_type: "q8_0".into(),
        };
        let slot_json = serde_json::to_string(&slot).unwrap();
        assert!(slot_json.contains("\"kind\":\"slotWorker\""));
        assert!(slot_json.contains("\"slotGuardPort\":11442"));
        assert!(slot_json.contains("\"coordinatorIp\":\"192.168.137.1\""));
        assert_eq!(serde_json::from_str::<WorkUnitSpec>(&slot_json).unwrap(), slot);

        // Legacy SlotWorker JSON missing kvCacheType deserializes cleanly to "q8_0".
        let legacy_slot_json = r#"{"kind":"slotWorker","modelTag":"qwen4","modelDigest":"abc","slotGuardPort":11442,"localLlamaPort":11436,"parallelSlots":2,"ctxSize":16384,"gpuLayers":99,"coordinatorIp":"192.168.137.1"}"#;
        let legacy_parsed: WorkUnitSpec = serde_json::from_str(legacy_slot_json).unwrap();
        assert!(matches!(legacy_parsed, WorkUnitSpec::SlotWorker { ref kv_cache_type, .. } if kv_cache_type == "q8_0"));

        let shard = WorkUnitSpec::TrainShard {
            session_id: "sess-1".into(),
            round: 2,
            tier: TrainingTier::CpuOffload,
            base_model_tag: "qwen4-35b-a3b:iq4xs".into(),
            base_model_digest: "abc123".into(),
            lora_r: 16,
            lora_alpha: 32,
            target_modules: vec!["q_proj".into(), "v_proj".into()],
            batch_size: 2,
            grad_accum_steps: 8,
            max_seq_len: 2048,
            offload_layers: 12,
            offload_embedding: true,
            sync_every_steps: 20,
            shard_url: "http://192.168.137.1:11438/oflo/cluster/train/rounds/2/shard/host-1".into(),
            recipe: None,
            base_checkpoint_round: None,
            base_checkpoint_sha256: None,
            assigned_steps: None,
            allow_disk_offload: false,
            gpu_device_index: None,
            max_seq_len_cap: None,
            weight_source: None,
            sync_coupling: SyncCoupling::SynchronousWired,
            async_replica: false,
            max_staleness: None,
            preferred_delta_format: None,
            overlap_upload: false,
            coordinator_base_url: None,
        };
        let shard_json = serde_json::to_string(&shard).unwrap();
        assert!(shard_json.contains("\"kind\":\"trainShard\""));
        assert!(shard_json.contains("\"tier\":\"cpu_offload\""));
        assert!(shard_json.contains("\"offloadLayers\":12"));
        assert!(shard_json.contains("\"offloadEmbedding\":true"));
        assert_eq!(serde_json::from_str::<WorkUnitSpec>(&shard_json).unwrap(), shard);

        let router_push = RouterBackendsPushPayload {
            cluster_epoch: 5,
            pool_mode: InferencePoolMode::ParallelSlots,
            rpc_reconfiguring: false,
            primary: RouterBackendEntry {
                node_id: "server-1".into(),
                base_url: "http://127.0.0.1:11436".into(),
                max_slots: 4,
                weight: 1.5,
                auth_token: String::new(),
                link_class: WireLinkClass::EthernetDirect,
            },
            workers: vec![RouterBackendEntry {
                node_id: "host-1".into(),
                base_url: "http://192.168.137.2:11442".into(),
                max_slots: 2,
                weight: 1.0,
                auth_token: "tok".into(),
                link_class: WireLinkClass::EthernetDirect,
            }],
        };
        let rp_json = serde_json::to_string(&router_push).unwrap();
        assert!(rp_json.contains("\"clusterEpoch\":5"));
        assert!(rp_json.contains("\"poolMode\":\"parallel_slots\""));
        assert!(rp_json.contains("\"rpcReconfiguring\":false"));
        assert!(rp_json.contains("\"linkClass\":\"ethernetDirect\""));
    }

    #[test]
    fn capability_rpc_server_ready_and_directive_engine_bundle_version_round_trip() {
        let default_cap = ClusterNodeCapability::default();
        assert!(!default_cap.rpc_server_ready);
        assert!(!default_cap.llama_cpp_ready);

        // Missing rpcServerReady in older JSON defaults to false
        let minimal_cap: ClusterNodeCapability =
            serde_json::from_str(r#"{"nodeId":"host-1"}"#).unwrap();
        assert!(!minimal_cap.rpc_server_ready);

        let ready_cap = ClusterNodeCapability {
            node_id: "host-1".into(),
            rpc_server_ready: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        };
        let cap_json = serde_json::to_string(&ready_cap).unwrap();
        assert!(cap_json.contains("\"rpcServerReady\":true"));
        assert!(cap_json.contains("\"llamaCppReady\":true"));
        assert_eq!(
            serde_json::from_str::<ClusterNodeCapability>(&cap_json).unwrap(),
            ready_cap
        );

        let dir = HeartbeatDirective {
            ok: true,
            cluster_epoch: 3,
            lease_state: LeaseState::Active,
            lease_ttl_sec: 12,
            expires_utc: Utc::now(),
            next_heartbeat_sec: 3,
            assigned_training_tier: TrainingTier::SoloExcluded,
            assigned_inference_role: InferenceRole::Offline,
            work_unit_id: None,
            work_unit: WorkUnitSpec::Standby,
            training_bundle_version: Some("train-v1".into()),
            engine_bundle_version: Some("engine-v1".into()),
            desired_model_digest: None,
            desired_model_tag: None,
            coordinator_base_url: None,
            coordinator_endpoints: Vec::new(),
            observed_peer_ip: None,
            effective_link_class: None,
            preferred_delta_format: None,
            message: "ok".into(),
        };
        let dir_json = serde_json::to_string(&dir).unwrap();
        assert!(dir_json.contains("\"engineBundleVersion\":\"engine-v1\""));
        assert_eq!(
            serde_json::from_str::<HeartbeatDirective>(&dir_json).unwrap(),
            dir
        );

        // Missing engineBundleVersion defaults to None
        let without_engine = dir_json.replace(",\"engineBundleVersion\":\"engine-v1\"", "");
        let parsed_without: HeartbeatDirective = serde_json::from_str(&without_engine).unwrap();
        assert_eq!(parsed_without.engine_bundle_version, None);
    }
}

// ============================================================================
// Unified Control Plane Canonical Wire Contract (v2 Elastic Cluster Compute)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum WireLinkClass {
    EthernetDirect,
    EthernetSwitch,
    #[default]
    LanWifi,
}

impl WireLinkClass {
    pub fn is_wired(self) -> bool {
        matches!(self, WireLinkClass::EthernetDirect | WireLinkClass::EthernetSwitch)
    }

    pub fn priority_rank(self) -> u8 {
        match self {
            WireLinkClass::EthernetDirect => 3,
            WireLinkClass::EthernetSwitch => 2,
            WireLinkClass::LanWifi => 1,
        }
    }

    /// Conservative end-to-end link classification: downgrades to the weaker of the two endpoints
    /// so any hop traversing Wi-Fi on either end is classified as `WireLinkClass::LanWifi`.
    pub fn min_conservative(self, other: Self) -> Self {
        if self.priority_rank() <= other.priority_rank() {
            self
        } else {
            other
        }
    }
}

/// Socket-ground-truth listener metadata attached via `axum::Extension` to every per-NIC listener
/// in `start_cluster_daemon_multi_bind`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoundListenerMeta {
    pub local_ip: std::net::IpAddr,
    pub port: u16,
    pub link_class: LinkClass,
    pub wire_link_class: WireLinkClass,
    #[serde(default)]
    pub adapter_name: String,
    #[serde(default)]
    pub is_link_local: bool,
}

/// Synchronization coupling plane for a training participant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SyncCoupling {
    #[default]
    #[serde(alias = "sync_barrier", alias = "SynchronousWired", alias = "synchronousWired")]
    SynchronousWired,
    #[serde(alias = "async_bounded", alias = "BoundedAsyncWifi", alias = "boundedAsyncWifi")]
    BoundedAsyncWifi,
    #[serde(alias = "tier3_offload", alias = "Tier3Offload", alias = "tier3Offload")]
    Tier3Offload,
}

impl SyncCoupling {
    pub fn as_str(self) -> &'static str {
        match self {
            SyncCoupling::SynchronousWired => "synchronous_wired",
            SyncCoupling::BoundedAsyncWifi => "bounded_async_wifi",
            SyncCoupling::Tier3Offload => "tier3_offload",
        }
    }

    /// Wire value used for `X-Oflo-Sync-Mode` HTTP headers and `--sync-mode` Python CLI args.
    pub fn wire_sync_mode(self) -> &'static str {
        match self {
            SyncCoupling::SynchronousWired => "sync_barrier",
            SyncCoupling::BoundedAsyncWifi => "async_bounded",
            SyncCoupling::Tier3Offload => "tier3_offload",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PeerConnectionState {
    #[default]
    Unpaired,
    Connecting,
    Connected,
    Reconnecting,
    Disconnected,
    AuthRejected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionErrorKind {
    #[default]
    None,
    Timeout,
    ConnectionRefused,
    NetworkUnreachable,
    AuthRejected,
    ForbiddenPolicy,
    EpochConflict,
    ServerError,
    InvalidPayload,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WorkerPhase {
    #[default]
    Idle,
    Probing,
    SyncingScripts,
    ProvisioningVenv,
    SyncingModel,
    Ready,
    PullingShard,
    Training,
    UploadingDelta,
    EvalOffload,
    RpcServing,
    SlotServing,
    Draining,
    OfflineSolo,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LeaseState {
    #[default]
    Active,
    Draining,
    Expired,
    OptedOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrainingTier {
    FullGpu,
    CpuOffload,
    EvalOffload,
    #[default]
    SoloExcluded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InferenceRole {
    Primary,
    RpcBackend,
    SlotWorker,
    DraftHelper,
    #[default]
    Offline,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InferencePoolMode {
    #[default]
    Solo,
    WiredRpc,
    SpeculativeDraft,
    ParallelSlots,
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrainMethod {
    #[default]
    #[serde(alias = "Sft", alias = "SFT")]
    Sft,
    #[serde(alias = "Grpo", alias = "GRPO")]
    Grpo,
    #[serde(alias = "Dpo", alias = "DPO")]
    Dpo,
}

impl TrainMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            TrainMethod::Sft => "sft",
            TrainMethod::Grpo => "grpo",
            TrainMethod::Dpo => "dpo",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "grpo" | "rl" => TrainMethod::Grpo,
            "dpo" | "preference" | "preference_rl" => TrainMethod::Dpo,
            _ => TrainMethod::Sft,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ParallelismMode {
    #[default]
    #[serde(alias = "Auto", alias = "AUTO", alias = "solo", alias = "Solo")]
    Auto,
    #[serde(
        alias = "DataParallel",
        alias = "dataParallel",
        alias = "dp",
        alias = "DP",
        alias = "diloco",
        alias = "weighted_diloco",
        alias = "weightedDiloco"
    )]
    DataParallel,
    #[serde(
        alias = "PipelineModelParallel",
        alias = "pipelineModelParallel",
        alias = "pipeline",
        alias = "model_parallel",
        alias = "pp",
        alias = "PP",
        alias = "pipeline_1f1b",
        alias = "pipeline1f1b"
    )]
    PipelineModelParallel,
    #[serde(alias = "Hybrid", alias = "HYBRID")]
    Hybrid,
}

impl ParallelismMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ParallelismMode::Auto => "auto",
            ParallelismMode::DataParallel => "data_parallel",
            ParallelismMode::PipelineModelParallel => "pipeline_model_parallel",
            ParallelismMode::Hybrid => "hybrid",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
            "data_parallel" | "dataparallel" | "dp" | "diloco" | "weighted_diloco" | "weighteddiloco" => {
                ParallelismMode::DataParallel
            }
            "pipeline_model_parallel"
            | "pipelinemodelparallel"
            | "pipeline"
            | "model_parallel"
            | "pp"
            | "pipeline_1f1b"
            | "pipeline1f1b" => ParallelismMode::PipelineModelParallel,
            "hybrid" => ParallelismMode::Hybrid,
            _ => ParallelismMode::Auto,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct RoundTrainingRecipe {
    #[serde(default)]
    pub train_method: TrainMethod,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learning_rate_end: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_decay: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_grad_norm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_on_responses_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packing: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grpo_beta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dpo_beta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_step_start: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_steps_remaining: Option<u64>,
    #[serde(default)]
    pub require_cluster: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct PipelineStagePlan {
    pub node_id: String,
    pub stage_index: usize,
    pub total_stages: usize,
    pub layer_start: u32,
    pub layer_end: u32,
    pub master_addr: String,
    pub master_port: u16,
    pub peer_rank: usize,
    pub world_size: usize,
    #[serde(default = "default_pipeline_schedule")]
    pub schedule: String,
    #[serde(default = "default_pipeline_transport")]
    pub transport: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_device_index: Option<u32>,
    #[serde(default)]
    pub has_embed: bool,
    #[serde(default)]
    pub has_lm_head: bool,
    #[serde(default)]
    pub vram_budget_mb: u64,
    #[serde(default)]
    pub replica_group: usize,
}

fn default_pipeline_schedule() -> String {
    "1f1b".to_string()
}

fn default_pipeline_transport() -> String {
    "gloo".to_string()
}

fn default_work_unit_kv_cache_type() -> String {
    "q8_0".to_string()
}

/// Single-tenant tagged GPU workload assignment.
/// Dual-workload VRAM collisions are unrepresentable in the type system.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum WorkUnitSpec {
    #[default]
    Standby,
    RpcBackbone {
        model_digest: String,
        rpc_guard_port: u16,
        rpc_backend_port: u16,
        coordinator_ip: String,
    },
    SlotWorker {
        model_tag: String,
        model_digest: String,
        slot_guard_port: u16,
        local_llama_port: u16,
        parallel_slots: u32,
        ctx_size: u32,
        gpu_layers: i32,
        coordinator_ip: String,
        #[serde(default = "default_work_unit_kv_cache_type")]
        kv_cache_type: String,
    },
    DraftHelper {
        target_model_digest: String,
        draft_model_tag: String,
        draft_model_path: String,
        draft_port: u16,
        verifyd_port: u16,
        coordinator_ip: String,
        #[serde(default = "default_work_unit_kv_cache_type")]
        kv_cache_type: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ctx_size: Option<u32>,
    },
    TrainShard {
        session_id: String,
        round: u32,
        tier: TrainingTier,
        base_model_tag: String,
        base_model_digest: String,
        lora_r: u32,
        lora_alpha: u32,
        target_modules: Vec<String>,
        batch_size: u32,
        grad_accum_steps: u32,
        max_seq_len: u32,
        offload_layers: u32,
        offload_embedding: bool,
        sync_every_steps: u32,
        shard_url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        recipe: Option<RoundTrainingRecipe>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_checkpoint_round: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_checkpoint_sha256: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assigned_steps: Option<u32>,
        #[serde(default)]
        allow_disk_offload: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpu_device_index: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_seq_len_cap: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_source: Option<String>,
        #[serde(default)]
        sync_coupling: SyncCoupling,
        #[serde(default)]
        async_replica: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_staleness: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preferred_delta_format: Option<String>,
        #[serde(default)]
        overlap_upload: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        coordinator_base_url: Option<String>,
    },
    TrainPipelineStage {
        session_id: String,
        round: u32,
        base_model_tag: String,
        base_model_digest: String,
        lora_r: u32,
        lora_alpha: u32,
        target_modules: Vec<String>,
        batch_size: u32,
        grad_accum_steps: u32,
        max_seq_len: u32,
        stage_plan: PipelineStagePlan,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        recipe: Option<RoundTrainingRecipe>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_checkpoint_round: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        base_checkpoint_sha256: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        shard_url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        coordinator_base_url: Option<String>,
    },
    TrainEvalOffload {
        session_id: String,
        round: u32,
        base_model_tag: String,
        base_model_digest: String,
        task_kinds: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint_round: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint_sha256: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gpu_device_index: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        coordinator_base_url: Option<String>,
    },
    /// Containerized (or native MPS/fallback) distributed training worker launched by `oflo-node`
    /// or `oflo-mcp worker` after draining all local inference processes (`ollama`/`llama-server`/`rpc-server`).
    ContainerTrainWorker {
        run_id: String,
        coordinator_host: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        coordinator_backup_hosts: Vec<String>,
        #[serde(default = "default_control_port")]
        control_port: u16,
        #[serde(default = "default_tensor_port")]
        tensor_port: u16,
        #[serde(default)]
        expected_nodes: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model_id: Option<String>,
        #[serde(default = "default_train_method")]
        workload: String,
        #[serde(default = "default_trainer_backend")]
        trainer_backend: String,
        #[serde(default = "default_container_parallelism")]
        parallelism_mode: String,
        #[serde(default)]
        cluster_token: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        image_tag: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        runtime_mode: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        advertise_ip: Option<String>,
        #[serde(default = "default_true")]
        drain_inference_before_launch: bool,
        #[serde(default)]
        continuous: bool,
        #[serde(default = "default_steps_per_round")]
        steps_per_round: u32,
        #[serde(default)]
        max_rounds: u32,
        #[serde(default = "default_max_consecutive_restarts")]
        max_consecutive_restarts: u32,
        #[serde(default = "default_restart_backoff_base_ms")]
        restart_backoff_base_ms: u64,
        #[serde(default = "default_restart_backoff_max_ms")]
        restart_backoff_max_ms: u64,
        #[serde(default = "default_rollback_eval_tolerance")]
        rollback_eval_tolerance: f64,
        #[serde(default)]
        restart_epoch: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DraftModelDescriptor {
    pub tag: String,
    #[serde(default)]
    pub digest: String,
    #[serde(default)]
    pub path: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub size_mb: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineInferenceStage {
    pub stage_index: u32,
    pub node_id: String,
    pub device_label: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub allocated_vram_mb: u64,
    pub tensor_split_weight: f64,
    pub is_rpc: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpc_endpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeActivitySummary {
    pub node_id: String,
    pub host_name: String,
    pub gpu_name: String,
    pub vram_total_mb: u64,
    pub link_class: WireLinkClass,
    pub precise_activity: String,
    pub expected_vram_load_pct: f64,
    pub expected_compute_load_pct: f64,
    pub allocated_vram_mb: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_stages: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DraftHelperAssignment {
    pub node_id: String,
    pub draft_model_tag: String,
    pub draft_model_path: String,
    pub helper_url: String,
    pub link_class: WireLinkClass,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterNodeCapability {
    pub node_id: String,
    #[serde(default)]
    pub host_name: String,
    #[serde(default)]
    pub role: String,
    #[serde(default = "default_true")]
    pub contribute_hardware: bool,
    #[serde(default = "default_true")]
    pub online: bool,
    #[serde(default)]
    pub gpu_vendor: String,
    #[serde(default)]
    pub gpu_name: String,
    #[serde(default)]
    pub vram_total_mb: u64,
    #[serde(default)]
    pub vram_free_mb: u64,
    #[serde(default)]
    pub gpu_util_pct: f64,
    #[serde(default)]
    pub ram_total_mb: u64,
    #[serde(default)]
    pub ram_free_mb: u64,
    #[serde(default)]
    pub fastest_drive_path: String,
    #[serde(default)]
    pub free_disk_gb: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nvme_seq_read_mbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nvme_gen: Option<String>,
    #[serde(default)]
    pub link_class: WireLinkClass,
    #[serde(default)]
    pub preferred_ip: String,
    #[serde(default)]
    pub estimated_bandwidth_mbps: f64,
    #[serde(default)]
    pub cached_model_digests: Vec<String>,
    #[serde(default)]
    pub training_venv_ready: bool,
    #[serde(default)]
    pub unsloth_available: bool,
    #[serde(default)]
    pub llama_cpp_ready: bool,
    #[serde(default)]
    pub rpc_server_ready: bool,
    #[serde(default = "default_rpc_guard_port")]
    pub rpc_server_port: u16,
    #[serde(default = "default_slot_guard_port")]
    pub local_inference_port: u16,
    #[serde(default)]
    pub worker_phase: WorkerPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_error_domain: Option<WorkerErrorDomain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_progress_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_steps_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_bw_gbps: Option<f64>,
    #[serde(default)]
    pub all_cluster_ips: Vec<String>,
    #[serde(default)]
    pub disk_offload_allowed: bool,
    #[serde(default)]
    pub eval_lora_capable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_device_index: Option<u32>,
    #[serde(default)]
    pub gpus: Vec<GpuDeviceSpec>,
    #[serde(default)]
    pub device_slot_id: String,
    #[serde(default)]
    pub supported_delta_formats: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_goodput_mbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_ready: Option<bool>,
    #[serde(default)]
    pub available_draft_models: Vec<DraftModelDescriptor>,
    #[serde(default = "Utc::now")]
    pub last_heartbeat_utc: DateTime<Utc>,
}

impl Default for ClusterNodeCapability {
    fn default() -> Self {
        Self {
            node_id: String::new(),
            host_name: String::new(),
            role: "host".to_string(),
            contribute_hardware: true,
            online: true,
            gpu_vendor: String::new(),
            gpu_name: String::new(),
            vram_total_mb: 0,
            vram_free_mb: 0,
            gpu_util_pct: 0.0,
            ram_total_mb: 0,
            ram_free_mb: 0,
            fastest_drive_path: String::new(),
            free_disk_gb: 0.0,
            nvme_seq_read_mbps: None,
            nvme_gen: None,
            link_class: WireLinkClass::LanWifi,
            preferred_ip: String::new(),
            estimated_bandwidth_mbps: 100.0,
            cached_model_digests: Vec::new(),
            training_venv_ready: false,
            unsloth_available: false,
            llama_cpp_ready: false,
            rpc_server_ready: false,
            rpc_server_port: DEFAULT_RPC_GUARD_PORT,
            local_inference_port: DEFAULT_SLOT_GUARD_PORT,
            worker_phase: WorkerPhase::Idle,
            worker_error: None,
            worker_error_domain: None,
            sync_progress_pct: None,
            observed_steps_per_sec: None,
            gpu_bw_gbps: None,
            all_cluster_ips: Vec::new(),
            disk_offload_allowed: false,
            eval_lora_capable: false,
            gpu_device_index: None,
            gpus: Vec::new(),
            device_slot_id: String::new(),
            supported_delta_formats: Vec::new(),
            measured_goodput_mbps: None,
            warm_ready: None,
            available_draft_models: Vec::new(),
            last_heartbeat_utc: Utc::now(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterLeaseRecord {
    pub node_id: String,
    pub lease_state: LeaseState,
    pub cluster_epoch: u64,
    pub issued_utc: DateTime<Utc>,
    pub expires_utc: DateTime<Utc>,
    #[serde(default)]
    pub lease_ttl_sec: u64,
    #[serde(default)]
    pub effective_link_class: WireLinkClass,
    #[serde(default)]
    pub sync_coupling: SyncCoupling,
    pub assigned_training_tier: TrainingTier,
    pub assigned_inference_role: InferenceRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_work_unit_id: Option<String>,
    #[serde(default)]
    pub assigned_work_unit: WorkUnitSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_peer_ip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinator_route_ip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_rtt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_slot_id: Option<String>,
    /// Number of consecutive healthy heartbeats since the node joined or reconnected.
    /// Workers require >= 2 consecutive healthy heartbeats before promotion into active RPC placement.
    #[serde(default)]
    pub consecutive_healthy_heartbeats: u32,
    pub capability: ClusterNodeCapability,
}

impl ClusterLeaseRecord {
    /// 2-heartbeat promotion hysteresis: coordinator/server nodes promote immediately;
    /// remote worker nodes must sustain >= 2 consecutive healthy heartbeats before RPC placement.
    pub fn is_promoted_for_placement(&self) -> bool {
        if self.lease_state != LeaseState::Active {
            return false;
        }
        self.capability.role.eq_ignore_ascii_case("server")
            || self.consecutive_healthy_heartbeats >= 2
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterErrorEntry {
    pub node_id: String,
    pub code: String,
    pub message: String,
    pub observed_utc: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeartbeatRequest {
    #[serde(default)]
    pub cluster_epoch: Option<u64>,
    #[serde(default)]
    pub lease_ttl_sec: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_rtt_ms: Option<f64>,
    #[serde(default)]
    pub capability: Option<ClusterNodeCapability>,
    #[serde(flatten)]
    pub flat_capability: Option<ClusterNodeCapability>,
}

impl HeartbeatRequest {
    pub fn into_capability(self) -> Option<ClusterNodeCapability> {
        self.capability.or(self.flat_capability)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeartbeatDirective {
    pub ok: bool,
    pub cluster_epoch: u64,
    pub lease_state: LeaseState,
    pub lease_ttl_sec: u64,
    pub expires_utc: DateTime<Utc>,
    pub next_heartbeat_sec: u64,
    pub assigned_training_tier: TrainingTier,
    pub assigned_inference_role: InferenceRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work_unit_id: Option<String>,
    pub work_unit: WorkUnitSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_bundle_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_bundle_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub desired_model_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub desired_model_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinator_base_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub coordinator_endpoints: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_peer_ip: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_link_class: Option<WireLinkClass>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preferred_delta_format: Option<String>,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LeaseReleaseRequest {
    pub node_id: String,
    #[serde(default)]
    pub cluster_epoch: Option<u64>,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerWakeRequest {
    #[serde(default)]
    pub cluster_epoch: Option<u64>,
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterConfigPatchRequest {
    #[serde(default)]
    pub enabled: Option<bool>,
    #[serde(default)]
    pub contribute_host_hardware: Option<bool>,
    #[serde(default)]
    pub lease_ttl_sec: Option<u64>,
    #[serde(default)]
    pub model_cache_cap_gb: Option<u64>,
    #[serde(default)]
    pub desired_model_tag: Option<String>,
    #[serde(default)]
    pub desired_model_digest: Option<String>,
    #[serde(default)]
    pub coordinator_ip: Option<String>,
    #[serde(default)]
    pub coordinator_ips: Option<Vec<String>>,
    #[serde(default)]
    pub transport_mode: Option<ClusterTransportMode>,
    #[serde(default)]
    pub force_pipeline_pool: Option<bool>,
    #[serde(default)]
    pub draft_model_tag: Option<String>,
    #[serde(default)]
    pub draft_model_path: Option<String>,
    #[serde(default)]
    pub training_enabled: Option<bool>,
    #[serde(default)]
    pub sync_every_steps: Option<u32>,
    #[serde(default)]
    pub container_engine: Option<bool>,
    #[serde(default)]
    pub trainer_backend: Option<String>,
    #[serde(default)]
    pub require_cluster: Option<bool>,
    #[serde(default)]
    pub allow_degraded_solo: Option<bool>,
    #[serde(default)]
    pub parallelism_mode: Option<String>,
    #[serde(default)]
    pub continuous: Option<bool>,
    #[serde(default)]
    pub steps_per_round: Option<u32>,
    #[serde(default)]
    pub max_rounds: Option<u32>,
    #[serde(default)]
    pub max_consecutive_restarts: Option<u32>,
    #[serde(default)]
    pub restart_backoff_base_ms: Option<u64>,
    #[serde(default)]
    pub restart_backoff_max_ms: Option<u64>,
    #[serde(default)]
    pub rollback_eval_tolerance: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerPhaseUpdateRequest {
    pub phase: WorkerPhase,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub sync_progress_pct: Option<f64>,
    #[serde(default)]
    pub observed_steps_per_sec: Option<f64>,
    #[serde(default)]
    pub training_venv_ready: Option<bool>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterBackendEntry {
    pub node_id: String,
    pub base_url: String,
    pub max_slots: u32,
    pub weight: f64,
    pub auth_token: String,
    pub link_class: WireLinkClass,
}

impl fmt::Debug for RouterBackendEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RouterBackendEntry")
            .field("node_id", &self.node_id)
            .field("base_url", &self.base_url)
            .field("max_slots", &self.max_slots)
            .field("weight", &self.weight)
            .field(
                "auth_token",
                &crate::models::secret_debug_flag(&self.auth_token),
            )
            .field("link_class", &self.link_class)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouterBackendsPushPayload {
    pub cluster_epoch: u64,
    pub pool_mode: InferencePoolMode,
    pub rpc_reconfiguring: bool,
    pub primary: RouterBackendEntry,
    pub workers: Vec<RouterBackendEntry>,
}
