use crate::cluster::halda::{rebalance_after_node_drop, solve_placement};
use crate::cluster::models::{
    ClusterNodeRole, ClusterPeerOverride, ClusterTransportMode, DriveSelectionResult,
    GpuDeviceSpec, LinkClass, MoEModelProfile, NetcodeTelemetry, NodeHardwareProfile,
    PlacementPlan, SessionPhase, StorageDriveProfile, WorkerLease, DEFAULT_CLUSTER_DAEMON_PORT,
    DEFAULT_HELPER_DRAFT_PORT, DEFAULT_RPC_GUARD_PORT,
};
use crate::cluster::profiler::{probe_local_node_hardware, GOODPUT_PROBE_BYTES};
use crate::cluster::roofline::{find_preset, preset_qwen3_30b_a3b_iq4_xs, RooflineParams};
use crate::cluster::rpc_guard::RpcGuardHandle;
use crate::cluster::staging::{ArtifactRelayStore, PINNED_LLAMA_BUILD_REV};
use crate::config::OfloConfigStore;
use crate::control_client::OfloControlClient;
use crate::gguf;
use crate::lan_pairing::{constant_time_eq, LanPairingManager};
use crate::lan_policy;
use crate::lan_server::{is_process_alive, TrainingLockState};
use crate::models::{OfloConfig, ServerModeActionKind};
use crate::server_mode::ServerModeController;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::oneshot;
use uuid::Uuid;

// ============================================================================
// Zero-Zombie Child Process Guard (Windows Job Objects / Unix PR_SET_PDEATHSIG)
// ============================================================================

/// Owns a spawned worker child process (`ggml-rpc-server`, `llama-server`, `oflo-verifyd`) bound
/// to an OS-enforced parent-death mechanism:
/// - Windows: Win32 Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. Closing the job handle
///   (on drop OR abrupt supervisor crash) immediately kills the entire child process tree.
/// - Linux/Unix: `PR_SET_PDEATHSIG = SIGKILL` plus explicit kill on drop.
pub struct ZeroZombieChildGuard {
    child: Child,
    pid: u32,
    #[cfg(windows)]
    job_handle: isize,
}

impl ZeroZombieChildGuard {
    pub fn spawn(mut cmd: Command) -> std::io::Result<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use std::os::windows::process::CommandExt;
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::JobObjects::{
                AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
                SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            };

            cmd.creation_flags(0x0800_0000);
            let mut child = cmd.spawn()?;
            let pid = child.id();

            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if !job.is_null() {
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let ok_set = unsafe {
                    SetInformationJobObject(
                        job,
                        JobObjectExtendedLimitInformation,
                        &info as *const _ as *const _,
                        std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    )
                };
                if ok_set != 0 {
                    let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
                    let ok_assign = unsafe { AssignProcessToJobObject(job, proc_handle) };
                    if ok_assign != 0 {
                        return Ok(Self {
                            child,
                            pid,
                            job_handle: job as isize,
                        });
                    }
                }
                unsafe {
                    let _ = CloseHandle(job);
                }
            }
            // Fallback if nested job assignment was disallowed: still enforce Drop kill.
            let _ = child.try_wait();
            Ok(Self {
                child,
                pid,
                job_handle: 0,
            })
        }

        #[cfg(not(windows))]
        {
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::process::CommandExt;
                unsafe {
                    cmd.pre_exec(|| {
                        // PR_SET_PDEATHSIG = 1, SIGKILL = 9
                        extern "C" {
                            fn prctl(option: i32, arg2: usize, arg3: usize, arg4: usize, arg5: usize) -> i32;
                        }
                        prctl(1, 9, 0, 0, 0);
                        Ok(())
                    });
                }
            }
            let child = cmd.spawn()?;
            let pid = child.id();
            Ok(Self { child, pid })
        }
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn is_alive(&mut self) -> bool {
        match self.child.try_wait() {
            Ok(Some(_)) => false,
            Ok(None) => is_process_alive(self.pid),
            Err(_) => false,
        }
    }

    pub fn terminate_now(&mut self) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::CloseHandle;
            if self.job_handle != 0 {
                unsafe {
                    let _ = CloseHandle(self.job_handle as windows_sys::Win32::Foundation::HANDLE);
                }
                self.job_handle = 0;
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ZeroZombieChildGuard {
    fn drop(&mut self) {
        self.terminate_now();
    }
}

// ============================================================================
// Wire DTOs (100% Parity with Desktop ClusterModels.cs & OfloNode NodeApplianceModels.cs)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterPeerSummary {
    pub node_id: String,
    pub host_name: String,
    pub lan_ip: String,
    pub is_coordinator: bool,
    pub link_class: LinkClass,
    pub link_speed_mbps: u64,
    pub rtt_ms_p50: f64,
    pub goodput_mbps: f64,
    pub gpus: Vec<GpuDeviceSpec>,
    pub vram_total_mb: u64,
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
    pub storage_drives: Vec<StorageDriveProfile>,
    pub selected_model_drive: Option<String>,
    pub llama_build_rev: String,
    pub role: String,
    pub stage_label: String,
    pub manual_wifi_override: bool,
    pub lease_remaining_sec: i64,
    pub online: bool,
    pub healthy: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterStatusSnapshot {
    pub active: bool,
    pub daemon_online: bool,
    pub cluster_epoch: u64,
    pub is_coordinator: bool,
    pub transport_mode: ClusterTransportMode,
    pub active_nic_name: String,
    pub active_nic_ip: String,
    pub active_link_speed_mbps: u64,
    pub peers: Vec<ClusterPeerSummary>,
    pub local_drives: Vec<StorageDriveProfile>,
    pub drive_selection: Option<DriveSelectionResult>,
    pub active_plan: Option<PlacementPlan>,
    pub telemetry: Option<NetcodeTelemetry>,
    pub warnings: Vec<String>,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterPlanRequest {
    #[serde(default)]
    pub model_id: Option<String>,
    #[serde(default)]
    pub model_path: Option<String>,
    #[serde(default)]
    pub alpha: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterRoleUpdateRequest {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub lan_ip: String,
    #[serde(default)]
    pub preferred_role: String,
    #[serde(default)]
    pub manual_wifi_override: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClusterRebalanceRequest {
    #[serde(default)]
    pub dropped_node_id: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterActionResponse {
    pub ok: bool,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<ClusterStatusSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<PlacementPlan>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerLeaseRequest {
    #[serde(default)]
    pub lease_id: Option<String>,
    pub node_id: String,
    pub coordinator_ip: String,
    pub cluster_epoch: u64,
    #[serde(default = "default_ttl_ms")]
    pub ttl_ms: u64,
    #[serde(default = "default_backbone_role")]
    pub role: String,
    #[serde(default)]
    pub model_tag: String,
    #[serde(default)]
    pub layer_start: u32,
    #[serde(default)]
    pub layer_end: u32,
    #[serde(default = "default_rpc_port")]
    pub rpc_port: u16,
    #[serde(default = "default_draft_port")]
    pub draft_port: u16,
}

fn default_ttl_ms() -> u64 {
    15_000
}
fn default_backbone_role() -> String {
    "Backbone".to_string()
}
fn default_rpc_port() -> u16 {
    DEFAULT_RPC_GUARD_PORT
}
fn default_draft_port() -> u16 {
    DEFAULT_HELPER_DRAFT_PORT
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerLeaseResponse {
    pub ok: bool,
    pub lease: WorkerLease,
    pub message: String,
}

// --- OfloNode Appliance Wire DTOs (matching local-aide/oflo-node-ui/Models/NodeApplianceModels.cs) ---

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct NodeCoordinatorInfoDto {
    pub paired: bool,
    pub host_name: String,
    pub ip: String,
    pub port: u16,
    pub pairing_pin: String,
    pub auto_rejoin: bool,
    pub last_seen_utc: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeNetworkInfoDto {
    pub transport_mode: ClusterTransportMode,
    pub link_class: LinkClass,
    pub adapter_name: String,
    pub local_ip: String,
    pub link_speed_mbps: f64,
    pub rtt_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct NodeGpuMetricsDto {
    pub available: bool,
    pub name: String,
    pub vram_total_mb: f64,
    pub vram_used_mb: f64,
    pub vram_free_mb: f64,
    pub temp_c: Option<f64>,
    pub util_pct: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeStorageDriveDto {
    pub drive_root: String,
    pub bus_type: String,
    pub seq_read_mbps: f64,
    pub free_bytes: u64,
    pub is_selected_fastest: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeActiveLeaseDto {
    pub lease_id: String,
    pub cluster_epoch: u64,
    pub role: String,
    pub model_tag: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub rpc_port: u16,
    pub draft_port: u16,
    pub expires_at_utc: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct SweptProcessEntryDto {
    pub pid: i32,
    pub name: String,
    pub ram_mb: f64,
    pub vram_mb: f64,
    pub swept_at_utc: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeServerModeStatusDto {
    pub enabled: bool,
    pub level: String,
    pub profile: String,
    pub cluster_appliance: bool,
    pub phase: String,
    pub baseline_captured: bool,
    pub rollback_available: bool,
    pub swept_process_count: i32,
    pub reclaimed_ram_mb: f64,
    pub reclaimed_vram_mb: f64,
    pub last_sweep_utc: Option<String>,
    pub recent_swept_processes: Vec<SweptProcessEntryDto>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeApplianceStatusDto {
    pub schema_version: u32,
    pub node_id: String,
    pub machine_name: String,
    pub daemon_online: bool,
    pub daemon_version: String,
    pub daemon_url: String,
    pub operating_state: String,
    pub ram_total_mb: f64,
    pub ram_used_mb: f64,
    pub ram_free_mb: f64,
    pub coordinator: NodeCoordinatorInfoDto,
    pub network: NodeNetworkInfoDto,
    pub gpu: NodeGpuMetricsDto,
    pub drives: Vec<NodeStorageDriveDto>,
    pub active_lease: Option<NodeActiveLeaseDto>,
    pub server_mode: NodeServerModeStatusDto,
    pub status_message: String,
    pub updated_utc: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeJoinRequest {
    pub ip: String,
    #[serde(default)]
    pub pin: String,
    #[serde(default)]
    pub transport_mode: Option<String>,
    #[serde(default = "default_true_bool")]
    pub auto_rejoin: bool,
    /// Coordinator pairing port (defaults to `:11435` `LanStatsServer` / `lan_server`).
    #[serde(default)]
    pub monitor_port: Option<u16>,
}

fn default_true_bool() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeTransportRequest {
    pub transport_mode: String,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct NodeServerModeActionRequest {
    #[serde(default)]
    pub action: String,
    #[serde(default)]
    pub level: String,
    #[serde(default = "default_true_bool")]
    pub cluster_appliance: bool,
    #[serde(default)]
    pub dry_run: bool,
    #[serde(default)]
    pub revert_boot_tier: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeCommandResultDto {
    pub ok: bool,
    pub message: String,
    pub exit_code: i32,
    pub dry_run: bool,
    pub would_kill_count: i32,
    pub estimated_reclaimed_mb: f64,
    pub swept_processes: Vec<SweptProcessEntryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_status: Option<NodeApplianceStatusDto>,
}

// ============================================================================
// Cluster Supervisor State & Security Boundaries
// ============================================================================

struct ActiveWorkerRuntime {
    lease: WorkerLease,
    role: String,
    model_tag: String,
    layer_start: u32,
    layer_end: u32,
    rpc_port: u16,
    draft_port: u16,
    child: Option<ZeroZombieChildGuard>,
    rpc_guard: Option<RpcGuardHandle>,
}

pub struct ClusterSupervisorState {
    pub node_id: String,
    pub config_store: Arc<OfloConfigStore>,
    pub pairing: Arc<LanPairingManager>,
    pub server_mode: Arc<ServerModeController>,
    pub artifact_relay: ArtifactRelayStore,
    pub bound_port: Mutex<u16>,
    pub local_profile: Mutex<NodeHardwareProfile>,
    pub peers: Mutex<BTreeMap<String, NodeHardwareProfile>>,
    pub active: Mutex<bool>,
    pub cluster_epoch: Mutex<u64>,
    pub active_plan: Mutex<Option<PlacementPlan>>,
    pub telemetry: Mutex<Option<NetcodeTelemetry>>,
    worker_runtime: Mutex<Option<ActiveWorkerRuntime>>,
    paired_coordinator: Mutex<NodeCoordinatorInfoDto>,
    /// Injectable override for deterministic unit tests (testing physical wired 169.254/16 vs Wi-Fi).
    pub wired_link_local_nic_override: Option<bool>,
    /// Injectable override for testing training-lock 409 mutual exclusion cleanly.
    pub training_lock_override: Option<Arc<dyn Fn() -> TrainingLockState + Send + Sync>>,
}

impl ClusterSupervisorState {
    pub fn new(
        config_store: Arc<OfloConfigStore>,
        pairing: Arc<LanPairingManager>,
        server_mode: Arc<ServerModeController>,
    ) -> Self {
        let cfg = config_store.load();
        let engine_dir = config_store.resolve_engine_dir();
        let node_id = format!(
            "node-{}",
            cfg.machine_name
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
                .collect::<String>()
                .to_ascii_lowercase()
        );
        let local_profile = probe_local_node_hardware(
            if node_id.len() > 5 {
                node_id.clone()
            } else {
                "node-local".to_string()
            },
            cfg.machine_name.clone(),
            cfg.cluster.is_coordinator,
            cfg.cluster.transport_mode,
            cfg.cluster.preferred_nic_name.as_deref(),
            PINNED_LLAMA_BUILD_REV,
            false,
        );

        Self {
            node_id: local_profile.node_id.clone(),
            config_store,
            pairing,
            server_mode,
            artifact_relay: ArtifactRelayStore::new(&engine_dir),
            bound_port: Mutex::new(DEFAULT_CLUSTER_DAEMON_PORT),
            local_profile: Mutex::new(local_profile),
            peers: Mutex::new(BTreeMap::new()),
            active: Mutex::new(false),
            cluster_epoch: Mutex::new(0),
            active_plan: Mutex::new(None),
            telemetry: Mutex::new(None),
            worker_runtime: Mutex::new(None),
            paired_coordinator: Mutex::new(NodeCoordinatorInfoDto {
                port: DEFAULT_CLUSTER_DAEMON_PORT,
                auto_rejoin: true,
                ..NodeCoordinatorInfoDto::default()
            }),
            wired_link_local_nic_override: None,
            training_lock_override: None,
        }
    }

    pub fn has_physical_wired_link_local_nic(&self) -> bool {
        if let Some(ov) = self.wired_link_local_nic_override {
            return ov;
        }
        lan_policy::get_local_cluster_interfaces(ClusterTransportMode::EthernetDirect, None)
            .iter()
            .any(|c| c.is_link_local && c.iface.link_class == LinkClass::WiredEthernet)
    }

    pub fn evaluate_training_lock(&self) -> TrainingLockState {
        if let Some(ref f) = self.training_lock_override {
            return f();
        }
        let cfg = self.config_store.load();
        let state_dir = self.config_store.resolve_training_dir(Some(&cfg)).join("state");
        let run_lock_path = state_dir.join("run-lock.json");
        let pid = fs::read_to_string(&run_lock_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(s.trim_start_matches('\u{feff}')).ok())
            .and_then(|v| v.get("pid").and_then(Value::as_u64))
            .map(|p| p as u32)
            .unwrap_or(0);
        let alive = pid > 0 && is_process_alive(pid);
        TrainingLockState {
            active_locked: alive,
            pid_alive: alive,
            live_pid: if alive { pid } else { 0 },
            paused_for_query: false,
            reason: if alive {
                "training_pid_alive".to_string()
            } else {
                "unlocked".to_string()
            },
        }
    }

    pub fn register_peer(&self, peer: NodeHardwareProfile) {
        self.peers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(peer.node_id.clone(), peer);
    }

    pub fn current_epoch(&self) -> u64 {
        *self.cluster_epoch.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn active_worker_lease(&self) -> Option<WorkerLease> {
        self.worker_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|w| w.lease.clone())
    }

    /// Attaches a `ZeroZombieChildGuard` to the currently active worker lease (for tests & worker spawns).
    pub fn attach_worker_child(&self, child: ZeroZombieChildGuard) -> Result<(), String> {
        let mut guard = self
            .worker_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(ref mut rt) = *guard else {
            return Err("No active worker lease to attach child process to.".to_string());
        };
        if let Some(mut old) = rt.child.take() {
            old.terminate_now();
        }
        rt.child = Some(child);
        Ok(())
    }

    /// Reaps any expired worker lease and terminates its Job-Object-bound child process + `rpc_guard`.
    /// Returns `true` if an expired lease was reaped.
    pub async fn reap_expired_worker_lease(&self, now: DateTime<Utc>) -> bool {
        let expired = {
            let mut guard = self
                .worker_runtime
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref rt) = *guard {
                if now >= rt.lease.expires_at_utc {
                    guard.take()
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some(mut rt) = expired {
            if let Some(mut child) = rt.child.take() {
                child.terminate_now();
            }
            if let Some(guard_handle) = rt.rpc_guard.take() {
                guard_handle.shutdown().await;
            }
            return true;
        }
        false
    }

    pub async fn stop_worker_runtime(&self) -> bool {
        let taken = self
            .worker_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(mut rt) = taken {
            if let Some(mut child) = rt.child.take() {
                child.terminate_now();
            }
            if let Some(guard_handle) = rt.rpc_guard.take() {
                guard_handle.shutdown().await;
            }
            return true;
        }
        false
    }

    pub fn resolve_model_profile(&self, req_model_id: Option<&str>, req_model_path: Option<&str>) -> MoEModelProfile {
        if let Some(p) = req_model_path.map(str::trim).filter(|s| !s.is_empty()) {
            let path = Path::new(p);
            if let Some(profile) = gguf::build_moe_model_profile_from_paths(p, &[path]) {
                return profile;
            }
        }
        if let Some(id) = req_model_id.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(preset) = find_preset(id) {
                return preset;
            }
        }
        let cfg = self.config_store.load();
        if !cfg.active_model.gguf_paths.is_empty() {
            if let Some(profile) = gguf::build_moe_model_profile_from_paths(
                &cfg.active_model.tag,
                &cfg.active_model.gguf_paths,
            ) {
                return profile;
            }
        }
        if !cfg.active_model.tag.trim().is_empty() {
            if let Some(preset) = find_preset(&cfg.active_model.tag) {
                return preset;
            }
        }
        preset_qwen3_30b_a3b_iq4_xs()
    }

    pub fn collect_all_nodes(&self) -> Vec<NodeHardwareProfile> {
        let local = self
            .local_profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let peers_map = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        let mut nodes = Vec::with_capacity(1 + peers_map.len());
        nodes.push(local);
        for p in peers_map.values() {
            if p.node_id != nodes[0].node_id {
                nodes.push(p.clone());
            }
        }
        nodes
    }

    pub fn compute_plan(
        &self,
        model: &MoEModelProfile,
        alpha_override: Option<f64>,
        dropped_node_id: Option<&str>,
    ) -> PlacementPlan {
        let cfg = self.config_store.load();
        let nodes = self.collect_all_nodes();
        let mut params = RooflineParams::default();
        if let Some(a) = alpha_override {
            params.acceptance_alpha = a.clamp(0.1, 0.99);
        }
        params.manual_k = cfg.cluster.manual_k_override;
        if let Some(drop_id) = dropped_node_id {
            rebalance_after_node_drop(model, &nodes, drop_id, &cfg.cluster, params)
        } else {
            solve_placement(model, &nodes, &cfg.cluster, params)
        }
    }

    pub fn build_cluster_status(&self) -> ClusterStatusSnapshot {
        let cfg = self.config_store.load();
        let active = *self.active.lock().unwrap_or_else(|e| e.into_inner());
        let epoch = self.current_epoch();
        let plan = self
            .active_plan
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let telemetry = self
            .telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let nodes = self.collect_all_nodes();
        let local = nodes.first().cloned().unwrap_or_default();

        let ifaces = lan_policy::get_local_cluster_interfaces(
            cfg.cluster.transport_mode,
            cfg.cluster.preferred_nic_name.as_deref(),
        );
        let (nic_name, nic_ip, nic_speed) = if let Some(c) = ifaces.first() {
            (
                c.adapter_name.clone(),
                c.iface.address.to_string(),
                c.iface.link_speed_mbps,
            )
        } else {
            (
                "loopback".to_string(),
                local.lan_ip.clone(),
                local.link_speed_mbps,
            )
        };

        let peers: Vec<ClusterPeerSummary> = nodes
            .iter()
            .map(|n| {
                let (role_str, stage_label, wifi_ov) = plan
                    .as_ref()
                    .and_then(|p| p.assignments.iter().find(|a| a.node_id == n.node_id))
                    .map(|a| match &a.role {
                        ClusterNodeRole::Coordinator {
                            layer_start,
                            layer_end,
                            ..
                        } => (
                            "coordinator".to_string(),
                            format!("Stage 0 (L{layer_start}..{layer_end})"),
                            false,
                        ),
                        ClusterNodeRole::Backbone {
                            stage_index,
                            layer_start,
                            layer_end,
                            manual_wifi_override,
                            ..
                        } => (
                            "backbone".to_string(),
                            format!("Stage {stage_index} (L{layer_start}..{layer_end})"),
                            *manual_wifi_override,
                        ),
                        ClusterNodeRole::ElasticHelper { .. } => {
                            ("helper".to_string(), "Elastic Draft Helper".to_string(), false)
                        }
                        ClusterNodeRole::Offline { reason } => {
                            ("offline".to_string(), reason.clone(), false)
                        }
                    })
                    .unwrap_or_else(|| {
                        (
                            if n.is_coordinator {
                                "coordinator".to_string()
                            } else {
                                "auto".to_string()
                            },
                            String::new(),
                            false,
                        )
                    });

                ClusterPeerSummary {
                    node_id: n.node_id.clone(),
                    host_name: n.host_name.clone(),
                    lan_ip: n.lan_ip.clone(),
                    is_coordinator: n.is_coordinator,
                    link_class: n.link_class,
                    link_speed_mbps: n.link_speed_mbps,
                    rtt_ms_p50: n.estimated_rtt_ms(),
                    goodput_mbps: n.estimated_goodput_mbps(),
                    gpus: n.gpus.clone(),
                    vram_total_mb: n.total_vram_mb(),
                    ram_total_mb: n.ram_total_mb,
                    ram_free_mb: n.ram_free_mb,
                    storage_drives: n.storage_drives.clone(),
                    selected_model_drive: n.selected_model_drive.clone(),
                    llama_build_rev: n.llama_build_rev.clone(),
                    role: role_str,
                    stage_label,
                    manual_wifi_override: wifi_ov,
                    lease_remaining_sec: if active {
                        (cfg.cluster.lease_ttl_ms / 1000) as i64
                    } else {
                        0
                    },
                    online: n.online,
                    healthy: n.online,
                }
            })
            .collect();

        let warnings = plan
            .as_ref()
            .map(|p| p.advisories.clone())
            .unwrap_or_default();
        let drive_selection = plan.as_ref().map(|p| p.drive_selection.clone());

        ClusterStatusSnapshot {
            active,
            daemon_online: true,
            cluster_epoch: epoch,
            is_coordinator: cfg.cluster.is_coordinator,
            transport_mode: cfg.cluster.transport_mode,
            active_nic_name: nic_name,
            active_nic_ip: nic_ip,
            active_link_speed_mbps: nic_speed,
            peers,
            local_drives: local.storage_drives,
            drive_selection,
            active_plan: plan,
            telemetry,
            warnings,
            message: if active {
                format!("LAN Cluster active (epoch #{epoch}).")
            } else {
                "LAN Cluster daemon ready (standby).".to_string()
            },
        }
    }

    pub fn build_node_appliance_status(&self) -> NodeApplianceStatusDto {
        let cfg = self.config_store.load();
        let local = self
            .local_profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let port = *self.bound_port.lock().unwrap_or_else(|e| e.into_inner());
        let sm = self.server_mode.read_status();
        let rec = sm.effective_reclaimed();
        let coord = self
            .paired_coordinator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        let active_lease = {
            let guard = self
                .worker_runtime
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|rt| NodeActiveLeaseDto {
                lease_id: rt.lease.lease_id.clone(),
                cluster_epoch: rt.lease.cluster_epoch,
                role: rt.role.clone(),
                model_tag: rt.model_tag.clone(),
                layer_start: rt.layer_start,
                layer_end: rt.layer_end,
                rpc_port: rt.rpc_port,
                draft_port: rt.draft_port,
                expires_at_utc: Some(rt.lease.expires_at_utc.to_rfc3339()),
            })
        };

        let operating_state = match active_lease.as_ref().map(|l| l.role.as_str()) {
            Some("Backbone") => "ActiveBackbone",
            Some("ElasticHelper") => "ElasticHelper",
            _ => "Ready",
        }
        .to_string();

        let gpu_dto = if let Some(g) = local.gpus.first() {
            NodeGpuMetricsDto {
                available: true,
                name: g.name.clone(),
                vram_total_mb: g.vram_total_mb as f64,
                vram_used_mb: g.vram_total_mb.saturating_sub(g.vram_free_mb) as f64,
                vram_free_mb: g.vram_free_mb as f64,
                temp_c: None,
                util_pct: None,
            }
        } else {
            NodeGpuMetricsDto::default()
        };

        let drives: Vec<NodeStorageDriveDto> = local
            .storage_drives
            .iter()
            .map(|d| NodeStorageDriveDto {
                drive_root: d.drive_root.clone(),
                bus_type: format!("{:?}", d.bus_type),
                seq_read_mbps: d.seq_read_mbps,
                free_bytes: d.free_bytes,
                is_selected_fastest: d.is_selected_fastest,
            })
            .collect();

        let ifaces = lan_policy::get_local_cluster_interfaces(
            cfg.cluster.transport_mode,
            cfg.cluster.preferred_nic_name.as_deref(),
        );
        let adapter_name = ifaces
            .first()
            .map(|i| i.adapter_name.clone())
            .unwrap_or_else(|| "loopback".to_string());

        let ram_used_mb = local.ram_total_mb.saturating_sub(local.ram_free_mb) as f64;
        NodeApplianceStatusDto {
            schema_version: 1,
            node_id: local.node_id,
            machine_name: cfg.machine_name,
            daemon_online: true,
            daemon_version: env!("CARGO_PKG_VERSION").to_string(),
            daemon_url: format!("http://127.0.0.1:{port}"),
            operating_state,
            ram_total_mb: local.ram_total_mb as f64,
            ram_used_mb,
            ram_free_mb: local.ram_free_mb as f64,
            coordinator: coord,
            network: NodeNetworkInfoDto {
                transport_mode: cfg.cluster.transport_mode,
                link_class: local.link_class,
                adapter_name,
                local_ip: local.lan_ip,
                link_speed_mbps: local.link_speed_mbps as f64,
                rtt_ms: None,
            },
            gpu: gpu_dto,
            drives,
            active_lease,
            server_mode: NodeServerModeStatusDto {
                enabled: sm.enabled,
                level: if sm.active_level.is_empty() {
                    "Aggressive".to_string()
                } else {
                    sm.active_level
                },
                profile: sm
                    .active_profile
                    .unwrap_or_else(|| "DedicatedAI".to_string()),
                cluster_appliance: true,
                phase: sm.phase,
                baseline_captured: true,
                rollback_available: true,
                swept_process_count: rec.processes_trimmed_count.max(0),
                reclaimed_ram_mb: rec.ram_reclaimed_mb,
                reclaimed_vram_mb: rec.gpu_vram_freed_mb,
                last_sweep_utc: sm.last_updated_utc,
                recent_swept_processes: Vec::new(),
            },
            status_message: "OfloNode cluster appliance daemon online.".to_string(),
            updated_utc: Utc::now().to_rfc3339(),
        }
    }
}

// ============================================================================
// Security Boundary Checks (RFC1918 + Wired-Only 169.254/16 + Strict Bearer)
// ============================================================================

/// Enforces the cluster LAN boundary (Invariant #8):
/// - Loopback and RFC1918 private LAN allowed.
/// - RFC 3927 `169.254.0.0/16` allowed ONLY when `allow_wired_link_local && has_local_wired_ll_nic`.
/// - Tailscale `100.64.0.0/10` and public IPs strictly rejected with `403 Forbidden`.
pub fn check_cluster_lan_boundary(
    remote_ip: IpAddr,
    allow_wired_link_local: bool,
    has_local_wired_ll_nic: bool,
) -> Result<(), Response> {
    let norm = lan_policy::normalize_ip(remote_ip);
    let effective_link = if allow_wired_link_local && has_local_wired_ll_nic {
        LinkClass::WiredEthernet
    } else {
        LinkClass::Unknown
    };
    if !lan_policy::is_trusted_cluster_lan_ip(norm, effective_link) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({
                "ok": false,
                "error": "forbidden_cluster_ip",
                "detail": format!("IP '{norm}' is outside permitted private LAN / wired Ethernet Direct ranges.")
            })),
        )
            .into_response());
    }
    Ok(())
}

pub fn check_cluster_auth(
    remote_ip: IpAddr,
    headers: &HeaderMap,
    expected_token: Option<&str>,
    allow_wired_link_local: bool,
    has_local_wired_ll_nic: bool,
) -> Result<(), Response> {
    check_cluster_lan_boundary(remote_ip, allow_wired_link_local, has_local_wired_ll_nic)?;
    if lan_policy::is_loopback(remote_ip) {
        return Ok(());
    }
    let expected = expected_token.unwrap_or("").trim();
    if expected.len() < 24 {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "ok": false, "error": "cluster_token_not_configured" })),
        )
            .into_response());
    }
    let provided = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
        .map(str::trim)
        .or_else(|| {
            headers
                .get("x-local-aide-token")
                .and_then(|v| v.to_str().ok())
                .map(str::trim)
        })
        .unwrap_or("");
    if provided.is_empty() {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "ok": false, "error": "bearer_token_required" })),
        )
            .into_response());
    }
    if !constant_time_eq(provided.as_bytes(), expected.as_bytes()) {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "ok": false, "error": "invalid_bearer_token" })),
        )
            .into_response());
    }
    Ok(())
}

fn guard_cluster_req(
    state: &ClusterSupervisorState,
    remote_ip: IpAddr,
    headers: &HeaderMap,
) -> Result<(), Response> {
    let cfg = state.config_store.load();
    let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
    let has_ll = state.has_physical_wired_link_local_nic();
    let expected = state.pairing.get_expected_host_token();
    check_cluster_auth(remote_ip, headers, expected.as_deref(), allow_ll, has_ll)
}

fn guard_loopback_only(remote_ip: IpAddr) -> Result<(), Response> {
    if !lan_policy::is_loopback(remote_ip) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "ok": false, "error": "loopback_only" })),
        )
            .into_response());
    }
    Ok(())
}

// ============================================================================
// Unified :11438 Axum Router (Cluster Coordinator/Worker + OfloNode Appliance)
// ============================================================================

pub fn build_cluster_router(state: Arc<ClusterSupervisorState>) -> Router {
    Router::new()
        // Coordinator & Peer Cluster routes
        .route("/oflo/cluster/profile", get(handle_cluster_profile))
        .route("/oflo/cluster/ping", get(handle_cluster_ping))
        .route("/oflo/cluster/throughput", get(handle_cluster_throughput))
        .route("/oflo/cluster/status", get(handle_cluster_status))
        .route("/oflo/cluster/plan", post(handle_cluster_plan))
        .route("/oflo/cluster/start", post(handle_cluster_start))
        .route("/oflo/cluster/stop", post(handle_cluster_stop))
        .route("/oflo/cluster/rebalance", post(handle_cluster_rebalance))
        .route("/oflo/cluster/role", post(handle_cluster_role))
        .route("/oflo/cluster/worker/lease", post(handle_worker_lease))
        .route("/oflo/cluster/worker/stop", post(handle_worker_stop))
        .route(
            "/oflo/cluster/artifacts/{sha256}",
            get(handle_artifact_relay),
        )
        // OfloNode standalone appliance local control routes (matching NodeSupervisorClient.cs)
        .route("/oflo/node/status", get(handle_node_status))
        .route("/oflo/node/join", post(handle_node_join))
        .route("/oflo/node/transport", post(handle_node_transport))
        .route("/oflo/node/server-mode/apply", post(handle_node_sm_apply))
        .route("/oflo/node/apply-server-mode", post(handle_node_sm_apply))
        .route("/oflo/node/server-mode/sweep", post(handle_node_sm_sweep))
        .route("/oflo/node/sweep", post(handle_node_sm_sweep))
        .route(
            "/oflo/node/server-mode/restore",
            post(handle_node_sm_restore),
        )
        .route("/oflo/node/restore", post(handle_node_sm_restore))
        .with_state(state)
}

/// Starts the `:11438` unified Cluster Daemon / Worker Supervisor server together with the
/// background deadman lease reaper task.
pub async fn start_cluster_daemon(
    state: Arc<ClusterSupervisorState>,
    bind_ip: IpAddr,
    port: u16,
) -> std::io::Result<(
    SocketAddr,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
)> {
    let listener = tokio::net::TcpListener::bind(SocketAddr::new(bind_ip, port)).await?;
    let local_addr = listener.local_addr()?;
    *state.bound_port.lock().unwrap_or_else(|e| e.into_inner()) = local_addr.port();

    let (tx, mut rx) = oneshot::channel::<()>();
    let reaper_state = Arc::clone(&state);
    let reaper_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        loop {
            interval.tick().await;
            let _ = reaper_state.reap_expired_worker_lease(Utc::now()).await;
        }
    });

    let app = build_cluster_router(Arc::clone(&state))
        .into_make_service_with_connect_info::<SocketAddr>();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = (&mut rx).await;
            })
            .await;
        reaper_task.abort();
        let _ = state.stop_worker_runtime().await;
    });

    Ok((local_addr, tx, handle))
}

// --- Route Handlers ---

async fn handle_cluster_profile(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let profile = st
        .local_profile
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Json(profile).into_response()
}

async fn handle_cluster_ping(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    Json(json!({
        "ok": true,
        "nodeId": st.node_id,
        "clusterEpoch": st.current_epoch(),
        "tsUtc": Utc::now().to_rfc3339(),
    }))
    .into_response()
}

#[derive(Deserialize, Default)]
struct ThroughputQuery {
    #[serde(default)]
    bytes: Option<usize>,
}

async fn handle_cluster_throughput(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<ThroughputQuery>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let size = q
        .bytes
        .unwrap_or(GOODPUT_PROBE_BYTES)
        .clamp(4096, 8 * 1024 * 1024);
    let payload = vec![0x5Au8; size];
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/octet-stream")],
        Body::from(payload),
    )
        .into_response()
}

async fn handle_cluster_status(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    Json(st.build_cluster_status()).into_response()
}

async fn handle_cluster_plan(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<ClusterPlanRequest>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let model = st.resolve_model_profile(req.model_id.as_deref(), req.model_path.as_deref());
    let plan = st.compute_plan(&model, req.alpha, None);
    Json(plan).into_response()
}

async fn handle_cluster_start(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<ClusterPlanRequest>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }

    // Invariant #8: Mutual exclusion with active LoRA training (409 Conflict)
    let train_lock = st.evaluate_training_lock();
    if train_lock.active_locked {
        return (
            StatusCode::CONFLICT,
            Json(ClusterActionResponse {
                ok: false,
                message: format!(
                    "Cannot start LAN Cluster while LoRA training holds the GPU (PID {}, reason={}).",
                    train_lock.live_pid, train_lock.reason
                ),
                status: Some(st.build_cluster_status()),
                plan: None,
            }),
        )
            .into_response();
    }

    let req = body.map(|b| b.0).unwrap_or_default();
    let model = st.resolve_model_profile(req.model_id.as_deref(), req.model_path.as_deref());
    let plan = st.compute_plan(&model, req.alpha, None);

    let next_epoch = {
        let mut ep = st.cluster_epoch.lock().unwrap_or_else(|e| e.into_inner());
        *ep = ep.saturating_add(1);
        *ep
    };
    *st.active.lock().unwrap_or_else(|e| e.into_inner()) = true;
    *st.active_plan.lock().unwrap_or_else(|e| e.into_inner()) = Some(plan.clone());

    let backbone_count = plan
        .assignments
        .iter()
        .filter(|a| {
            matches!(
                a.role,
                ClusterNodeRole::Coordinator { .. } | ClusterNodeRole::Backbone { .. }
            )
        })
        .count();
    let helper_count = plan
        .assignments
        .iter()
        .filter(|a| matches!(a.role, ClusterNodeRole::ElasticHelper { .. }))
        .count();

    *st.telemetry.lock().unwrap_or_else(|e| e.into_inner()) = Some(NetcodeTelemetry {
        active: true,
        cluster_epoch: next_epoch,
        phase: SessionPhase::Idle,
        verify_backend: "oflo-verifyd".to_string(),
        active_backbone_nodes: backbone_count,
        active_helper_nodes: helper_count,
        current_k: plan.roofline.optimal_k,
        ema_acceptance_alpha: plan.roofline.acceptance_alpha,
        ema_verify_ms: plan.roofline.verify_step_ms,
        predicted_tps: plan.roofline.netcode_async_tps,
        ..NetcodeTelemetry::default()
    });

    Json(ClusterActionResponse {
        ok: true,
        message: format!(
            "Cluster started for '{}' at epoch #{next_epoch} ({backbone_count} Backbone, {helper_count} Helper, modeled {:.1} tok/s).",
            plan.model_id, plan.roofline.netcode_async_tps
        ),
        status: Some(st.build_cluster_status()),
        plan: Some(plan),
    })
    .into_response()
}

async fn handle_cluster_stop(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    *st.active.lock().unwrap_or_else(|e| e.into_inner()) = false;
    *st.telemetry.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let _ = st.stop_worker_runtime().await;
    Json(ClusterActionResponse {
        ok: true,
        message: "LAN Cluster stopped and worker leases released.".to_string(),
        status: Some(st.build_cluster_status()),
        plan: None,
    })
    .into_response()
}

async fn handle_cluster_rebalance(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<ClusterRebalanceRequest>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let model = st.resolve_model_profile(req.model_id.as_deref(), None);
    let plan = st.compute_plan(&model, None, req.dropped_node_id.as_deref());
    *st.active_plan.lock().unwrap_or_else(|e| e.into_inner()) = Some(plan.clone());
    Json(ClusterActionResponse {
        ok: true,
        message: format!(
            "Rebalanced placement plan for '{}' (modeled {:.1} tok/s).",
            plan.model_id, plan.roofline.netcode_async_tps
        ),
        status: Some(st.build_cluster_status()),
        plan: Some(plan),
    })
    .into_response()
}

async fn handle_cluster_role(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<ClusterRoleUpdateRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let mut cfg = st.config_store.load();
    let role_norm = req.preferred_role.trim().to_ascii_lowercase();
    let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
    if !req.lan_ip.trim().is_empty()
        && lan_policy::validate_cluster_peer_ip(&req.lan_ip, allow_ll).is_err()
    {
        return (
            StatusCode::FORBIDDEN,
            Json(ClusterActionResponse {
                ok: false,
                message: format!("Rejected untrusted peer IP '{}'.", req.lan_ip),
                status: None,
                plan: None,
            }),
        )
            .into_response();
    }

    cfg.cluster.peer_overrides.retain(|ov| {
        !(ov.node_id == req.node_id && !req.node_id.is_empty())
            && !(ov.lan_ip == req.lan_ip && !req.lan_ip.is_empty())
    });
    cfg.cluster.peer_overrides.push(ClusterPeerOverride {
        node_id: req.node_id.clone(),
        lan_ip: req.lan_ip.clone(),
        preferred_role: Some(role_norm),
        manual_wifi_override: req.manual_wifi_override,
    });
    if let Err(e) = st.config_store.save(cfg, false) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ClusterActionResponse {
                ok: false,
                message: format!("Failed saving role override: {e}"),
                status: None,
                plan: None,
            }),
        )
            .into_response();
    }
    Json(ClusterActionResponse {
        ok: true,
        message: "Updated peer role override.".to_string(),
        status: Some(st.build_cluster_status()),
        plan: None,
    })
    .into_response()
}

async fn handle_worker_lease(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<WorkerLeaseRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }

    // Training mutual exclusion
    let train_lock = st.evaluate_training_lock();
    if train_lock.active_locked {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": "training_lock_active",
                "detail": format!("Worker GPU locked by active LoRA training PID {}", train_lock.live_pid)
            })),
        )
            .into_response();
    }

    // Validate coordinator_ip against cluster LAN policy
    let cfg = st.config_store.load();
    let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
    if lan_policy::validate_cluster_peer_ip(&req.coordinator_ip, allow_ll).is_err() {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({
                "ok": false,
                "error": "forbidden_coordinator_ip",
                "detail": format!("Coordinator IP '{}' violates private cluster LAN policy.", req.coordinator_ip)
            })),
        )
            .into_response();
    }

    // Invariant #7: cluster_epoch split-brain fencing (409 on stale epoch)
    let cur_epoch = st.current_epoch();
    if req.cluster_epoch < cur_epoch {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": "stale_cluster_epoch",
                "currentEpoch": cur_epoch,
                "requestedEpoch": req.cluster_epoch,
            })),
        )
            .into_response();
    }

    *st.cluster_epoch.lock().unwrap_or_else(|e| e.into_inner()) = req.cluster_epoch;
    let now = Utc::now();
    let ttl_ms = req.ttl_ms.clamp(100, 120_000);
    let lease = WorkerLease {
        lease_id: req
            .lease_id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| Uuid::new_v4().to_string()),
        node_id: req.node_id.clone(),
        coordinator_ip: req.coordinator_ip.clone(),
        cluster_epoch: req.cluster_epoch,
        ttl_ms,
        issued_at_utc: now,
        expires_at_utc: now + ChronoDuration::milliseconds(ttl_ms as i64),
    };

    {
        let mut rt_guard = st
            .worker_runtime
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut existing) = *rt_guard {
            // Renew in-place if same lease/epoch, preserving running child & rpc_guard
            existing.lease = lease.clone();
            existing.role = req.role.clone();
            existing.model_tag = req.model_tag.clone();
            existing.layer_start = req.layer_start;
            existing.layer_end = req.layer_end;
            if let Some(ref rg) = existing.rpc_guard {
                let _ = rg.renew_lease(Duration::from_millis(ttl_ms));
            }
        } else {
            *rt_guard = Some(ActiveWorkerRuntime {
                lease: lease.clone(),
                role: req.role.clone(),
                model_tag: req.model_tag.clone(),
                layer_start: req.layer_start,
                layer_end: req.layer_end,
                rpc_port: req.rpc_port,
                draft_port: req.draft_port,
                child: None,
                rpc_guard: None,
            });
        }
    }

    Json(WorkerLeaseResponse {
        ok: true,
        lease,
        message: format!(
            "Granted worker lease at epoch #{} (TTL {} ms).",
            req.cluster_epoch, ttl_ms
        ),
    })
    .into_response()
}

async fn handle_worker_stop(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let stopped = st.stop_worker_runtime().await;
    Json(json!({
        "ok": true,
        "stopped": stopped,
        "message": if stopped { "Worker lease stopped and child reaped." } else { "No active worker lease." }
    }))
    .into_response()
}

async fn handle_artifact_relay(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(sha256): AxumPath<String>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let Some(path) = st.artifact_relay.resolve_verified(&sha256) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "artifact_not_found_or_invalid_sha256" })),
        )
            .into_response();
    };
    match fs::read(&path) {
        Ok(bytes) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "application/octet-stream"),
                (header::CACHE_CONTROL, "immutable"),
            ],
            Body::from(bytes),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

// --- OfloNode Local Appliance Control Handlers (Loopback Only) ---

fn parse_transport_mode_loose(raw: &str) -> ClusterTransportMode {
    match raw.trim().to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "ethernetdirect" | "direct" => ClusterTransportMode::EthernetDirect,
        "ethernetswitch" | "switch" => ClusterTransportMode::EthernetSwitch,
        "mixedlan" | "mixed" => ClusterTransportMode::MixedLan,
        _ => ClusterTransportMode::Auto,
    }
}

async fn handle_node_status(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_loopback_only(addr.ip()) {
        return resp;
    }
    Json(st.build_node_appliance_status()).into_response()
}

async fn handle_node_join(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<NodeJoinRequest>,
) -> Response {
    if let Err(resp) = guard_loopback_only(addr.ip()) {
        return resp;
    }
    let mode = req
        .transport_mode
        .as_deref()
        .map(parse_transport_mode_loose)
        .unwrap_or_else(|| st.config_store.load().cluster.transport_mode);
    let allow_ll = mode.allows_wired_link_local();
    let clean_ip = match lan_policy::validate_cluster_peer_ip(&req.ip, allow_ll) {
        Ok(ip) => ip,
        Err(err) => {
            return (
                StatusCode::FORBIDDEN,
                Json(NodeCommandResultDto {
                    ok: false,
                    message: err,
                    exit_code: 403,
                    dry_run: false,
                    would_kill_count: 0,
                    estimated_reclaimed_mb: 0.0,
                    swept_processes: Vec::new(),
                    updated_status: None,
                }),
            )
                .into_response();
        }
    };

    let clean_pin: String = req.pin.chars().filter(|c| c.is_ascii_digit()).collect();
    if clean_pin.len() != 6 {
        return (
            StatusCode::BAD_REQUEST,
            Json(NodeCommandResultDto {
                ok: false,
                message: "Pairing PIN must be exactly 6 numeric digits.".to_string(),
                exit_code: 400,
                dry_run: false,
                would_kill_count: 0,
                estimated_reclaimed_mb: 0.0,
                swept_processes: Vec::new(),
                updated_status: None,
            }),
        )
            .into_response();
    }

    // Persist transport mode before claim so Cluster EthernetDirect 169.254/16 lan_host sanitizes cleanly.
    let mut pre_cfg: OfloConfig = st.config_store.load();
    pre_cfg.cluster.transport_mode = mode;
    let machine_name = pre_cfg.machine_name.clone();
    let _ = st.config_store.save(pre_cfg, false);

    let monitor_port = req.monitor_port.unwrap_or(11435);
    let client = OfloControlClient::new(Some(Arc::clone(&st.config_store)));
    let claim = client
        .claim_cluster_pair(
            &clean_ip,
            &clean_pin,
            Some(&machine_name),
            monitor_port,
            allow_ll,
            true,
        )
        .await;

    if !claim.ok {
        let http_status = match claim.status_code {
            400 => StatusCode::BAD_REQUEST,
            401 => StatusCode::UNAUTHORIZED,
            403 => StatusCode::FORBIDDEN,
            408 => StatusCode::GATEWAY_TIMEOUT,
            429 => StatusCode::TOO_MANY_REQUESTS,
            0 => StatusCode::BAD_GATEWAY,
            c => StatusCode::from_u16(c).unwrap_or(StatusCode::BAD_GATEWAY),
        };
        let exit_code = http_status.as_u16() as i32;
        return (
            http_status,
            Json(NodeCommandResultDto {
                ok: false,
                message: format!(
                    "Coordinator pairing failed ({clean_ip}:{monitor_port}): {}",
                    claim.error
                ),
                exit_code,
                dry_run: false,
                would_kill_count: 0,
                estimated_reclaimed_mb: 0.0,
                swept_processes: Vec::new(),
                updated_status: None,
            }),
        )
            .into_response();
    }

    let claimed = claim.data.unwrap();
    {
        let mut coord = st
            .paired_coordinator
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        coord.paired = true;
        coord.ip = clean_ip.clone();
        coord.host_name = if claimed.host_name.trim().is_empty() {
            clean_ip.clone()
        } else {
            claimed.host_name.clone()
        };
        coord.port = DEFAULT_CLUSTER_DAEMON_PORT;
        coord.pairing_pin = String::new(); // Never keep claimed one-time PIN in status
        coord.auto_rejoin = req.auto_rejoin;
        coord.last_seen_utc = Some(Utc::now().to_rfc3339());
    }

    Json(NodeCommandResultDto {
        ok: true,
        message: format!(
            "Paired OfloNode with Coordinator {} ({clean_ip}).",
            claimed.host_name
        ),
        exit_code: 0,
        dry_run: false,
        would_kill_count: 0,
        estimated_reclaimed_mb: 0.0,
        swept_processes: Vec::new(),
        updated_status: Some(st.build_node_appliance_status()),
    })
    .into_response()
}

async fn handle_node_transport(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<NodeTransportRequest>,
) -> Response {
    if let Err(resp) = guard_loopback_only(addr.ip()) {
        return resp;
    }
    let mode = parse_transport_mode_loose(&req.transport_mode);
    let mut cfg = st.config_store.load();
    cfg.cluster.transport_mode = mode;
    let _ = st.config_store.save(cfg, false);
    Json(NodeCommandResultDto {
        ok: true,
        message: format!("Transport mode updated to {mode:?}."),
        exit_code: 0,
        dry_run: false,
        would_kill_count: 0,
        estimated_reclaimed_mb: 0.0,
        swept_processes: Vec::new(),
        updated_status: Some(st.build_node_appliance_status()),
    })
    .into_response()
}

fn map_swept_processes_dto(
    res: &crate::models::ServerModeOperationResult,
    dry_run: bool,
) -> (i32, f64, Vec<SweptProcessEntryDto>) {
    let now_ts = Utc::now().to_rfc3339();
    let procs: Vec<SweptProcessEntryDto> = res
        .effective_swept_processes(dry_run)
        .into_iter()
        .map(|p| SweptProcessEntryDto {
            pid: p.pid,
            name: p.name,
            ram_mb: p.ram_mb,
            vram_mb: p.vram_mb,
            swept_at_utc: Some(now_ts.clone()),
        })
        .collect();
    (
        res.effective_would_kill_count(),
        res.effective_estimated_reclaimed_mb(),
        procs,
    )
}

async fn handle_node_sm_apply(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<NodeServerModeActionRequest>>,
) -> Response {
    if let Err(resp) = guard_loopback_only(addr.ip()) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let res = st
        .server_mode
        .execute_cluster_appliance_action(ServerModeActionKind::ApplyClusterAppliance, req.dry_run)
        .await;
    let (would_kill_count, estimated_reclaimed_mb, swept_processes) =
        map_swept_processes_dto(&res, req.dry_run);
    Json(NodeCommandResultDto {
        ok: res.ok,
        message: res.summary,
        exit_code: res.exit_code,
        dry_run: req.dry_run,
        would_kill_count,
        estimated_reclaimed_mb,
        swept_processes,
        updated_status: Some(st.build_node_appliance_status()),
    })
    .into_response()
}

async fn handle_node_sm_sweep(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<NodeServerModeActionRequest>>,
) -> Response {
    if let Err(resp) = guard_loopback_only(addr.ip()) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let res = st
        .server_mode
        .execute_cluster_appliance_action(ServerModeActionKind::SweepProcesses, req.dry_run)
        .await;
    let (would_kill_count, estimated_reclaimed_mb, swept_processes) =
        map_swept_processes_dto(&res, req.dry_run);
    Json(NodeCommandResultDto {
        ok: res.ok,
        message: res.summary,
        exit_code: res.exit_code,
        dry_run: req.dry_run,
        would_kill_count,
        estimated_reclaimed_mb,
        swept_processes,
        updated_status: Some(st.build_node_appliance_status()),
    })
    .into_response()
}

async fn handle_node_sm_restore(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<NodeServerModeActionRequest>>,
) -> Response {
    if let Err(resp) = guard_loopback_only(addr.ip()) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let res = st
        .server_mode
        .execute_restore_action(req.revert_boot_tier, req.dry_run)
        .await;
    Json(NodeCommandResultDto {
        ok: res.ok,
        message: res.summary,
        exit_code: res.exit_code,
        dry_run: req.dry_run,
        would_kill_count: 0,
        estimated_reclaimed_mb: 0.0,
        swept_processes: Vec::new(),
        updated_status: Some(st.build_node_appliance_status()),
    })
    .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::profiler::probe_peer_link;
    use crate::cluster::staging::fetch_artifact_from_coordinator;
    use std::net::Ipv4Addr;
    use std::process::Stdio;
    use tempfile::TempDir;

    fn make_test_supervisor(
        tmp: &TempDir,
        wired_ll_override: Option<bool>,
        training_locked: bool,
    ) -> Arc<ClusterSupervisorState> {
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let _ = store.ensure_host_auth_token();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let mut sup = ClusterSupervisorState::new(store, pairing, sm);
        sup.wired_link_local_nic_override = wired_ll_override;
        if training_locked {
            sup.training_lock_override = Some(Arc::new(|| TrainingLockState {
                active_locked: true,
                pid_alive: true,
                live_pid: 42424,
                paused_for_query: false,
                reason: "training_pid_alive".to_string(),
            }));
        }
        Arc::new(sup)
    }

    #[test]
    fn cluster_security_boundary_enforces_ethernet_direct_vs_tailscale_403_and_unauth_401() {
        let token = "a".repeat(64);
        let empty_headers = HeaderMap::new();
        let mut valid_headers = HeaderMap::new();
        valid_headers.insert(
            "authorization",
            format!("Bearer {token}").parse().unwrap(),
        );

        let ll_ip: IpAddr = "169.254.42.9".parse().unwrap();
        let rfc_ip: IpAddr = "192.168.1.25".parse().unwrap();
        let ts_ip: IpAddr = "100.64.0.1".parse().unwrap();
        let pub_ip: IpAddr = "8.8.8.8".parse().unwrap();

        // 1. Tailscale & public IPs -> 403 even with valid Bearer token and wired link-local enabled
        assert_eq!(
            check_cluster_auth(ts_ip, &valid_headers, Some(&token), true, true)
                .unwrap_err()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            check_cluster_auth(pub_ip, &valid_headers, Some(&token), true, true)
                .unwrap_err()
                .status(),
            StatusCode::FORBIDDEN
        );

        // 2. Direct Ethernet 169.254.0.0/16 allowed ONLY when allow_wired_ll && has_wired_ll_nic
        assert!(check_cluster_auth(ll_ip, &valid_headers, Some(&token), true, true).is_ok());
        assert_eq!(
            check_cluster_auth(ll_ip, &valid_headers, Some(&token), true, false)
                .unwrap_err()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            check_cluster_auth(ll_ip, &valid_headers, Some(&token), false, true)
                .unwrap_err()
                .status(),
            StatusCode::FORBIDDEN
        );

        // 3. Valid LAN IP missing Bearer token -> 401 Unauthorized
        assert_eq!(
            check_cluster_auth(rfc_ip, &empty_headers, Some(&token), true, true)
                .unwrap_err()
                .status(),
            StatusCode::UNAUTHORIZED
        );
        assert!(check_cluster_auth(rfc_ip, &valid_headers, Some(&token), true, true).is_ok());
    }

    #[tokio::test]
    async fn supervisor_epoch_fencing_409_training_lock_409_relay_and_active_probe() {
        // 1. Training lock active -> POST /oflo/cluster/start returns 409 Conflict
        let tmp_locked = TempDir::new().unwrap();
        let sup_locked = make_test_supervisor(&tmp_locked, Some(true), true);
        let (addr_l, tx_l, h_l) =
            start_cluster_daemon(Arc::clone(&sup_locked), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();
        let http = reqwest::Client::new();
        let r_lock = http
            .post(format!("http://{addr_l}/oflo/cluster/start"))
            .send()
            .await
            .unwrap();
        assert_eq!(r_lock.status(), reqwest::StatusCode::CONFLICT);
        let _ = tx_l.send(());
        let _ = h_l.await;

        // 2. Full live supervisor: start, stale epoch 409, peer RTT/2MiB goodput probe, SHA-256 relay, OfloNode status
        let tmp = TempDir::new().unwrap();
        let sup = make_test_supervisor(&tmp, Some(true), false);
        let payload = b"oflo-b13642-verified-relay-archive-content-0123456789";
        let (sha, _) = sup.artifact_relay.register_bytes(payload).unwrap();

        let (addr, tx, handle) =
            start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();

        // Start cluster (bumps epoch -> 1)
        let r_start = http
            .post(format!("http://{addr}/oflo/cluster/start"))
            .json(&ClusterPlanRequest {
                model_id: Some("glm-4.5-air".into()),
                model_path: None,
                alpha: None,
            })
            .send()
            .await
            .unwrap();
        assert_eq!(r_start.status(), reqwest::StatusCode::OK);
        let started: ClusterActionResponse = r_start.json().await.unwrap();
        assert!(started.ok);
        assert_eq!(started.status.as_ref().unwrap().cluster_epoch, 1);

        // Worker lease at epoch 5 succeeds, then stale epoch 4 returns 409 Conflict!
        let r_l5 = http
            .post(format!("http://{addr}/oflo/cluster/worker/lease"))
            .json(&WorkerLeaseRequest {
                lease_id: None,
                node_id: "worker-1".into(),
                coordinator_ip: "127.0.0.1".into(),
                cluster_epoch: 5,
                ttl_ms: 5000,
                role: "Backbone".into(),
                model_tag: "glm-4.5-air".into(),
                layer_start: 0,
                layer_end: 20,
                rpc_port: 50052,
                draft_port: 11440,
            })
            .send()
            .await
            .unwrap();
        assert_eq!(r_l5.status(), reqwest::StatusCode::OK);

        let r_stale = http
            .post(format!("http://{addr}/oflo/cluster/worker/lease"))
            .json(&WorkerLeaseRequest {
                lease_id: None,
                node_id: "worker-1".into(),
                coordinator_ip: "127.0.0.1".into(),
                cluster_epoch: 4, // Stale epoch!
                ttl_ms: 5000,
                role: "Backbone".into(),
                model_tag: "glm-4.5-air".into(),
                layer_start: 0,
                layer_end: 20,
                rpc_port: 50052,
                draft_port: 11440,
            })
            .send()
            .await
            .unwrap();
        assert_eq!(r_stale.status(), reqwest::StatusCode::CONFLICT);

        // Active peer RTT p50/p95 + 2 MiB TCP goodput probe over live loopback
        let metrics = probe_peer_link(
            "coord",
            "worker-1",
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            addr.port(),
            LinkClass::Loopback,
            10_000,
            None,
            3,
        )
        .await
        .expect("live peer probe must succeed");
        assert!(metrics.goodput_mbps > 10.0);
        assert!(metrics.rtt_ms_p95 >= metrics.rtt_ms_p50);

        // Coordinator-to-Peer SHA-256 LAN binary relay downloads & verifies exact SHA-256
        let dl_path = tmp.path().join("relayed.bin");
        let got_sha = fetch_artifact_from_coordinator(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            addr.port(),
            LinkClass::Loopback,
            None,
            &sha,
            &dl_path,
        )
        .await
        .expect("SHA-256 artifact relay must succeed");
        assert_eq!(got_sha, sha);
        assert_eq!(fs::read(&dl_path).unwrap(), payload);

        // OfloNode standalone local control endpoint returns exact camelCase NodeApplianceStatusDto
        let r_node = http
            .get(format!("http://{addr}/oflo/node/status"))
            .send()
            .await
            .unwrap();
        assert_eq!(r_node.status(), reqwest::StatusCode::OK);
        let node_status: NodeApplianceStatusDto = r_node.json().await.unwrap();
        assert!(node_status.daemon_online);
        assert_eq!(node_status.operating_state, "ActiveBackbone");
        assert!(node_status.active_lease.is_some());

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn zero_zombie_job_object_deadman_reaper_kills_child_process_on_lease_expiry() {
        let tmp = TempDir::new().unwrap();
        let sup = make_test_supervisor(&tmp, Some(true), false);

        // Grant a short 250ms worker lease
        let now = Utc::now();
        *sup.worker_runtime.lock().unwrap() = Some(ActiveWorkerRuntime {
            lease: WorkerLease {
                lease_id: "deadman-test".into(),
                node_id: "worker-z".into(),
                coordinator_ip: "127.0.0.1".into(),
                cluster_epoch: 1,
                ttl_ms: 250,
                issued_at_utc: now,
                expires_at_utc: now + ChronoDuration::milliseconds(250),
            },
            role: "Backbone".into(),
            model_tag: "test".into(),
            layer_start: 0,
            layer_end: 8,
            rpc_port: 50052,
            draft_port: 11440,
            child: None,
            rpc_guard: None,
        });

        // Spawn a real long-lived OS child process bound to Windows Job Object / Unix PDEATHSIG
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("powershell.exe");
            c.args(["-NoProfile", "-NonInteractive", "-Command", "Start-Sleep -Seconds 30"]);
            c
        };
        #[cfg(not(windows))]
        let mut cmd = {
            let mut c = Command::new("sleep");
            c.arg("30");
            c
        };
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let child_guard = ZeroZombieChildGuard::spawn(cmd).expect("spawn child");
        let child_pid = child_guard.pid();
        assert!(is_process_alive(child_pid), "Child PID {child_pid} should be alive");
        sup.attach_worker_child(child_guard).unwrap();

        // Wait past deadman lease expiry and run reaper
        tokio::time::sleep(Duration::from_millis(320)).await;
        let reaped = sup.reap_expired_worker_lease(Utc::now()).await;
        assert!(reaped, "Expired worker lease must be reaped");
        assert!(sup.active_worker_lease().is_none());

        // Give OS a brief moment to finalize process table entry, then assert ZERO zombies!
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(
            !is_process_alive(child_pid),
            "Zero-zombie invariant violated: child PID {child_pid} still alive after deadman reap!"
        );
    }

    #[tokio::test]
    async fn node_join_performs_real_coordinator_pin_claim_and_rejects_bad_pin_and_tailscale() {
        use crate::lan_server::{start_lan_server, LanServerState};
        use crate::models::OfloRole;
        use crate::ollama::OllamaCatalogService;
        use crate::telemetry::TelemetryStore;

        // 1. Start a live Coordinator LAN server (:11435 mock on ephemeral loopback port)
        let coord_tmp = TempDir::new().unwrap();
        let coord_state_dir = coord_tmp.path().join("state");
        fs::create_dir_all(&coord_state_dir).unwrap();
        let coord_cfg_store = Arc::new(OfloConfigStore::new(&coord_state_dir, None));
        let mut coord_cfg = OfloConfig::default();
        coord_cfg.role = OfloRole::Cluster;
        coord_cfg.machine_name = "MAIN-CLUSTER-SERVER".into();
        coord_cfg.cluster.enabled = true;
        coord_cfg.cluster.is_coordinator = true;
        coord_cfg_store.save(coord_cfg, false).unwrap();

        let coord_pairing = Arc::new(LanPairingManager::new(Arc::clone(&coord_cfg_store)));
        let pin_info = coord_pairing.start_pairing(11434, 11435);
        let valid_pin = pin_info.pin.clone();

        let coord_lan = Arc::new(LanServerState::new(
            Arc::new(TelemetryStore::new(&coord_state_dir, None)),
            Arc::clone(&coord_cfg_store),
            Arc::clone(&coord_pairing),
            Arc::new(OllamaCatalogService::new(Arc::clone(&coord_cfg_store))),
            Arc::new(ServerModeController::new(None, Some(coord_state_dir))),
        ));
        let (coord_addr, coord_tx, coord_handle) = start_lan_server(coord_lan, 0).await.unwrap();

        // 2. Start a live Worker OfloNode supervisor (:11438 mock on ephemeral loopback port)
        let node_tmp = TempDir::new().unwrap();
        let node_sup = make_test_supervisor(&node_tmp, Some(true), false);
        let (node_addr, node_tx, node_handle) =
            start_cluster_daemon(Arc::clone(&node_sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();

        let http = reqwest::Client::new();

        // a) Empty / malformed PIN -> 400 Bad Request, not paired
        let r_bad_pin = http
            .post(format!("http://{node_addr}/oflo/node/join"))
            .json(&json!({
                "ip": "127.0.0.1",
                "pin": "12",
                "monitorPort": coord_addr.port(),
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_bad_pin.status(), reqwest::StatusCode::BAD_REQUEST);
        assert!(!node_sup.build_node_appliance_status().coordinator.paired);

        // b) Tailscale CGNAT IP -> 403 Forbidden
        let r_ts = http
            .post(format!("http://{node_addr}/oflo/node/join"))
            .json(&json!({
                "ip": "100.64.0.1",
                "pin": valid_pin,
                "monitorPort": coord_addr.port(),
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_ts.status(), reqwest::StatusCode::FORBIDDEN);

        // c) Wrong 6-digit PIN -> 401 Unauthorized, does NOT persist token or set paired=true
        let wrong_pin = if valid_pin == "000000" { "111111" } else { "000000" };
        let r_wrong = http
            .post(format!("http://{node_addr}/oflo/node/join"))
            .json(&json!({
                "ip": "127.0.0.1",
                "pin": wrong_pin,
                "monitorPort": coord_addr.port(),
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_wrong.status(), reqwest::StatusCode::UNAUTHORIZED);
        assert!(!node_sup.build_node_appliance_status().coordinator.paired);
        assert!(node_sup.config_store.load_secrets().paired_host_token.is_empty());

        // d) Valid 6-digit PIN -> 200 OK, persists paired_host_token, lan_host, & OfloRole::Cluster!
        let r_ok = http
            .post(format!("http://{node_addr}/oflo/node/join"))
            .json(&json!({
                "ip": "127.0.0.1",
                "pin": valid_pin,
                "transportMode": "EthernetDirect",
                "monitorPort": coord_addr.port(),
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(r_ok.status(), reqwest::StatusCode::OK);
        let cmd_res: NodeCommandResultDto = r_ok.json().await.unwrap();
        assert!(cmd_res.ok);
        let st = cmd_res.updated_status.expect("updated status");
        assert!(st.coordinator.paired);
        assert_eq!(st.coordinator.host_name, "MAIN-CLUSTER-SERVER");

        let persisted_cfg = node_sup.config_store.load();
        assert_eq!(persisted_cfg.role, OfloRole::Cluster);
        assert!(persisted_cfg.cluster.enabled);
        assert!(!persisted_cfg.cluster.is_coordinator);
        assert_eq!(
            persisted_cfg.lan_host.as_ref().map(|h| h.ip.as_str()),
            Some("127.0.0.1")
        );
        let persisted_token = node_sup.config_store.load_secrets().paired_host_token;
        assert!(
            persisted_token.len() >= 32,
            "Real claimed bearer token must be persisted"
        );

        let _ = node_tx.send(());
        let _ = node_handle.await;
        let _ = coord_tx.send(());
        let _ = coord_handle.await;
    }
}
