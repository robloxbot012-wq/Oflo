use crate::cluster::compute_planner::plan_inference_pool;
use crate::cluster::halda::{
    plan_cluster_training_shards, rebalance_after_node_drop, solve_placement,
};
use crate::cluster::lease::{clamp_lease_ttl_sec, ClusterLeaseRegistry};
use crate::cluster::model_relay::{stream_file_response, ModelRelayStore};
use crate::cluster::models::{
    ClusterConfigPatchRequest, ClusterErrorEntry, ClusterLeaseRecord, ClusterMachineRole,
    ClusterNetworkLinkMode, ClusterNodeCapability, ClusterNodeRole, ClusterPeerOverride,
    ClusterTrainCheckpointResponse, ClusterTrainDeltaUploadRequest,
    ClusterTrainDeltaUploadResponse, ClusterTrainingActionResponse, ClusterTrainingPlan,
    ClusterTrainingPlanRequest, ClusterTrainingStatusSnapshot, ClusterTransportMode,
    ContributingGpuNode, DriveSelectionResult, GpuDeviceSpec, HeartbeatRequest,
    HostContributionReport, HostContributionResponse, InferencePoolMode, LeaseReleaseRequest,
    LinkClass, MoEModelProfile, NetcodeTelemetry, NodeHardwareProfile, PlacementPlan,
    RouterBackendsPushPayload, SessionPhase, StorageDriveProfile, TrainingTier,
    WorkerLease, WorkerPhase, WorkerPhaseUpdateRequest, WorkerWakeRequest,
    DEFAULT_CLUSTER_DAEMON_PORT, DEFAULT_HELPER_DRAFT_PORT, DEFAULT_RPC_GUARD_PORT,
    DEFAULT_SLOT_GUARD_PORT,
};
use crate::cluster::profiler::{
    build_local_node_capability, probe_local_node_hardware, GOODPUT_PROBE_BYTES,
};
use crate::cluster::roofline::{find_preset, preset_qwen3_30b_a3b_iq4_xs, RooflineParams};
use crate::cluster::rpc_guard::RpcGuardHandle;
use crate::cluster::staging::{is_valid_sha256_hex, ArtifactRelayStore, PINNED_LLAMA_BUILD_REV};
use crate::cluster::train_coordinator::{
    BeginRoundRequest, RoundDeltaSubmission, TrainRoundCoordinator, WorkUnitClaimRequest,
    WorkUnitCompleteRequest,
};
use crate::config::OfloConfigStore;
use crate::control_client::OfloControlClient;
use crate::gguf;
use crate::lan_pairing::{constant_time_eq, LanPairingManager};
use crate::lan_policy;
use crate::lan_server::{is_process_alive, TrainingLockState};
use crate::models::{GpuInfo, OfloConfig, ServerModeActionKind};
use crate::server_mode::ServerModeController;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{oneshot, Notify};
use uuid::Uuid;

const MAX_CLUSTER_DELTA_BYTES: usize = 64 * 1024 * 1024;
pub const HOST_CONTRIBUTION_TTL_SECS: i64 = 30;

// ============================================================================
// Pure-Rust RFC 4648 Base64 Codec (Zero Extra Crate Dependencies)
// ============================================================================

const B64_ENCODE_TABLE: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(crate) fn encode_base64(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ENCODE_TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_ENCODE_TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ENCODE_TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ENCODE_TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_decode_char(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

pub(crate) fn decode_base64(raw: &str) -> Result<Vec<u8>, String> {
    let filtered: Vec<u8> = raw
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if filtered.is_empty() {
        return Ok(Vec::new());
    }
    if filtered.len() % 4 != 0 {
        return Err("Base64 length must be a multiple of 4.".to_string());
    }
    let mut out = Vec::with_capacity((filtered.len() / 4) * 3);
    for (idx, chunk) in filtered.chunks_exact(4).enumerate() {
        let is_last = (idx + 1) * 4 == filtered.len();
        let a = b64_decode_char(chunk[0])
            .ok_or_else(|| "Invalid Base64 character in payload.".to_string())?;
        let b = b64_decode_char(chunk[1])
            .ok_or_else(|| "Invalid Base64 character in payload.".to_string())?;
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err("Invalid Base64 padding.".to_string());
            }
            out.push((a << 2) | (b >> 4));
        } else if chunk[3] == b'=' {
            if !is_last {
                return Err("Invalid Base64 padding.".to_string());
            }
            let c = b64_decode_char(chunk[2])
                .ok_or_else(|| "Invalid Base64 character in payload.".to_string())?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = b64_decode_char(chunk[2])
                .ok_or_else(|| "Invalid Base64 character in payload.".to_string())?;
            let d = b64_decode_char(chunk[3])
                .ok_or_else(|| "Invalid Base64 character in payload.".to_string())?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!(
        "{}.tmp",
        path.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    fs::write(&tmp, bytes)?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

fn sanitize_node_id_for_filename(node_id: &str) -> String {
    let clean: String = node_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if clean.is_empty() {
        "peer".to_string()
    } else {
        clean.chars().take(64).collect()
    }
}

/// Combines uploaded round deltas into a single deterministic synchronized checkpoint payload.
/// - Single delta: returns the verified delta bytes directly.
/// - Multiple JSON tensor deltas (`{"tensors": {name: [f64...]}}`): computes exact sample-weighted average.
/// - Multiple arbitrary binary deltas (e.g., safetensors/archive blobs): packages a deterministic canonical
///   length-prefixed bundle ordered by `node_id` so SHA-256 verification is 100% reproducible.
fn build_merged_round_checkpoint_bytes(deltas: &[(String, u64, Vec<u8>)]) -> Vec<u8> {
    if deltas.len() == 1 {
        return deltas[0].2.clone();
    }

    // Attempt sample-weighted JSON tensor averaging when all deltas are JSON {"tensors": {...}} objects
    let mut parsed_tensors: Vec<(u64, BTreeMap<String, Vec<f64>>)> = Vec::with_capacity(deltas.len());
    let mut all_json_tensors = !deltas.is_empty();
    for (_, sample_count, bytes) in deltas {
        let ok = serde_json::from_slice::<Value>(bytes)
            .ok()
            .and_then(|v| v.get("tensors").and_then(Value::as_object).cloned())
            .and_then(|obj| {
                let mut map = BTreeMap::new();
                for (k, v) in obj {
                    let arr = v.as_array()?;
                    let mut vals = Vec::with_capacity(arr.len());
                    for item in arr {
                        vals.push(item.as_f64()?);
                    }
                    map.insert(k, vals);
                }
                Some(map)
            });
        match ok {
            Some(map) if !map.is_empty() => parsed_tensors.push((*sample_count, map)),
            _ => {
                all_json_tensors = false;
                break;
            }
        }
    }

    if all_json_tensors {
        let total_samples: f64 = parsed_tensors.iter().map(|(n, _)| *n as f64).sum::<f64>().max(1.0);
        let mut merged_tensors: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (n, tmap) in &parsed_tensors {
            let weight = (*n as f64) / total_samples;
            for (k, vals) in tmap {
                let entry = merged_tensors
                    .entry(k.clone())
                    .or_insert_with(|| vec![0.0; vals.len()]);
                if entry.len() == vals.len() {
                    for (acc, v) in entry.iter_mut().zip(vals.iter()) {
                        *acc += *v * weight;
                    }
                }
            }
        }
        let payload = json!({
            "format": "oflo-diloco-merged-v1",
            "contributors": deltas.iter().map(|(id, n, _)| json!({"nodeId": id, "sampleCount": n})).collect::<Vec<_>>(),
            "totalSampleCount": deltas.iter().map(|(_, n, _)| *n).sum::<u64>(),
            "tensors": merged_tensors,
        });
        if let Ok(bytes) = serde_json::to_vec(&payload) {
            return bytes;
        }
    }

    // Deterministic canonical binary bundle (magic + count + per-contributor frames)
    let mut out = Vec::new();
    out.extend_from_slice(b"OFLO-MERGE-V1\0");
    out.extend_from_slice(&(deltas.len() as u32).to_le_bytes());
    for (node_id, sample_count, bytes) in deltas {
        let id_bytes = node_id.as_bytes();
        out.extend_from_slice(&(id_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(id_bytes);
        out.extend_from_slice(&sample_count.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    out
}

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
    #[serde(default)]
    pub node_mode: ClusterMachineRole,
    #[serde(default = "default_true_bool")]
    pub contribute_host_hardware: bool,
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
    #[serde(default)]
    pub node_mode: ClusterMachineRole,
    #[serde(default = "default_true_bool")]
    pub contribute_host_hardware: bool,
    #[serde(default)]
    pub network_link_mode: ClusterNetworkLinkMode,
    pub transport_mode: ClusterTransportMode,
    pub active_nic_name: String,
    pub active_nic_ip: String,
    pub active_link_speed_mbps: u64,
    pub peers: Vec<ClusterPeerSummary>,
    #[serde(default)]
    pub contributing_nodes: Vec<ContributingGpuNode>,
    pub local_drives: Vec<StorageDriveProfile>,
    pub drive_selection: Option<DriveSelectionResult>,
    pub active_plan: Option<PlacementPlan>,
    pub telemetry: Option<NetcodeTelemetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training: Option<ClusterTrainingStatusSnapshot>,
    #[serde(default)]
    pub leases: Vec<ClusterLeaseRecord>,
    #[serde(default)]
    pub inference_pool_mode: InferencePoolMode,
    #[serde(default)]
    pub cluster_errors: Vec<ClusterErrorEntry>,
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
    #[serde(default = "default_true_bool")]
    pub training_capable: bool,
    #[serde(default)]
    pub training_active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_role: Option<String>,
    #[serde(default)]
    pub training_round: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_base_model: Option<String>,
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

struct StoredRoundDelta {
    sample_count: u64,
    file_path: PathBuf,
}

struct StoredRoundCheckpoint {
    round: u32,
    sha256: String,
    file_path: PathBuf,
    byte_length: usize,
    contributor_node_ids: Vec<String>,
    total_sample_count: u64,
}

struct ActiveClusterTrainingRuntime {
    status: ClusterTrainingStatusSnapshot,
    active_plan: Option<ClusterTrainingPlan>,
    round_deltas: BTreeMap<u32, BTreeMap<String, StoredRoundDelta>>,
    round_checkpoints: BTreeMap<u32, StoredRoundCheckpoint>,
    worker_child: Option<ZeroZombieChildGuard>,
}

impl Default for ActiveClusterTrainingRuntime {
    fn default() -> Self {
        Self {
            status: ClusterTrainingStatusSnapshot::default(),
            active_plan: None,
            round_deltas: BTreeMap::new(),
            round_checkpoints: BTreeMap::new(),
            worker_child: None,
        }
    }
}

fn is_non_loopback_ip_str(ip: &str) -> bool {
    let trimmed = ip.trim();
    !trimmed.is_empty()
        && trimmed
            .parse::<IpAddr>()
            .ok()
            .is_some_and(|a| !lan_policy::is_loopback(a))
}

#[derive(Debug, Clone)]
struct ReportedHostContribution {
    node: ContributingGpuNode,
    lan_ip: String,
    expires_at_utc: DateTime<Utc>,
}

pub struct ClusterSupervisorState {
    pub node_id: String,
    pub config_store: Arc<OfloConfigStore>,
    pub pairing: Arc<LanPairingManager>,
    pub server_mode: Arc<ServerModeController>,
    pub artifact_relay: ArtifactRelayStore,
    pub lease_registry: Arc<ClusterLeaseRegistry>,
    pub model_relay: Arc<ModelRelayStore>,
    pub train_coordinator: Arc<TrainRoundCoordinator>,
    pub worker_wake_notify: Arc<Notify>,
    pub local_worker_phase: Mutex<(WorkerPhase, Option<String>, Option<f64>)>,
    pub inference_pool_mode: Mutex<InferencePoolMode>,
    pub router_push_url: Mutex<String>,
    pub desired_model_digest: Mutex<Option<String>>,
    pub desired_model_tag: Mutex<Option<String>>,
    pub training_capable: bool,
    pub bound_port: Mutex<u16>,
    pub local_profile: Mutex<NodeHardwareProfile>,
    pub peers: Mutex<BTreeMap<String, NodeHardwareProfile>>,
    host_contributions: Mutex<BTreeMap<String, ReportedHostContribution>>,
    pub active: Mutex<bool>,
    pub cluster_epoch: Mutex<u64>,
    pub active_plan: Mutex<Option<PlacementPlan>>,
    pub telemetry: Mutex<Option<NetcodeTelemetry>>,
    worker_runtime: Mutex<Option<ActiveWorkerRuntime>>,
    cluster_training: Mutex<ActiveClusterTrainingRuntime>,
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
        let eff_role = cfg.cluster.effective_node_mode();
        let mut local_profile = probe_local_node_hardware(
            if node_id.len() > 5 {
                node_id.clone()
            } else {
                "node-local".to_string()
            },
            cfg.machine_name.clone(),
            eff_role.is_server(),
            cfg.cluster.transport_mode,
            cfg.cluster.preferred_nic_name.as_deref(),
            PINNED_LLAMA_BUILD_REV,
            false,
        );
        local_profile.node_mode = eff_role;
        local_profile.contribute_host_hardware = cfg.cluster.contribute_host_hardware;

        let state_dir = config_store.state_dir().to_path_buf();
        let lease_registry = Arc::new(ClusterLeaseRegistry::new(cfg.cluster.lease_ttl_sec));
        let model_relay = Arc::new(ModelRelayStore::new(state_dir.join("model-relay")));
        let train_coordinator = Arc::new(TrainRoundCoordinator::new(
            state_dir.join("cluster-training-rounds"),
        ));
        let desired_tag = if !cfg.active_model.tag.trim().is_empty() {
            Some(cfg.active_model.tag.clone())
        } else {
            None
        };
        let desired_digest = if !cfg.active_model.digest.trim().is_empty() {
            Some(cfg.active_model.digest.clone())
        } else {
            None
        };

        Self {
            node_id: local_profile.node_id.clone(),
            config_store,
            pairing,
            server_mode,
            artifact_relay: ArtifactRelayStore::new(&engine_dir),
            lease_registry,
            model_relay,
            train_coordinator,
            worker_wake_notify: Arc::new(Notify::new()),
            local_worker_phase: Mutex::new((WorkerPhase::Idle, None, None)),
            inference_pool_mode: Mutex::new(InferencePoolMode::Solo),
            router_push_url: Mutex::new(
                "http://127.0.0.1:11434/internal/cluster/backends".to_string(),
            ),
            desired_model_digest: Mutex::new(desired_digest),
            desired_model_tag: Mutex::new(desired_tag),
            training_capable: true,
            bound_port: Mutex::new(DEFAULT_CLUSTER_DAEMON_PORT),
            local_profile: Mutex::new(local_profile),
            peers: Mutex::new(BTreeMap::new()),
            host_contributions: Mutex::new(BTreeMap::new()),
            active: Mutex::new(false),
            cluster_epoch: Mutex::new(0),
            active_plan: Mutex::new(None),
            telemetry: Mutex::new(None),
            worker_runtime: Mutex::new(None),
            cluster_training: Mutex::new(ActiveClusterTrainingRuntime::default()),
            paired_coordinator: Mutex::new(NodeCoordinatorInfoDto {
                port: DEFAULT_CLUSTER_DAEMON_PORT,
                auto_rejoin: true,
                ..NodeCoordinatorInfoDto::default()
            }),
            wired_link_local_nic_override: None,
            training_lock_override: None,
        }
    }

    pub fn is_cluster_training_active(&self) -> bool {
        self.cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .status
            .active
    }

    pub fn cluster_training_dir(&self) -> PathBuf {
        self.config_store.state_dir().join("cluster-training")
    }

    pub fn cluster_training_status_snapshot(&self) -> ClusterTrainingStatusSnapshot {
        self.cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .status
            .clone()
    }

    /// Attaches a `ZeroZombieChildGuard` to the active cluster training run so `/oflo/cluster/train/stop`
    /// and daemon shutdown immediately reap the entire child process tree.
    pub fn attach_training_child(&self, child: ZeroZombieChildGuard) -> Result<(), String> {
        let mut guard = self
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.status.active {
            return Err("No active cluster training run to attach worker child to.".to_string());
        }
        if let Some(mut old) = guard.worker_child.take() {
            old.terminate_now();
        }
        guard.worker_child = Some(child);
        Ok(())
    }

    pub fn stop_cluster_training(&self) -> (bool, ClusterTrainingStatusSnapshot) {
        let mut guard = self
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let was_active = guard.status.active;
        if let Some(mut child) = guard.worker_child.take() {
            child.terminate_now();
        }
        guard.status.active = false;
        guard.status.updated_utc = Some(Utc::now().to_rfc3339());
        for p in &mut guard.status.participants {
            if p.status == "running" || p.status == "training" || p.status == "ready" {
                p.status = "stopped".to_string();
            }
        }
        let plan_path = self.cluster_training_dir().join("active-plan.json");
        if plan_path.exists() {
            let _ = fs::remove_file(&plan_path);
        }
        (was_active, guard.status.clone())
    }

    pub fn compute_training_plan(&self, req: &ClusterTrainingPlanRequest) -> ClusterTrainingPlan {
        let cfg = self.config_store.load();
        let nodes = req
            .nodes
            .clone()
            .unwrap_or_else(|| self.collect_all_nodes());
        let base_model = req
            .base_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                let t = cfg.training.base_model_tag.trim();
                (!t.is_empty()).then(|| t.to_string())
            })
            .or_else(|| {
                let t = cfg.active_model.tag.trim();
                (!t.is_empty()).then(|| t.to_string())
            })
            .unwrap_or_else(|| "default-cluster-model".to_string());
        let method = req
            .method
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| cfg.training.method.as_key());

        plan_cluster_training_shards(
            &base_model,
            method,
            &nodes,
            &cfg.cluster,
            req.sync_strategy,
            req.sync_every_steps,
            req.total_rounds,
            req.include_contributing_host,
        )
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
        if self.is_cluster_training_active() {
            return TrainingLockState {
                active_locked: true,
                pid_alive: true,
                live_pid: std::process::id(),
                paused_for_query: false,
                reason: "cluster_training_active".to_string(),
            };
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

    /// Removes any reported Host GPU contributions whose 30s TTL has expired.
    pub fn prune_expired_host_contributions(&self, now: DateTime<Utc>) -> usize {
        let mut map = self
            .host_contributions
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = map.len();
        map.retain(|_, entry| entry.expires_at_utc > now);
        before.saturating_sub(map.len())
    }

    /// Upserts (`contributeHostHardware == true`, 30s TTL) or immediately removes
    /// (`contributeHostHardware == false`) a paired Host PC's live GPU contribution.
    pub fn record_host_contribution_at(
        &self,
        report: &HostContributionReport,
        remote_ip: IpAddr,
        now: DateTime<Utc>,
    ) -> Result<(String, bool), (StatusCode, String)> {
        let cfg = self.config_store.load();
        let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local()
            && self.has_physical_wired_link_local_nic();
        let clean_lan_ip = if report.lan_ip.trim().is_empty() {
            lan_policy::normalize_ip(remote_ip).to_string()
        } else {
            lan_policy::validate_cluster_peer_ip(&report.lan_ip, allow_ll)
                .map_err(|err| (StatusCode::FORBIDDEN, err))?
        };

        let node_id = if !report.node_id.trim().is_empty() {
            report.node_id.trim().to_string()
        } else if !report.machine_name.trim().is_empty() {
            let slug: String = report
                .machine_name
                .trim()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
                .collect::<String>()
                .to_ascii_lowercase();
            if slug.is_empty() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "nodeId or machineName is required.".to_string(),
                ));
            }
            format!("host-{slug}")
        } else {
            return Err((
                StatusCode::BAD_REQUEST,
                "nodeId or machineName is required.".to_string(),
            ));
        };

        let key = node_id.to_ascii_lowercase();
        let machine_name = if report.machine_name.trim().is_empty() {
            node_id.clone()
        } else {
            report.machine_name.trim().to_string()
        };
        let machine_name_lower = machine_name.to_ascii_lowercase();
        let has_explicit_machine_name = !report.machine_name.trim().is_empty();
        let is_non_loopback_ip = is_non_loopback_ip_str(&clean_lan_ip);

        if report.contribute_host_hardware {
            let clamped_used = if report.vram_total_mb > 0 {
                report.vram_used_mb.min(report.vram_total_mb)
            } else {
                report.vram_used_mb
            };
            let clamped_util = if report.util_pct.is_finite() {
                report.util_pct.clamp(0.0, 100.0)
            } else {
                0.0
            };
            let node = ContributingGpuNode {
                node_id: node_id.clone(),
                machine_name: machine_name.clone(),
                role: "host".to_string(),
                gpu_name: report.gpu_name.trim().to_string(),
                vram_total_mb: report.vram_total_mb,
                vram_used_mb: clamped_used,
                ram_total_mb: report.ram_total_mb,
                util_pct: clamped_util,
                online: true,
                is_local_machine: false,
            };
            {
                let mut map = self
                    .host_contributions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                map.retain(|k, entry| {
                    if entry.expires_at_utc <= now {
                        return false;
                    }
                    if k == &key || entry.node.node_id.eq_ignore_ascii_case(&node_id) {
                        return false;
                    }
                    if is_non_loopback_ip && entry.lan_ip == clean_lan_ip {
                        return false;
                    }
                    if has_explicit_machine_name
                        && entry.node.machine_name.eq_ignore_ascii_case(&machine_name)
                    {
                        return false;
                    }
                    true
                });
                map.insert(
                    key.clone(),
                    ReportedHostContribution {
                        node,
                        lan_ip: clean_lan_ip.clone(),
                        expires_at_utc: now + ChronoDuration::seconds(HOST_CONTRIBUTION_TTL_SECS),
                    },
                );
            }
            // Keep any already-registered Host peer profile synchronized
            {
                let mut peers = self.peers.lock().unwrap_or_else(|e| e.into_inner());
                for peer in peers.values_mut() {
                    if peer.is_coordinator {
                        continue;
                    }
                    let id_match = peer.node_id.eq_ignore_ascii_case(&node_id);
                    let ip_match = is_non_loopback_ip && peer.lan_ip.trim() == clean_lan_ip;
                    let machine_match = has_explicit_machine_name
                        && !peer.host_name.trim().is_empty()
                        && peer.host_name.trim().to_ascii_lowercase() == machine_name_lower;
                    if id_match || ip_match || machine_match {
                        peer.node_mode = ClusterMachineRole::Host;
                        peer.contribute_host_hardware = true;
                        peer.online = true;
                        if report.ram_total_mb > 0 {
                            peer.ram_total_mb = report.ram_total_mb;
                        }
                        if report.vram_total_mb > 0 {
                            let vram_free = report.vram_total_mb.saturating_sub(clamped_used);
                            if let Some(first_gpu) = peer.gpus.first_mut() {
                                if !report.gpu_name.trim().is_empty() {
                                    first_gpu.name = report.gpu_name.trim().to_string();
                                }
                                first_gpu.vram_total_mb = report.vram_total_mb;
                                first_gpu.vram_free_mb = vram_free;
                            } else {
                                peer.gpus.push(GpuDeviceSpec {
                                    index: 0,
                                    name: report.gpu_name.trim().to_string(),
                                    vram_total_mb: report.vram_total_mb,
                                    vram_free_mb: vram_free,
                                    ..GpuDeviceSpec::default()
                                });
                            }
                        }
                    }
                }
            }
            Ok((node_id, true))
        } else {
            // Immediate removal from contributing pool!
            {
                let mut map = self
                    .host_contributions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                map.retain(|k, entry| {
                    if entry.expires_at_utc <= now {
                        return false;
                    }
                    if k == &key || entry.node.node_id.eq_ignore_ascii_case(&node_id) {
                        return false;
                    }
                    if is_non_loopback_ip && entry.lan_ip == clean_lan_ip {
                        return false;
                    }
                    if has_explicit_machine_name
                        && entry.node.machine_name.eq_ignore_ascii_case(&machine_name)
                    {
                        return false;
                    }
                    true
                });
            }
            // Mark any registered non-coordinator peer entry as non-contributing immediately
            {
                let mut peers = self.peers.lock().unwrap_or_else(|e| e.into_inner());
                for peer in peers.values_mut() {
                    if peer.is_coordinator {
                        continue;
                    }
                    let id_match = peer.node_id.eq_ignore_ascii_case(&node_id);
                    let ip_match = is_non_loopback_ip && peer.lan_ip.trim() == clean_lan_ip;
                    let machine_match = has_explicit_machine_name
                        && !peer.host_name.trim().is_empty()
                        && peer.host_name.trim().to_ascii_lowercase() == machine_name_lower;
                    if id_match || ip_match || machine_match {
                        peer.node_mode = ClusterMachineRole::Host;
                        peer.contribute_host_hardware = false;
                    }
                }
            }
            Ok((node_id, false))
        }
    }

    /// Populates the active contributing GPU pool strictly from:
    /// 1. Main Server PC (always included on Server; excluded if local PC is an opted-out Host)
    /// 2. Active cluster-only `OfloNode` PCs
    /// 3. Paired Host PCs ONLY where `contributeHostHardware == true` (with 30s TTL)
    /// Guarantees zero double-counting by deduplicating on case-insensitive `nodeId`, non-loopback
    /// `lanIp`, and `machineName` across registered peers and live Host contribution reports.
    pub fn build_contributing_nodes_with_local_gpu(
        &self,
        local_gpu_override: Option<&GpuInfo>,
        now: DateTime<Utc>,
    ) -> Vec<ContributingGpuNode> {
        let reported_snapshot: BTreeMap<String, ReportedHostContribution> = {
            let mut map = self
                .host_contributions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.retain(|_, entry| entry.expires_at_utc > now);
            map.clone()
        };

        let cfg = self.config_store.load();
        let nodes = self.collect_all_nodes();
        let mut out: Vec<ContributingGpuNode> = Vec::new();
        let mut seen_ids: BTreeSet<String> = BTreeSet::new();
        let mut seen_ips: BTreeSet<String> = BTreeSet::new();
        let mut seen_machines: BTreeSet<String> = BTreeSet::new();
        let mut matched_report_keys: BTreeSet<String> = BTreeSet::new();

        let is_overridden_excluded = |node_id: &str, lan_ip: &str| -> bool {
            cfg.cluster.peer_overrides.iter().any(|ov| {
                let matched = (!ov.node_id.is_empty() && ov.node_id.eq_ignore_ascii_case(node_id))
                    || (!ov.lan_ip.is_empty() && !lan_ip.is_empty() && ov.lan_ip == lan_ip);
                if !matched {
                    return false;
                }
                ov.contribute_host_hardware == Some(false)
                    || ov.preferred_role.as_deref().is_some_and(|r| {
                        r.eq_ignore_ascii_case("disabled") || r.eq_ignore_ascii_case("offline")
                    })
            })
        };

        if let Some(local) = nodes.first() {
            let eff_mode = local.effective_node_mode();
            if eff_mode.is_server() || local.contributes_hardware() {
                let role = if eff_mode.is_server() {
                    "server".to_string()
                } else {
                    "host".to_string()
                };
                let (gpu_name, vram_total_mb, vram_used_mb, util_pct) = match local_gpu_override {
                    Some(g) if g.available || g.vram_total_mb > 0 => {
                        let name = if !g.name.trim().is_empty()
                            && !g.name.eq_ignore_ascii_case("unavailable")
                        {
                            g.name.trim().to_string()
                        } else {
                            local
                                .gpus
                                .first()
                                .map(|dev| dev.name.clone())
                                .unwrap_or_default()
                        };
                        let total = if g.vram_total_mb > 0 {
                            g.vram_total_mb as u64
                        } else {
                            local.total_vram_mb()
                        };
                        let used = g.vram_used_mb.max(0) as u64;
                        let util = g.utilization_pct.clamp(0, 100) as f64;
                        (name, total, used, util)
                    }
                    _ => {
                        let name = local
                            .gpus
                            .first()
                            .map(|dev| dev.name.clone())
                            .unwrap_or_default();
                        let total = local.total_vram_mb();
                        let used: u64 = local
                            .gpus
                            .iter()
                            .map(|dev| dev.vram_total_mb.saturating_sub(dev.vram_free_mb))
                            .sum();
                        (name, total, used, 0.0)
                    }
                };
                let machine_name = if local.host_name.trim().is_empty() {
                    cfg.machine_name.clone()
                } else {
                    local.host_name.clone()
                };
                seen_ids.insert(local.node_id.to_ascii_lowercase());
                if is_non_loopback_ip_str(&local.lan_ip) {
                    seen_ips.insert(local.lan_ip.trim().to_string());
                }
                if !machine_name.trim().is_empty() {
                    seen_machines.insert(machine_name.trim().to_ascii_lowercase());
                }
                out.push(ContributingGpuNode {
                    node_id: local.node_id.clone(),
                    machine_name,
                    role,
                    gpu_name,
                    vram_total_mb,
                    vram_used_mb,
                    ram_total_mb: local.ram_total_mb,
                    util_pct,
                    online: true,
                    is_local_machine: true,
                });
            }
        }

        // Registered online peers (OfloNode PCs + contributing Host PCs)
        for peer in nodes.iter().skip(1) {
            if !peer.online {
                continue;
            }
            if is_overridden_excluded(&peer.node_id, &peer.lan_ip) {
                continue;
            }
            let is_dedicated_node = !peer.is_coordinator
                && (peer.node_id.to_ascii_lowercase().contains("node")
                    || peer.host_name.to_ascii_lowercase().contains("node")
                    || peer.node_id.to_ascii_lowercase().starts_with("backbone"));
            let eff_mode = peer.effective_node_mode();
            let contributes = if eff_mode.is_server() {
                true
            } else if is_dedicated_node {
                peer.contributes_hardware()
            } else {
                peer.contribute_host_hardware
            };
            if !contributes {
                continue;
            }

            let key = peer.node_id.to_ascii_lowercase();
            let peer_ip_trimmed = peer.lan_ip.trim();
            let peer_ip_non_lo = is_non_loopback_ip_str(peer_ip_trimmed);
            let peer_host_trimmed = peer.host_name.trim();
            let peer_host_lower = peer_host_trimmed.to_ascii_lowercase();

            // Match any live Host contribution report by nodeId, non-loopback lanIp, or machineName
            let matched_live = reported_snapshot
                .get(&key)
                .map(|v| (key.clone(), v))
                .or_else(|| {
                    reported_snapshot
                        .iter()
                        .find(|(rk, contrib)| {
                            if matched_report_keys.contains(*rk) {
                                return false;
                            }
                            let ip_hit =
                                peer_ip_non_lo && contrib.lan_ip.trim() == peer_ip_trimmed;
                            let machine_hit = !peer_host_lower.is_empty()
                                && contrib
                                    .node
                                    .machine_name
                                    .trim()
                                    .eq_ignore_ascii_case(peer_host_trimmed);
                            ip_hit || machine_hit
                        })
                        .map(|(rk, v)| (rk.clone(), v))
                });

            let already_seen = seen_ids.contains(&key)
                || (peer_ip_non_lo && seen_ips.contains(peer_ip_trimmed))
                || (!peer_host_lower.is_empty() && seen_machines.contains(&peer_host_lower));
            if already_seen {
                if let Some((ref rk, _)) = matched_live {
                    matched_report_keys.insert(rk.clone());
                }
                continue;
            }

            let role = if eff_mode.is_server() {
                "server".to_string()
            } else if is_dedicated_node {
                "node".to_string()
            } else {
                "host".to_string()
            };

            seen_ids.insert(key);
            if peer_ip_non_lo {
                seen_ips.insert(peer_ip_trimmed.to_string());
            }
            if !peer_host_lower.is_empty() {
                seen_machines.insert(peer_host_lower);
            }

            if let Some((rk, live)) = matched_live {
                matched_report_keys.insert(rk);
                seen_ids.insert(live.node.node_id.to_ascii_lowercase());
                if is_non_loopback_ip_str(&live.lan_ip) {
                    seen_ips.insert(live.lan_ip.trim().to_string());
                }
                if !live.node.machine_name.trim().is_empty() {
                    seen_machines.insert(live.node.machine_name.trim().to_ascii_lowercase());
                }
                let mut entry = live.node.clone();
                entry.role = role;
                entry.is_local_machine = false;
                if entry.gpu_name.is_empty() {
                    entry.gpu_name = peer
                        .gpus
                        .first()
                        .map(|g| g.name.clone())
                        .unwrap_or_default();
                }
                if entry.vram_total_mb == 0 {
                    entry.vram_total_mb = peer.total_vram_mb();
                }
                if entry.ram_total_mb == 0 {
                    entry.ram_total_mb = peer.ram_total_mb;
                }
                out.push(entry);
            } else {
                let gpu_name = peer
                    .gpus
                    .first()
                    .map(|g| g.name.clone())
                    .unwrap_or_default();
                let vram_total_mb = peer.total_vram_mb();
                let vram_used_mb: u64 = peer
                    .gpus
                    .iter()
                    .map(|g| g.vram_total_mb.saturating_sub(g.vram_free_mb))
                    .sum();
                out.push(ContributingGpuNode {
                    node_id: peer.node_id.clone(),
                    machine_name: if peer_host_trimmed.is_empty() {
                        peer.node_id.clone()
                    } else {
                        peer.host_name.clone()
                    },
                    role,
                    gpu_name,
                    vram_total_mb,
                    vram_used_mb,
                    ram_total_mb: peer.ram_total_mb,
                    util_pct: 0.0,
                    online: true,
                    is_local_machine: false,
                });
            }
        }

        // Active Host GPU contributions reported via POST /oflo/cluster/peers/contribute
        for (key, contrib) in &reported_snapshot {
            if matched_report_keys.contains(key) {
                continue;
            }
            if is_overridden_excluded(&contrib.node.node_id, &contrib.lan_ip) {
                continue;
            }
            let contrib_id_lower = contrib.node.node_id.to_ascii_lowercase();
            let contrib_ip_trimmed = contrib.lan_ip.trim();
            let contrib_ip_non_lo = is_non_loopback_ip_str(contrib_ip_trimmed);
            let contrib_machine_lower = contrib.node.machine_name.trim().to_ascii_lowercase();
            if seen_ids.contains(key)
                || seen_ids.contains(&contrib_id_lower)
                || (contrib_ip_non_lo && seen_ips.contains(contrib_ip_trimmed))
                || (!contrib_machine_lower.is_empty()
                    && seen_machines.contains(&contrib_machine_lower))
            {
                continue;
            }
            seen_ids.insert(key.clone());
            seen_ids.insert(contrib_id_lower);
            if contrib_ip_non_lo {
                seen_ips.insert(contrib_ip_trimmed.to_string());
            }
            if !contrib_machine_lower.is_empty() {
                seen_machines.insert(contrib_machine_lower);
            }
            out.push(contrib.node.clone());
        }

        out
    }

    pub fn build_contributing_nodes(&self) -> Vec<ContributingGpuNode> {
        self.build_contributing_nodes_with_local_gpu(None, Utc::now())
    }

    /// Computes pooled `GpuInfo` across all active contributing nodes (Server PC + active OfloNode
    /// PCs + Host PCs with `contributeHostHardware == true`). Single-node clusters preserve the
    /// Server PC's exact GPU name & metrics; multi-GPU pools aggregate VRAM and weighted util%.
    pub fn build_pooled_gpu_summary(
        &self,
        local_gpu: &GpuInfo,
        now: DateTime<Utc>,
    ) -> (GpuInfo, Vec<ContributingGpuNode>) {
        let nodes = self.build_contributing_nodes_with_local_gpu(Some(local_gpu), now);
        let gpu_nodes: Vec<&ContributingGpuNode> = nodes
            .iter()
            .filter(|n| n.online && (n.vram_total_mb > 0 || !n.gpu_name.trim().is_empty()))
            .collect();

        if gpu_nodes.is_empty() {
            return (local_gpu.clone(), nodes);
        }
        if gpu_nodes.len() == 1 {
            let only = gpu_nodes[0];
            if only.is_local_machine && (local_gpu.available || local_gpu.vram_total_mb > 0) {
                return (local_gpu.clone(), nodes);
            }
            let single = GpuInfo {
                available: only.vram_total_mb > 0 || !only.gpu_name.trim().is_empty(),
                name: if only.gpu_name.trim().is_empty() {
                    only.machine_name.clone()
                } else {
                    only.gpu_name.clone()
                },
                utilization_pct: only.util_pct.round().clamp(0.0, 100.0) as i32,
                vram_used_mb: only.vram_used_mb.min(i32::MAX as u64) as i32,
                vram_total_mb: only.vram_total_mb.min(i32::MAX as u64) as i32,
                temp_c: local_gpu.temp_c,
            };
            return (single, nodes);
        }

        let total_vram: u64 = gpu_nodes.iter().map(|n| n.vram_total_mb).sum();
        let used_vram: u64 = gpu_nodes.iter().map(|n| n.vram_used_mb).sum();
        let util_pct = if total_vram > 0 {
            let weighted: f64 = gpu_nodes
                .iter()
                .map(|n| n.util_pct * (n.vram_total_mb as f64))
                .sum();
            (weighted / (total_vram as f64)).round().clamp(0.0, 100.0) as i32
        } else {
            let avg: f64 =
                gpu_nodes.iter().map(|n| n.util_pct).sum::<f64>() / (gpu_nodes.len() as f64);
            avg.round().clamp(0.0, 100.0) as i32
        };
        let names: Vec<String> = gpu_nodes
            .iter()
            .map(|n| {
                if n.gpu_name.trim().is_empty() {
                    n.machine_name.clone()
                } else {
                    n.gpu_name.trim().to_string()
                }
            })
            .collect();
        let pooled = GpuInfo {
            available: true,
            name: format!("{} GPUs pooled ({})", gpu_nodes.len(), names.join(" + ")),
            utilization_pct: util_pct,
            vram_used_mb: used_vram.min(i32::MAX as u64) as i32,
            vram_total_mb: total_vram.min(i32::MAX as u64) as i32,
            temp_c: local_gpu.temp_c,
        };
        (pooled, nodes)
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
        let cfg = self.config_store.load();
        let eff_mode = cfg.cluster.effective_node_mode();
        let mut local = self
            .local_profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        local.is_coordinator = eff_mode.is_server();
        local.node_mode = eff_mode;
        local.contribute_host_hardware = cfg.cluster.contribute_host_hardware;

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
                    node_mode: n.effective_node_mode(),
                    contribute_host_hardware: n.contribute_host_hardware,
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

        let train_snap = self.cluster_training_status_snapshot();
        let train_opt = if train_snap.active || !train_snap.base_model.is_empty() || train_snap.current_round > 0 {
            Some(train_snap)
        } else {
            None
        };

        let contributing_nodes = self.build_contributing_nodes();
        let leases = self.lease_registry.all_leases();
        let inference_pool_mode = *self
            .inference_pool_mode
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cluster_errors = self.lease_registry.cluster_errors();

        ClusterStatusSnapshot {
            active,
            daemon_online: true,
            cluster_epoch: epoch.max(self.lease_registry.current_epoch()),
            is_coordinator: cfg.cluster.effective_node_mode().is_server(),
            node_mode: cfg.cluster.effective_node_mode(),
            contribute_host_hardware: cfg.cluster.contribute_host_hardware,
            network_link_mode: cfg.cluster.network_link_mode,
            transport_mode: cfg.cluster.transport_mode,
            active_nic_name: nic_name,
            active_nic_ip: nic_ip,
            active_link_speed_mbps: nic_speed,
            peers,
            contributing_nodes,
            local_drives: local.storage_drives,
            drive_selection,
            active_plan: plan,
            telemetry,
            training: train_opt,
            leases,
            inference_pool_mode,
            cluster_errors,
            warnings,
            message: if active {
                format!("LAN Cluster active (epoch #{epoch}).")
            } else {
                "LAN Cluster daemon ready (standby).".to_string()
            },
        }
    }

    pub fn local_coordinator_capability(&self) -> ClusterNodeCapability {
        let cfg = self.config_store.load();
        let local = self
            .local_profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut cap = build_local_node_capability(
            &self.node_id,
            &cfg.machine_name,
            if cfg.cluster.effective_node_mode().is_server() {
                "server"
            } else {
                "host"
            },
            cfg.cluster.local_contributes_hardware(),
            cfg.cluster.preferred_nic_name.as_deref(),
            DEFAULT_RPC_GUARD_PORT,
            DEFAULT_SLOT_GUARD_PORT,
        );
        if cap.vram_total_mb == 0 && local.total_vram_mb() > 0 {
            cap.vram_total_mb = local.total_vram_mb();
            cap.vram_free_mb = local.usable_vram_mb();
        }
        if cap.ram_total_mb == 0 && local.ram_total_mb > 0 {
            cap.ram_total_mb = local.ram_total_mb;
            cap.ram_free_mb = local.ram_free_mb;
        }
        if !local.lan_ip.trim().is_empty() && cap.preferred_ip == "127.0.0.1" {
            cap.preferred_ip = local.lan_ip.clone();
        }
        cap.training_venv_ready = self.training_capable;
        cap.unsloth_available = self.training_capable;
        cap.llama_cpp_ready = true;
        let (phase, err, sync_pct) = self
            .local_worker_phase
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        cap.worker_phase = phase;
        cap.worker_error = err;
        cap.sync_progress_pct = sync_pct;
        cap
    }

    pub fn recompute_inference_pool_payload(&self, now: DateTime<Utc>) -> RouterBackendsPushPayload {
        let cfg = self.config_store.load();
        let primary_cap = self.local_coordinator_capability();
        let remote_workers: Vec<ClusterNodeCapability> = self
            .lease_registry
            .active_leases(now)
            .into_iter()
            .filter(|l| l.node_id != self.node_id)
            .map(|l| l.capability)
            .collect();

        let model_tag = self
            .desired_model_tag
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| cfg.active_model.tag.clone());
        let model_digest = self
            .desired_model_digest
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| cfg.active_model.digest.clone());
        let model_gguf_mb = ((cfg.active_model.size_bytes.max(0) as u64) / (1024 * 1024)).max(2048);
        let max_slots = cfg.slots.resolved_count.max(1) as u32;
        let ctx_size = cfg.slots.kv_per_slot_tokens.max(4096) as u32;
        let token = self
            .pairing
            .get_expected_host_token()
            .unwrap_or_default();

        let plan = plan_inference_pool(
            self.lease_registry.current_epoch(),
            &primary_cap.preferred_ip,
            &token,
            &primary_cap,
            &remote_workers,
            &model_tag,
            &model_digest,
            model_gguf_mb,
            2048,
            max_slots,
            ctx_size,
        );

        *self
            .inference_pool_mode
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = plan.pool_mode;

        if !self.is_cluster_training_active() {
            for a in &plan.assignments {
                if a.node_id != self.node_id {
                    let _ = self.lease_registry.assign_work_unit(
                        &a.node_id,
                        TrainingTier::SoloExcluded,
                        a.role,
                        Some(format!("inf-ep{}", self.lease_registry.current_epoch())),
                        a.work_unit.clone(),
                    );
                }
            }
        }
        plan.router_payload
    }

    pub async fn push_inference_pool_to_router(&self) -> bool {
        let payload = self.recompute_inference_pool_payload(Utc::now());
        let url = self
            .router_push_url
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if url.trim().is_empty() {
            return false;
        }
        let client = match reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
        {
            Ok(c) => c,
            Err(_) => return false,
        };
        client
            .post(&url)
            .json(&payload)
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
    }

    pub fn register_active_model_for_relay(self: &Arc<Self>) {
        let cfg = self.config_store.load();
        let tag = cfg.active_model.tag.trim().to_string();
        let digest = cfg.active_model.digest.trim().to_string();
        let gguf_paths: Vec<PathBuf> = cfg
            .active_model
            .gguf_paths
            .iter()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .collect();
        if tag.is_empty() && gguf_paths.is_empty() {
            return;
        }
        if !tag.is_empty() {
            *self.desired_model_tag.lock().unwrap_or_else(|e| e.into_inner()) = Some(tag.clone());
        }
        if !digest.is_empty() {
            *self.desired_model_digest.lock().unwrap_or_else(|e| e.into_inner()) = Some(digest.clone());
        }
        if gguf_paths.is_empty() {
            return;
        }
        let st = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let pairs: Vec<(String, PathBuf)> = gguf_paths
                .into_iter()
                .enumerate()
                .map(|(i, p)| {
                    let name = p
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| format!("shard-{i}.gguf"));
                    (name, p)
                })
                .collect();
            let explicit_dig = if digest.is_empty() { None } else { Some(digest.as_str()) };
            if let Ok(manifest) = st.model_relay.register_model_paths(&tag, explicit_dig, "gguf", &pairs) {
                *st.desired_model_digest.lock().unwrap_or_else(|e| e.into_inner()) = Some(manifest.digest);
            }
        });
    }

    pub fn register_training_bundle_dir(&self, dir: &Path) -> std::io::Result<crate::cluster::model_relay::TrainingBundleManifest> {
        self.model_relay.build_training_bundle(dir)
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

        let train_snap = self.cluster_training_status_snapshot();
        let lease_is_training = active_lease
            .as_ref()
            .is_some_and(|l| l.role.to_ascii_lowercase().contains("train"));
        let training_active = train_snap.active || lease_is_training;
        let training_role = if train_snap.active {
            Some(
                train_snap
                    .participants
                    .iter()
                    .find(|p| p.node_id == local.node_id)
                    .map(|p| {
                        if p.is_dedicated_node {
                            "node".to_string()
                        } else {
                            p.node_mode.as_str().to_string()
                        }
                    })
                    .unwrap_or_else(|| cfg.cluster.effective_node_mode().as_str().to_string()),
            )
        } else if lease_is_training {
            Some("node".to_string())
        } else {
            None
        };
        let training_base_model = if training_active {
            if !train_snap.base_model.is_empty() {
                Some(train_snap.base_model.clone())
            } else {
                active_lease
                    .as_ref()
                    .map(|l| l.model_tag.clone())
                    .filter(|s| !s.is_empty())
            }
        } else {
            None
        };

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
            training_capable: self.training_capable,
            training_active,
            training_role,
            training_round: train_snap.current_round,
            training_base_model,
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
        .route(
            "/oflo/cluster/peers/contribute",
            post(handle_cluster_peer_contribute),
        )
        .route("/oflo/cluster/worker/lease", post(handle_worker_lease))
        .route("/oflo/cluster/worker/stop", post(handle_worker_stop))
        // Unified Control Plane v2 routes (lease registry, wake, config, phase, streaming relays)
        .route("/oflo/cluster/heartbeat", post(handle_cluster_heartbeat))
        .route(
            "/oflo/cluster/lease/release",
            post(handle_cluster_lease_release),
        )
        .route(
            "/oflo/cluster/worker/wake",
            post(handle_cluster_worker_wake),
        )
        .route("/oflo/cluster/config", post(handle_cluster_config_patch))
        .route(
            "/oflo/cluster/worker/phase",
            post(handle_cluster_worker_phase),
        )
        .route(
            "/oflo/cluster/training-bundle/manifest",
            get(handle_training_bundle_manifest),
        )
        .route(
            "/oflo/cluster/training-bundle/archive",
            get(handle_training_bundle_archive),
        )
        .route(
            "/oflo/cluster/models/{digest}/manifest",
            get(handle_model_manifest),
        )
        .route(
            "/oflo/cluster/models/{digest}/files/{index}",
            get(handle_model_file_range),
        )
        // Multi-GPU / Multi-PC Cluster Training control plane routes (extended in place)
        .route(
            "/oflo/cluster/train/status",
            get(handle_cluster_train_status),
        )
        .route("/oflo/cluster/train/plan", post(handle_cluster_train_plan))
        .route(
            "/oflo/cluster/train/start",
            post(handle_cluster_train_start),
        )
        .route("/oflo/cluster/train/stop", post(handle_cluster_train_stop))
        .route(
            "/oflo/cluster/train/upload-delta",
            post(handle_cluster_train_upload_delta),
        )
        .route(
            "/oflo/cluster/train/checkpoint/{round}",
            get(handle_cluster_train_checkpoint),
        )
        .route(
            "/oflo/cluster/train/rounds/begin",
            post(handle_train_round_begin),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/shard/{node_id}",
            get(handle_train_round_shard),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/delta",
            post(handle_train_round_delta),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/barrier",
            get(handle_train_round_barrier),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/checkpoint",
            post(handle_train_round_checkpoint_upload).get(handle_train_round_checkpoint_download),
        )
        .route(
            "/oflo/cluster/train/workunits/claim",
            post(handle_train_workunit_claim),
        )
        .route(
            "/oflo/cluster/train/workunits/{id}/complete",
            post(handle_train_workunit_complete),
        )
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
            let now = Utc::now();
            let _ = reaper_state.reap_expired_worker_lease(now).await;
            let _ = reaper_state.prune_expired_host_contributions(now);
            let expired = reaper_state.lease_registry.reap_expired(now);
            if !expired.is_empty() {
                reaper_state.train_coordinator.notify_topology_change();
                let _ = reaper_state
                    .train_coordinator
                    .requeue_expired_workunits(&reaper_state.lease_registry, now);
                let push_st = Arc::clone(&reaper_state);
                tokio::spawn(async move {
                    let _ = push_st.push_inference_pool_to_router().await;
                });
            }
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
        let _ = state.stop_cluster_training();
    });

    Ok((local_addr, tx, handle))
}

/// Starts `:11438` bound simultaneously to preferred wired/LAN IP + `127.0.0.1`
/// (enforcing private NIC binding without exposing public/Tailscale interfaces).
pub async fn start_cluster_daemon_multi_bind(
    state: Arc<ClusterSupervisorState>,
    bind_ips: &[IpAddr],
    port: u16,
) -> std::io::Result<(
    Vec<SocketAddr>,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
)> {
    let mut listeners = Vec::new();
    let mut addrs = Vec::new();
    for &ip in bind_ips {
        match tokio::net::TcpListener::bind(SocketAddr::new(ip, port)).await {
            Ok(l) => {
                addrs.push(l.local_addr()?);
                listeners.push(l);
            }
            Err(_) if !lan_policy::is_loopback(ip) => {
                // Non-fatal if a secondary LAN IP disappears transiently; loopback stays bound.
            }
            Err(e) => return Err(e),
        }
    }
    if listeners.is_empty() {
        let l = tokio::net::TcpListener::bind(SocketAddr::new(
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port,
        ))
        .await?;
        addrs.push(l.local_addr()?);
        listeners.push(l);
    }
    if let Some(first) = addrs.first() {
        *state.bound_port.lock().unwrap_or_else(|e| e.into_inner()) = first.port();
    }

    let (tx, rx) = oneshot::channel::<()>();
    let shutdown_notify = Arc::new(Notify::new());
    let sn_wait = Arc::clone(&shutdown_notify);
    tokio::spawn(async move {
        let _ = rx.await;
        sn_wait.notify_waiters();
    });

    let reaper_state = Arc::clone(&state);
    let reaper_task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        loop {
            interval.tick().await;
            let now = Utc::now();
            let _ = reaper_state.reap_expired_worker_lease(now).await;
            let _ = reaper_state.prune_expired_host_contributions(now);
            let expired = reaper_state.lease_registry.reap_expired(now);
            if !expired.is_empty() {
                reaper_state.train_coordinator.notify_topology_change();
                let _ = reaper_state
                    .train_coordinator
                    .requeue_expired_workunits(&reaper_state.lease_registry, now);
                let push_st = Arc::clone(&reaper_state);
                tokio::spawn(async move {
                    let _ = push_st.push_inference_pool_to_router().await;
                });
            }
        }
    });

    let mut server_handles = Vec::with_capacity(listeners.len());
    for listener in listeners {
        let app = build_cluster_router(Arc::clone(&state))
            .into_make_service_with_connect_info::<SocketAddr>();
        let sn = Arc::clone(&shutdown_notify);
        server_handles.push(tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    sn.notified().await;
                })
                .await;
        }));
    }

    let handle = tokio::spawn(async move {
        for h in server_handles {
            let _ = h.await;
        }
        reaper_task.abort();
        let _ = state.stop_worker_runtime().await;
        let _ = state.stop_cluster_training();
    });

    Ok((addrs, tx, handle))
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
    let cfg = st.config_store.load();
    let eff_mode = cfg.cluster.effective_node_mode();
    let mut profile = st
        .local_profile
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    profile.is_coordinator = eff_mode.is_server();
    profile.node_mode = eff_mode;
    profile.contribute_host_hardware = cfg.cluster.contribute_host_hardware;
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
        contribute_host_hardware: None,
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

async fn handle_cluster_peer_contribute(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<HostContributionReport>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    match st.record_host_contribution_at(&req, addr.ip(), Utc::now()) {
        Ok((node_id, contributing)) => {
            let contributing_nodes = st.build_contributing_nodes();
            let message = if contributing {
                format!(
                    "Host peer '{node_id}' added to active contributing GPU pool ({}s TTL).",
                    HOST_CONTRIBUTION_TTL_SECS
                )
            } else {
                format!("Host peer '{node_id}' removed from active contributing GPU pool.")
            };
            Json(HostContributionResponse {
                ok: true,
                node_id,
                contributing,
                message,
                contributing_nodes,
            })
            .into_response()
        }
        Err((status, detail)) => (
            status,
            Json(json!({
                "ok": false,
                "error": detail,
            })),
        )
            .into_response(),
    }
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

// --- Multi-GPU / Multi-PC Cluster Training Control Plane Handlers ---

async fn handle_cluster_train_status(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    Json(st.cluster_training_status_snapshot()).into_response()
}

async fn handle_cluster_train_plan(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<ClusterTrainingPlanRequest>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let plan = st.compute_training_plan(&req);
    Json(plan).into_response()
}

async fn handle_cluster_train_start(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<ClusterTrainingPlanRequest>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }

    if st.is_cluster_training_active() {
        return (
            StatusCode::CONFLICT,
            Json(ClusterTrainingActionResponse {
                ok: false,
                message: "Cluster training is already active.".to_string(),
                status: Some(st.cluster_training_status_snapshot()),
                plan: None,
            }),
        )
            .into_response();
    }

    let req = body.map(|b| b.0).unwrap_or_default();
    let plan = st.compute_training_plan(&req);
    if plan.active_gpu_count == 0 || plan.participants.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ClusterTrainingActionResponse {
                ok: false,
                message: "Cannot start cluster training: at least 1 active contributing GPU is required."
                    .to_string(),
                status: Some(st.cluster_training_status_snapshot()),
                plan: Some(plan),
            }),
        )
            .into_response();
    }

    // Pause active cluster inference cleanly so pooled GPUs dedicate VRAM to training
    *st.active.lock().unwrap_or_else(|e| e.into_inner()) = false;
    *st.telemetry.lock().unwrap_or_else(|e| e.into_inner()) = None;
    let _ = st.stop_worker_runtime().await;

    let mut running_participants = plan.participants.clone();
    for p in &mut running_participants {
        p.status = "running".to_string();
    }

    let now_iso = Utc::now().to_rfc3339();
    let status_snap = ClusterTrainingStatusSnapshot {
        active: true,
        base_model: plan.base_model.clone(),
        method: plan.method.clone(),
        sync_strategy: plan.sync_strategy,
        current_round: 0,
        total_rounds: plan.total_rounds,
        sync_every_steps: plan.sync_every_steps,
        participants: running_participants,
        combined_vram_mb: plan.combined_vram_mb,
        merged_adapter_path: None,
        last_error: None,
        updated_utc: Some(now_iso),
    };

    // Persist shard dispatch plan atomically for Python/PowerShell trainers
    let plan_dir = st.cluster_training_dir();
    if let Ok(plan_json) = serde_json::to_vec_pretty(&plan) {
        let _ = write_bytes_atomic(&plan_dir.join("active-plan.json"), &plan_json);
    }

    {
        let mut guard = st
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.status = status_snap.clone();
        guard.active_plan = Some(plan.clone());
        guard.round_deltas.clear();
        guard.round_checkpoints.clear();
    }

    Json(ClusterTrainingActionResponse {
        ok: true,
        message: format!(
            "Cluster training started for '{}' ({:?}, {} GPU(s), {} MB pooled VRAM, sync every {} steps).",
            plan.base_model,
            plan.sync_strategy,
            plan.active_gpu_count,
            plan.combined_vram_mb,
            plan.sync_every_steps
        ),
        status: Some(status_snap),
        plan: Some(plan),
    })
    .into_response()
}

async fn handle_cluster_train_stop(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let (was_active, snap) = st.stop_cluster_training();
    Json(ClusterTrainingActionResponse {
        ok: true,
        message: if was_active {
            "Cluster training stopped cleanly and worker children reaped.".to_string()
        } else {
            "Cluster training was already idle.".to_string()
        },
        status: Some(snap),
        plan: None,
    })
    .into_response()
}

async fn handle_cluster_train_upload_delta(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<ClusterTrainDeltaUploadRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }

    let node_id = req.node_id.trim().to_string();
    if req.round == 0 || node_id.is_empty() || req.sample_count == 0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "invalid_delta_metadata",
                "detail": "round (>0), nodeId (non-empty), and sampleCount (>0) are required."
            })),
        )
            .into_response();
    }

    let expected_sha = req
        .sha256
        .trim()
        .trim_start_matches("sha256:")
        .to_ascii_lowercase();
    if !is_valid_sha256_hex(&expected_sha) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "invalid_sha256_format",
                "detail": "sha256 must be a valid 64-character hexadecimal digest."
            })),
        )
            .into_response();
    }

    let decoded = match decode_base64(&req.payload_base64) {
        Ok(b) if !b.is_empty() => b,
        Ok(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "empty_delta_payload",
                    "detail": "payloadBase64 decoded to 0 bytes."
                })),
            )
                .into_response();
        }
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": "invalid_base64",
                    "detail": err
                })),
            )
                .into_response();
        }
    };

    if decoded.len() > MAX_CLUSTER_DELTA_BYTES {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({
                "ok": false,
                "error": "delta_payload_too_large",
                "maxBytes": MAX_CLUSTER_DELTA_BYTES
            })),
        )
            .into_response();
    }

    let actual_sha = hex::encode(Sha256::digest(&decoded));
    if !constant_time_eq(actual_sha.as_bytes(), expected_sha.as_bytes()) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "sha256_mismatch",
                "detail": "Uploaded LoRA delta failed SHA-256 integrity verification.",
                "expectedSha256": expected_sha,
                "actualSha256": actual_sha
            })),
        )
            .into_response();
    }

    let round_dir = st
        .cluster_training_dir()
        .join(format!("round-{}", req.round));
    let safe_node = sanitize_node_id_for_filename(&node_id);
    let delta_path = round_dir.join(format!("delta-{safe_node}.bin"));
    if let Err(e) = write_bytes_atomic(&delta_path, &decoded) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": format!("Failed persisting round delta: {e}") })),
        )
            .into_response();
    }

    let bytes_stored = decoded.len();
    let deltas_received_for_round = {
        let mut guard = st
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let round_map = guard.round_deltas.entry(req.round).or_default();
        round_map.insert(
            node_id.clone(),
            StoredRoundDelta {
                sample_count: req.sample_count,
                file_path: delta_path,
            },
        );

        let mut contributor_frames: Vec<(String, u64, Vec<u8>)> = Vec::with_capacity(round_map.len());
        let mut contributor_ids: Vec<String> = Vec::with_capacity(round_map.len());
        let mut total_samples: u64 = 0;
        for (nid, meta) in round_map.iter() {
            if let Ok(raw) = fs::read(&meta.file_path) {
                contributor_frames.push((nid.clone(), meta.sample_count, raw));
                contributor_ids.push(nid.clone());
                total_samples = total_samples.saturating_add(meta.sample_count);
            }
        }
        let received_count = round_map.len();

        let merged_bytes = build_merged_round_checkpoint_bytes(&contributor_frames);
        let merged_sha = hex::encode(Sha256::digest(&merged_bytes));
        let cp_path = round_dir.join("merged-checkpoint.bin");
        if let Err(e) = write_bytes_atomic(&cp_path, &merged_bytes) {
            guard.status.last_error = Some(format!("Failed writing merged checkpoint: {e}"));
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("Failed persisting merged checkpoint: {e}") })),
            )
                .into_response();
        }

        let cp_path_str = cp_path.to_string_lossy().to_string();
        guard.round_checkpoints.insert(
            req.round,
            StoredRoundCheckpoint {
                round: req.round,
                sha256: merged_sha,
                file_path: cp_path,
                byte_length: merged_bytes.len(),
                contributor_node_ids: contributor_ids,
                total_sample_count: total_samples,
            },
        );

        guard.status.current_round = guard.status.current_round.max(req.round);
        guard.status.merged_adapter_path = Some(cp_path_str);
        guard.status.last_error = None;
        guard.status.updated_utc = Some(Utc::now().to_rfc3339());
        for p in &mut guard.status.participants {
            if p.node_id == node_id {
                p.last_completed_round = p.last_completed_round.max(req.round);
                p.status = "synced".to_string();
            }
        }
        received_count
    };

    Json(ClusterTrainDeltaUploadResponse {
        ok: true,
        round: req.round,
        node_id,
        sample_count: req.sample_count,
        sha256: actual_sha,
        bytes_stored,
        deltas_received_for_round,
        message: format!(
            "Verified and stored LoRA delta for round {} ({} bytes).",
            req.round, bytes_stored
        ),
    })
    .into_response()
}

#[derive(Deserialize, Default)]
struct CheckpointQuery {
    #[serde(default)]
    raw: Option<String>,
}

async fn handle_cluster_train_checkpoint(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(round): AxumPath<u32>,
    Query(q): Query<CheckpointQuery>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }

    let cp_opt = {
        let guard = st
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.round_checkpoints.get(&round).map(|c| {
            (
                c.round,
                c.sha256.clone(),
                c.file_path.clone(),
                c.byte_length,
                c.contributor_node_ids.clone(),
                c.total_sample_count,
            )
        })
    };

    let Some((cp_round, expected_sha, file_path, _byte_len, contributors, total_samples)) = cp_opt
    else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": "checkpoint_not_found",
                "round": round
            })),
        )
            .into_response();
    };

    let bytes = match fs::read(&file_path) {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("Failed reading checkpoint: {e}") })),
            )
                .into_response();
        }
    };

    let actual_sha = hex::encode(Sha256::digest(&bytes));
    if !constant_time_eq(actual_sha.as_bytes(), expected_sha.as_bytes()) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "ok": false,
                "error": "checkpoint_integrity_failed",
                "round": cp_round
            })),
        )
            .into_response();
    }

    let want_raw = q
        .raw
        .as_deref()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        || headers
            .get(header::ACCEPT)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.contains("application/octet-stream"));

    if want_raw {
        let mut resp = (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "application/octet-stream"),
                (header::CACHE_CONTROL, "immutable"),
            ],
            Body::from(bytes),
        )
            .into_response();
        if let Ok(val) = HeaderValue::from_str(&actual_sha) {
            resp.headers_mut().insert("X-Oflo-Sha256", val);
        }
        return resp;
    }

    let dto = ClusterTrainCheckpointResponse {
        ok: true,
        round: cp_round,
        sha256: actual_sha.clone(),
        byte_length: bytes.len(),
        payload_base64: encode_base64(&bytes),
        contributor_node_ids: contributors,
        total_sample_count: total_samples,
        merged_adapter_path: Some(file_path.to_string_lossy().to_string()),
    };
    let mut resp = (StatusCode::OK, Json(dto)).into_response();
    if let Ok(val) = HeaderValue::from_str(&actual_sha) {
        resp.headers_mut().insert("X-Oflo-Sha256", val);
    }
    resp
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
    let range_hdr = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    stream_file_response(
        path,
        Some(sha256.to_ascii_lowercase()),
        range_hdr,
        "application/octet-stream",
    )
    .await
}

// ============================================================================
// Unified Control Plane v2 Handlers (Lease, Wake, Config, Relay, Train Rounds)
// ============================================================================

async fn handle_cluster_heartbeat(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<HeartbeatRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let requested_epoch = req.cluster_epoch;
    let requested_ttl = req.lease_ttl_sec;
    let Some(mut cap) = req.into_capability() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "missing_node_capability" })),
        )
            .into_response();
    };
    if cap.node_id.trim().is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "node_id_required" })),
        )
            .into_response();
    }
    if cap.preferred_ip.trim().is_empty() {
        cap.preferred_ip = lan_policy::normalize_ip(addr.ip()).to_string();
    }

    let now = Utc::now();
    let rec = match st
        .lease_registry
        .upsert_heartbeat(now, cap, requested_epoch, requested_ttl)
    {
        Ok(r) => r,
        Err(fence) => {
            return (
                StatusCode::CONFLICT,
                Json(json!({
                    "ok": false,
                    "error": "stale_cluster_epoch",
                    "currentEpoch": fence.current_epoch,
                    "requestedEpoch": fence.requested_epoch,
                })),
            )
                .into_response();
        }
    };

    st.train_coordinator.notify_topology_change();
    let router_payload = st.recompute_inference_pool_payload(now);
    let push_st = Arc::clone(&st);
    tokio::spawn(async move {
        let url = push_st
            .router_push_url
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if !url.trim().is_empty() {
            if let Ok(client) = reqwest::Client::builder().timeout(Duration::from_secs(2)).build() {
                let _ = client.post(&url).json(&router_payload).send().await;
            }
        }
    });

    let updated = st
        .lease_registry
        .get_lease(&rec.node_id)
        .unwrap_or(rec);
    let bundle_ver = st
        .model_relay
        .get_training_bundle_manifest()
        .map(|m| m.version_sha256);
    let desired_digest = st
        .desired_model_digest
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let desired_tag = st
        .desired_model_tag
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    Json(st.lease_registry.build_directive(
        &updated,
        bundle_ver,
        desired_digest,
        desired_tag,
    ))
    .into_response()
}

async fn handle_cluster_lease_release(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<LeaseReleaseRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let now = Utc::now();
    match st
        .lease_registry
        .release_lease(&req.node_id, req.cluster_epoch, &req.reason, now)
    {
        Ok(rec_opt) => {
            st.train_coordinator.notify_topology_change();
            let _ = st
                .train_coordinator
                .requeue_expired_workunits(&st.lease_registry, now);
            let push_st = Arc::clone(&st);
            tokio::spawn(async move {
                let _ = push_st.push_inference_pool_to_router().await;
            });
            Json(json!({
                "ok": true,
                "nodeId": req.node_id,
                "released": rec_opt.is_some(),
                "lease": rec_opt,
            }))
            .into_response()
        }
        Err(fence) => (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": "stale_cluster_epoch",
                "currentEpoch": fence.current_epoch,
                "requestedEpoch": fence.requested_epoch,
            })),
        )
            .into_response(),
    }
}

async fn handle_cluster_worker_wake(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<WorkerWakeRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    st.worker_wake_notify.notify_waiters();
    Json(json!({
        "ok": true,
        "woken": true,
        "reason": req.reason,
        "clusterEpoch": st.lease_registry.current_epoch(),
    }))
    .into_response()
}

async fn handle_cluster_config_patch(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<ClusterConfigPatchRequest>,
) -> Response {
    if let Err(resp) = guard_loopback_only(addr.ip()) {
        return resp;
    }
    let mut cfg = st.config_store.load();
    if let Some(en) = req.enabled {
        cfg.cluster.enabled = en;
    }
    if let Some(contrib) = req.contribute_host_hardware {
        cfg.cluster.contribute_host_hardware = contrib;
        st.local_profile
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contribute_host_hardware = contrib;
    }
    if let Some(ttl) = req.lease_ttl_sec {
        let clamped = clamp_lease_ttl_sec(ttl);
        cfg.cluster.lease_ttl_sec = clamped;
        cfg.cluster.lease_ttl_ms = clamped * 1000;
        st.lease_registry.set_default_lease_ttl_sec(clamped);
    }
    if let Some(cap) = req.model_cache_cap_gb {
        cfg.cluster.model_cache_cap_gb = cap.max(1);
    }
    if let Some(mode) = req.transport_mode {
        cfg.cluster.set_transport_mode(mode);
    }
    if let Some(ref ip) = req.coordinator_ip {
        let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
        if let Ok(clean) = lan_policy::validate_cluster_peer_ip(ip, allow_ll) {
            if !cfg.cluster.manual_peer_ips.contains(&clean) {
                cfg.cluster.manual_peer_ips.insert(0, clean);
            }
        }
    }
    if let Some(tag) = req.desired_model_tag {
        *st.desired_model_tag.lock().unwrap_or_else(|e| e.into_inner()) = Some(tag);
    }
    if let Some(dig) = req.desired_model_digest {
        *st.desired_model_digest.lock().unwrap_or_else(|e| e.into_inner()) = Some(dig);
    }
    let _ = st.config_store.save(cfg.clone(), false);
    st.lease_registry.notify_config_updated();
    st.worker_wake_notify.notify_waiters();

    Json(json!({
        "ok": true,
        "clusterEpoch": st.lease_registry.current_epoch(),
        "contributeHostHardware": cfg.cluster.contribute_host_hardware,
        "leaseTtlSec": cfg.cluster.lease_ttl_sec,
        "modelCacheCapGb": cfg.cluster.model_cache_cap_gb,
    }))
    .into_response()
}

async fn handle_cluster_worker_phase(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<WorkerPhaseUpdateRequest>,
) -> Response {
    if let Err(resp) = guard_loopback_only(addr.ip()) {
        return resp;
    }
    *st.local_worker_phase.lock().unwrap_or_else(|e| e.into_inner()) = (
        req.phase,
        req.error.clone(),
        req.sync_progress_pct,
    );
    if let Some(ref err_msg) = req.error {
        st.lease_registry
            .record_error(&st.node_id, "worker_phase_error", err_msg, Utc::now());
    } else {
        st.lease_registry.clear_node_errors(&st.node_id);
    }
    st.worker_wake_notify.notify_waiters();
    Json(json!({
        "ok": true,
        "phase": req.phase,
        "error": req.error,
    }))
    .into_response()
}

async fn handle_training_bundle_manifest(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    match st.model_relay.get_training_bundle_manifest() {
        Some(m) => Json(m).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "training_bundle_not_ready" })),
        )
            .into_response(),
    }
}

async fn handle_training_bundle_archive(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let Some((sha, path)) = st.model_relay.get_training_bundle_archive() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "training_bundle_not_ready" })),
        )
            .into_response();
    };
    let range_hdr = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    stream_file_response(path, Some(sha), range_hdr, "application/x-tar").await
}

async fn handle_model_manifest(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(digest): AxumPath<String>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    match st.model_relay.get_model_manifest(&digest) {
        Some(m) => Json(m).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "model_manifest_not_found", "digest": digest })),
        )
            .into_response(),
    }
}

async fn handle_model_file_range(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath((digest, index)): AxumPath<(String, usize)>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let Some(entry) = st.model_relay.get_model_file(&digest, index) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "model_file_not_found", "digest": digest, "index": index })),
        )
            .into_response();
    };
    let range_hdr = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    stream_file_response(
        entry.local_path,
        Some(entry.sha256),
        range_hdr,
        "application/octet-stream",
    )
    .await
}

async fn handle_train_round_begin(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(mut req): Json<BeginRoundRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    if req.model.is_none() {
        let cfg = st.config_store.load();
        let tag = req
            .base_model_tag
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&cfg.active_model.tag);
        let digest = req
            .base_model_digest
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&cfg.active_model.digest);
        let size_bytes = cfg.active_model.size_bytes.max(0) as u64;
        req.model = Some(crate::cluster::compute_planner::ModelArchitectureSpec::infer_from_tag_and_bytes(
            tag, digest, size_bytes,
        ));
    }
    let local_cap = st.local_coordinator_capability();
    let res = st
        .train_coordinator
        .begin_round(req, local_cap, &st.lease_registry, Utc::now());
    Json(res).into_response()
}

#[derive(Deserialize, Default)]
struct ShardQuery {
    #[serde(default)]
    format: Option<String>,
}

async fn handle_train_round_shard(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath((round, node_id)): AxumPath<(u32, String)>,
    Query(q): Query<ShardQuery>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let want_json = q.format.as_deref().map(|f| f.eq_ignore_ascii_case("json")).unwrap_or(false);
    if !want_json {
        if let Some((path, sha, sample_count)) = st.train_coordinator.get_shard_file(round, &node_id) {
            let range_hdr = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
            let mut resp = stream_file_response(path, Some(sha), range_hdr, "application/x-ndjson").await;
            if let Ok(hv) = HeaderValue::from_str(&sample_count.to_string()) {
                resp.headers_mut().insert(axum::http::header::HeaderName::from_static("x-oflo-sample-count"), hv);
            }
            return resp;
        }
    }
    match st.train_coordinator.get_shard(round, &node_id) {
        Some(shard) => Json(shard).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "shard_not_found", "round": round, "nodeId": node_id })),
        )
            .into_response(),
    }
}

async fn handle_train_round_delta(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(round): AxumPath<u32>,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: axum::body::Bytes,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().contains("application/json"))
        .unwrap_or(false);

    let (node_id, sample_count, observed_steps_per_sec, exp_sha, fmt, raw_bytes) = if is_json {
        let req: RoundDeltaSubmission = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({ "ok": false, "error": format!("Invalid delta JSON: {e}") })),
                )
                    .into_response();
            }
        };
        let bytes = if req.payload_base64.trim().is_empty() {
            Vec::new()
        } else {
            match decode_base64(&req.payload_base64) {
                Ok(b) if b.len() <= MAX_CLUSTER_DELTA_BYTES => b,
                Ok(_) => {
                    return (
                        StatusCode::PAYLOAD_TOO_LARGE,
                        Json(json!({ "ok": false, "error": "delta_payload_too_large" })),
                    )
                        .into_response();
                }
                Err(e) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({ "ok": false, "error": e })),
                    )
                        .into_response();
                }
            }
        };
        let sha = if req.sha256.trim().is_empty() { None } else { Some(req.sha256) };
        (req.node_id, req.sample_count, req.observed_steps_per_sec, sha, "safetensors".to_string(), bytes)
    } else {
        if body.len() > MAX_CLUSTER_DELTA_BYTES {
            return (
                StatusCode::PAYLOAD_TOO_LARGE,
                Json(json!({ "ok": false, "error": "delta_payload_too_large" })),
            )
                .into_response();
        }
        let node_id = headers
            .get("x-oflo-node-id")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("")
            .to_string();
        if node_id.is_empty() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "missing X-Oflo-Node-Id header" })),
            )
                .into_response();
        }
        let sample_count = headers
            .get("x-oflo-sample-count")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(1);
        let steps_per_sec = headers
            .get("x-oflo-steps-per-sec")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let sha = headers
            .get("x-oflo-sha256")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let fmt = headers
            .get("x-oflo-format")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "safetensors".to_string());
        (node_id, sample_count, steps_per_sec, sha, fmt, body.to_vec())
    };

    match st.train_coordinator.submit_delta_with_format(
        round,
        &node_id,
        sample_count,
        observed_steps_per_sec,
        exp_sha.as_deref(),
        &fmt,
        &raw_bytes,
    ) {
        Ok(res) => Json(res).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct BarrierQuery {
    #[serde(default)]
    wait_sec: Option<u64>,
}

async fn handle_train_round_barrier(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(round): AxumPath<u32>,
    Query(q): Query<BarrierQuery>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let wait_sec = q.wait_sec.unwrap_or(5).clamp(0, 15);
    match st
        .train_coordinator
        .wait_barrier(round, wait_sec, &st.lease_registry)
        .await
    {
        Some(b) => Json(b).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "round_not_found", "round": round })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RoundCheckpointUploadRequest {
    #[serde(default)]
    contributor_node_ids: Vec<String>,
    #[serde(default)]
    total_sample_count: u64,
    #[serde(default)]
    payload_base64: String,
}

async fn handle_train_round_checkpoint_upload(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(round): AxumPath<u32>,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: axum::body::Bytes,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let is_json = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.to_ascii_lowercase().contains("application/json"))
        .unwrap_or(false);

    let (contributors, total_samples, bytes) = if is_json {
        let req: RoundCheckpointUploadRequest = match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return (
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({ "ok": false, "error": format!("Invalid checkpoint JSON: {e}") })),
                )
                    .into_response();
            }
        };
        let b = match decode_base64(&req.payload_base64) {
            Ok(b) => b,
            Err(e) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "ok": false, "error": e })),
                )
                    .into_response();
            }
        };
        (req.contributor_node_ids, req.total_sample_count, b)
    } else {
        (Vec::new(), 0u64, body.to_vec())
    };
    match st
        .train_coordinator
        .store_checkpoint(round, contributors, total_samples, &bytes)
    {
        Ok(meta) => Json(json!({ "ok": true, "checkpoint": meta })).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn handle_train_round_checkpoint_download(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(round): AxumPath<u32>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let Some(meta) = st.train_coordinator.get_checkpoint(round) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "checkpoint_not_found", "round": round })),
        )
            .into_response();
    };
    let range_hdr = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    stream_file_response(
        meta.file_path,
        Some(meta.sha256),
        range_hdr,
        "application/octet-stream",
    )
    .await
}

async fn handle_train_workunit_claim(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<WorkUnitClaimRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let now = Utc::now();
    let _ = st
        .train_coordinator
        .requeue_expired_workunits(&st.lease_registry, now);
    match st
        .train_coordinator
        .claim_workunit(&req.node_id, &req.task_kinds, now)
    {
        Some(wu) => Json(json!({ "ok": true, "workUnit": wu })).into_response(),
        None => Json(json!({ "ok": true, "workUnit": null })).into_response(),
    }
}

async fn handle_train_workunit_complete(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<WorkUnitCompleteRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    match st
        .train_coordinator
        .complete_workunit(&id, &req.node_id, req.result, Utc::now())
    {
        Ok(wu) => Json(json!({ "ok": true, "workUnit": wu })).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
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
    cfg.cluster.set_transport_mode(mode);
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

    #[test]
    fn base64_codec_round_trips_all_padding_lengths_and_rejects_corrupt_input() {
        for len in [0usize, 1, 2, 3, 4, 5, 17, 63, 64, 255] {
            let src: Vec<u8> = (0..len).map(|i| (i * 37 + 13) as u8).collect();
            let enc = encode_base64(&src);
            let dec = decode_base64(&enc).expect("valid base64");
            assert_eq!(dec, src, "Mismatch at len {len}");
        }
        assert!(decode_base64("abc").is_err());
        assert!(decode_base64("@@@@").is_err());
        assert!(decode_base64("====").is_err());
    }

    #[tokio::test]
    async fn cluster_train_http_lifecycle_delta_sha256_tamper_checkpoint_stop_and_lan_server_mount()
    {
        use crate::cluster::models::{ClusterTrainSyncStrategy, StorageBusType};
        use crate::lan_server::{start_lan_server, LanServerState};
        use crate::ollama::OllamaCatalogService;
        use crate::telemetry::TelemetryStore;
        use std::process::Stdio;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let _ = store.ensure_host_auth_token();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir.clone())));

        let lan_state = Arc::new(LanServerState::new(
            Arc::new(TelemetryStore::new(&state_dir, None)),
            Arc::clone(&store),
            Arc::clone(&pairing),
            Arc::new(OllamaCatalogService::new(Arc::clone(&store))),
            Arc::clone(&sm),
        ));
        let sup = Arc::clone(&lan_state.cluster_supervisor);

        // Configure Server PC local profile with a 24GB GPU
        {
            let mut local = sup.local_profile.lock().unwrap();
            local.node_id = "server-main".into();
            local.host_name = "SERVER-PC".into();
            local.lan_ip = "192.168.1.10".into();
            local.is_coordinator = true;
            local.node_mode = ClusterMachineRole::Server;
            local.contribute_host_hardware = true;
            local.link_class = LinkClass::WiredEthernet;
            local.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 4090".into(),
                vram_total_mb: 24_576,
                vram_free_mb: 23_000,
                mem_bw_gbps: 1008.0,
                compute_tflops_fp16: 165.0,
                pcie_gen: 4,
                pcie_lanes: 16,
                bw_provenance: "measured".into(),
            }];
            local.storage_drives = vec![StorageDriveProfile {
                drive_root: "C:\\".into(),
                volume_label: "NVME".into(),
                bus_type: StorageBusType::Nvme,
                seq_read_mbps: 7000.0,
                rand4k_iops: 900_000.0,
                total_bytes: 2_000_000_000_000,
                free_bytes: 1_000_000_000_000,
                is_selected_fastest: true,
                provenance: "measured".into(),
            }];
        }

        // Register a non-contributing Host PC + a contributing OfloNode PC
        sup.register_peer(NodeHardwareProfile {
            node_id: "host-workstation".into(),
            host_name: "HOST-WORKSTATION".into(),
            lan_ip: "192.168.1.20".into(),
            is_coordinator: false,
            node_mode: ClusterMachineRole::Host,
            contribute_host_hardware: false,
            link_class: LinkClass::WiredEthernet,
            link_speed_mbps: 2500,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 4080".into(),
                vram_total_mb: 16_384,
                vram_free_mb: 15_000,
                mem_bw_gbps: 716.0,
                compute_tflops_fp16: 97.0,
                pcie_gen: 4,
                pcie_lanes: 16,
                bw_provenance: "measured".into(),
            }],
            ram_total_mb: 65_536,
            ram_free_mb: 48_000,
            online: true,
            ..NodeHardwareProfile::default()
        });
        sup.register_peer(NodeHardwareProfile {
            node_id: "oflo-node-rig".into(),
            host_name: "OFLO-NODE-1".into(),
            lan_ip: "192.168.1.30".into(),
            is_coordinator: false,
            node_mode: ClusterMachineRole::Host,
            contribute_host_hardware: true,
            link_class: LinkClass::WiredEthernet,
            link_speed_mbps: 2500,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 4070".into(),
                vram_total_mb: 12_288,
                vram_free_mb: 11_500,
                mem_bw_gbps: 504.0,
                compute_tflops_fp16: 58.0,
                pcie_gen: 4,
                pcie_lanes: 16,
                bw_provenance: "measured".into(),
            }],
            ram_total_mb: 32_768,
            ram_free_mb: 24_000,
            online: true,
            ..NodeHardwareProfile::default()
        });

        // Start live LAN server (:11435 mock) which mounts /oflo/cluster/train/* via build_cluster_router
        let (lan_addr, lan_tx, lan_handle) = start_lan_server(Arc::clone(&lan_state), 0)
            .await
            .unwrap();
        let client = OfloControlClient::new(Some(Arc::clone(&store)));

        // 1. Plan: non-contributing Host MUST be excluded; Server + OfloNode included
        let plan_res = client
            .post_cluster_train_plan(
                &ClusterTrainingPlanRequest {
                    base_model: Some("qwen3-coder:30b".into()),
                    method: Some("sft".into()),
                    sync_strategy: Some(ClusterTrainSyncStrategy::DiLoCo),
                    sync_every_steps: Some(8),
                    total_rounds: Some(4),
                    include_contributing_host: Some(true),
                    nodes: None,
                },
                "127.0.0.1",
                Some(lan_addr.port()),
                None,
                true,
            )
            .await;
        assert!(plan_res.ok, "plan failed: {}", plan_res.error);
        let plan = plan_res.data.unwrap();
        assert_eq!(plan.participants.len(), 2);
        assert!(plan.participants.iter().all(|p| p.node_id != "host-workstation"));
        assert!(plan.excluded_nodes.iter().any(|p| p.node_id == "host-workstation"));
        assert_eq!(plan.combined_vram_mb, 24_576 + 12_288);

        // 1b. Toggle Host contribute_host_hardware = true -> Host IS included in /oflo/cluster/train/plan!
        sup.peers
            .lock()
            .unwrap()
            .get_mut("host-workstation")
            .unwrap()
            .contribute_host_hardware = true;
        let plan_inc = client
            .post_cluster_train_plan(
                &ClusterTrainingPlanRequest {
                    base_model: Some("qwen3-coder:30b".into()),
                    method: Some("sft".into()),
                    sync_strategy: Some(ClusterTrainSyncStrategy::DiLoCo),
                    sync_every_steps: Some(8),
                    total_rounds: Some(4),
                    include_contributing_host: Some(true),
                    nodes: None,
                },
                "127.0.0.1",
                Some(lan_addr.port()),
                None,
                true,
            )
            .await
            .data
            .unwrap();
        assert_eq!(plan_inc.participants.len(), 3);
        assert!(plan_inc
            .participants
            .iter()
            .any(|p| p.node_id == "host-workstation" && p.shard_percent > 0.0));
        assert_eq!(plan_inc.combined_vram_mb, 24_576 + 16_384 + 12_288);

        // Reset Host back to non-contributing for the training run check below
        sup.peers
            .lock()
            .unwrap()
            .get_mut("host-workstation")
            .unwrap()
            .contribute_host_hardware = false;

        // 2. Activate cluster inference first, then verify /oflo/cluster/train/start pauses inference cleanly
        *sup.active.lock().unwrap() = true;
        let start_res = client
            .post_cluster_train_start(
                &ClusterTrainingPlanRequest {
                    base_model: Some("qwen3-coder:30b".into()),
                    method: Some("sft".into()),
                    sync_strategy: Some(ClusterTrainSyncStrategy::DiLoCo),
                    sync_every_steps: Some(8),
                    total_rounds: Some(4),
                    include_contributing_host: Some(true),
                    nodes: None,
                },
                "127.0.0.1",
                Some(lan_addr.port()),
                None,
                true,
            )
            .await;
        assert!(start_res.ok, "start failed: {}", start_res.error);
        assert!(
            !*sup.active.lock().unwrap(),
            "Cluster inference must be paused when cluster training starts"
        );
        let st_running = client
            .get_cluster_train_status("127.0.0.1", Some(lan_addr.port()), None, true)
            .await
            .data
            .unwrap();
        assert!(st_running.active);
        assert_eq!(st_running.base_model, "qwen3-coder:30b");
        assert_eq!(st_running.participants.len(), 2);

        // Verify /oflo/node/status reflects trainingCapable: true and active training participation
        let node_status = sup.build_node_appliance_status();
        assert!(node_status.training_capable);
        assert!(node_status.training_active);
        assert_eq!(
            node_status.training_base_model.as_deref(),
            Some("qwen3-coder:30b")
        );

        // 3. Upload valid delta #1 (JSON tensor delta) + tamper-rejected delta -> 400 + valid delta #2
        let d1_bytes = br#"{"tensors":{"lora_A":[1.0,2.0],"lora_B":[3.0,4.0]}}"#;
        let d1_sha = hex::encode(Sha256::digest(d1_bytes));
        let d1_b64 = encode_base64(d1_bytes);

        // Tampered SHA-256 must be strictly rejected with HTTP 400!
        let bad_sha = "0".repeat(64);
        let tamper_res = client
            .post_cluster_train_upload_delta(
                &ClusterTrainDeltaUploadRequest {
                    round: 1,
                    node_id: "server-main".into(),
                    sample_count: 100,
                    sha256: bad_sha,
                    payload_base64: d1_b64.clone(),
                },
                "127.0.0.1",
                Some(lan_addr.port()),
                None,
                true,
            )
            .await;
        assert!(!tamper_res.ok);
        assert_eq!(tamper_res.status_code, 400);

        let up1 = client
            .post_cluster_train_upload_delta(
                &ClusterTrainDeltaUploadRequest {
                    round: 1,
                    node_id: "server-main".into(),
                    sample_count: 300,
                    sha256: d1_sha,
                    payload_base64: d1_b64,
                },
                "127.0.0.1",
                Some(lan_addr.port()),
                None,
                true,
            )
            .await;
        assert!(up1.ok, "delta 1 failed: {}", up1.error);

        let d2_bytes = br#"{"tensors":{"lora_A":[5.0,6.0],"lora_B":[7.0,8.0]}}"#;
        let d2_sha = hex::encode(Sha256::digest(d2_bytes));
        let up2 = client
            .post_cluster_train_upload_delta(
                &ClusterTrainDeltaUploadRequest {
                    round: 1,
                    node_id: "oflo-node-rig".into(),
                    sample_count: 100,
                    sha256: d2_sha,
                    payload_base64: encode_base64(d2_bytes),
                },
                "127.0.0.1",
                Some(lan_addr.port()),
                None,
                true,
            )
            .await;
        assert!(up2.ok, "delta 2 failed: {}", up2.error);
        assert_eq!(up2.data.unwrap().deltas_received_for_round, 2);

        // 4. Fetch merged checkpoint for round 1 and verify SHA-256 + weighted tensor average (0.75 * d1 + 0.25 * d2)
        let cp_res = client
            .get_cluster_train_checkpoint(1, "127.0.0.1", Some(lan_addr.port()), None, true)
            .await;
        assert!(cp_res.ok, "checkpoint fetch failed: {}", cp_res.error);
        let cp = cp_res.data.unwrap();
        assert_eq!(cp.round, 1);
        assert_eq!(cp.total_sample_count, 400);
        assert_eq!(cp.contributor_node_ids.len(), 2);
        let cp_bytes = decode_base64(&cp.payload_base64).unwrap();
        assert_eq!(hex::encode(Sha256::digest(&cp_bytes)), cp.sha256);
        let cp_json: Value = serde_json::from_slice(&cp_bytes).unwrap();
        let lora_a = cp_json["tensors"]["lora_A"].as_array().unwrap();
        assert!((lora_a[0].as_f64().unwrap() - 2.0).abs() < 1e-6); // 0.75*1 + 0.25*5 = 2.0
        assert!((lora_a[1].as_f64().unwrap() - 3.0).abs() < 1e-6); // 0.75*2 + 0.25*6 = 3.0

        // Missing checkpoint round returns 404
        let cp_missing = client
            .get_cluster_train_checkpoint(99, "127.0.0.1", Some(lan_addr.port()), None, true)
            .await;
        assert!(!cp_missing.ok);
        assert_eq!(cp_missing.status_code, 404);

        // 5. Attach a live child process and verify /oflo/cluster/train/stop reaps it via ZeroZombieChildGuard!
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("powershell.exe");
            c.args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Start-Sleep -Seconds 30",
            ]);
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
        let child = ZeroZombieChildGuard::spawn(cmd).unwrap();
        let train_pid = child.pid();
        assert!(is_process_alive(train_pid));
        sup.attach_training_child(child).unwrap();

        let stop_res = client
            .post_cluster_train_stop("127.0.0.1", Some(lan_addr.port()), None, true)
            .await;
        assert!(stop_res.ok, "stop failed: {}", stop_res.error);
        assert!(!stop_res.data.unwrap().status.unwrap().active);
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(
            !is_process_alive(train_pid),
            "Training worker PID {train_pid} must be reaped by ZeroZombieChildGuard on stop!"
        );

        // 6. Client-side Tailscale IP rejection returns 403 before touching the network
        let ts_res = client
            .get_cluster_train_status("100.64.0.99", Some(lan_addr.port()), None, true)
            .await;
        assert!(!ts_res.ok);
        assert_eq!(ts_res.status_code, 403);

        // 7. Handler-level RFC1918 / wired 169.254.0.0/16 / Tailscale 403 / unauth 401 checks on /oflo/cluster/train/*
        let host_token = store.ensure_host_auth_token().unwrap();
        let empty_hdrs = HeaderMap::new();
        let mut valid_hdrs = HeaderMap::new();
        valid_hdrs.insert(
            "authorization",
            format!("Bearer {host_token}").parse().unwrap(),
        );
        let mut bad_hdrs = HeaderMap::new();
        bad_hdrs.insert("authorization", "Bearer wrong-token".parse().unwrap());

        let sup_wired = make_test_supervisor(&tmp, Some(true), false);
        let ts_addr = SocketAddr::new("100.64.0.1".parse().unwrap(), 51000);
        let pub_addr = SocketAddr::new("8.8.8.8".parse().unwrap(), 51001);
        let rfc_addr = SocketAddr::new("192.168.1.42".parse().unwrap(), 51002);
        let ll_addr = SocketAddr::new("169.254.42.9".parse().unwrap(), 51003);

        // Tailscale & public IP -> 403 even with valid Bearer token
        assert_eq!(
            handle_cluster_train_status(
                ConnectInfo(ts_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup_wired)),
            )
            .await
            .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            handle_cluster_train_plan(
                ConnectInfo(pub_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup_wired)),
                None,
            )
            .await
            .status(),
            StatusCode::FORBIDDEN
        );

        // RFC1918 without Bearer token or with wrong Bearer token -> 401 Unauthorized
        assert_eq!(
            handle_cluster_train_status(
                ConnectInfo(rfc_addr),
                empty_hdrs.clone(),
                State(Arc::clone(&sup_wired)),
            )
            .await
            .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            handle_cluster_train_stop(
                ConnectInfo(rfc_addr),
                bad_hdrs,
                State(Arc::clone(&sup_wired)),
            )
            .await
            .status(),
            StatusCode::UNAUTHORIZED
        );

        // RFC1918 and wired 169.254.0.0/16 with valid Bearer token -> 200 OK
        assert_eq!(
            handle_cluster_train_status(
                ConnectInfo(rfc_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup_wired)),
            )
            .await
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            handle_cluster_train_status(
                ConnectInfo(ll_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup_wired)),
            )
            .await
            .status(),
            StatusCode::OK
        );

        // 169.254.0.0/16 WITHOUT physical wired link-local NIC -> 403 Forbidden
        let sup_no_wired_ll = make_test_supervisor(&tmp, Some(false), false);
        assert_eq!(
            handle_cluster_train_status(
                ConnectInfo(ll_addr),
                valid_hdrs,
                State(sup_no_wired_ll),
            )
            .await
            .status(),
            StatusCode::FORBIDDEN
        );

        let _ = lan_tx.send(());
        let _ = lan_handle.await;
    }

    #[tokio::test]
    async fn host_contribution_endpoint_upsert_remove_ttl_pooled_metrics_and_security_boundaries() {
        use crate::lan_server::{start_lan_server, LanServerState};
        use crate::models::OfloRole;
        use crate::ollama::OllamaCatalogService;
        use crate::telemetry::TelemetryStore;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let host_token = store.ensure_host_auth_token().unwrap();

        let mut server_cfg = OfloConfig::default();
        server_cfg.role = OfloRole::Cluster;
        server_cfg.machine_name = "MAIN-SERVER".into();
        server_cfg.cluster.enabled = true;
        server_cfg.cluster.set_node_mode(ClusterMachineRole::Server);
        server_cfg
            .cluster
            .set_transport_mode(ClusterTransportMode::EthernetDirect);
        store.save(server_cfg, false).unwrap();

        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir.clone())));
        let mut lan_state_inner = LanServerState::new(
            Arc::new(TelemetryStore::new(&state_dir, None)),
            Arc::clone(&store),
            Arc::clone(&pairing),
            Arc::new(OllamaCatalogService::new(Arc::clone(&store))),
            Arc::clone(&sm),
        );
        // Set live Server PC GPU info
        *lan_state_inner.latest_gpu.lock().unwrap() = GpuInfo {
            available: true,
            name: "RTX 5080".into(),
            utilization_pct: 20,
            vram_used_mb: 4_096,
            vram_total_mb: 16_384,
            temp_c: 55.0,
        };
        // Set wired NIC override for cluster supervisor
        let mut sup_inner = ClusterSupervisorState::new(
            Arc::clone(&store),
            Arc::clone(&pairing),
            Arc::clone(&sm),
        );
        sup_inner.wired_link_local_nic_override = Some(true);
        {
            let mut local = sup_inner.local_profile.lock().unwrap();
            local.node_id = "server-main".into();
            local.host_name = "MAIN-SERVER".into();
            local.lan_ip = "192.168.1.10".into();
            local.is_coordinator = true;
            local.node_mode = ClusterMachineRole::Server;
            local.contribute_host_hardware = true;
            local.ram_total_mb = 65_536;
            local.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 5080".into(),
                vram_total_mb: 16_384,
                vram_free_mb: 12_288,
                mem_bw_gbps: 960.0,
                compute_tflops_fp16: 120.0,
                pcie_gen: 5,
                pcie_lanes: 16,
                bw_provenance: "measured".into(),
            }];
        }
        // Register an active cluster-only OfloNode peer + an opted-out Host peer
        sup_inner.register_peer(NodeHardwareProfile {
            node_id: "oflo-node-1".into(),
            host_name: "OFLO-NODE-1".into(),
            lan_ip: "192.168.1.30".into(),
            is_coordinator: false,
            node_mode: ClusterMachineRole::Host,
            contribute_host_hardware: true,
            link_class: LinkClass::WiredEthernet,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 4070".into(),
                vram_total_mb: 12_288,
                vram_free_mb: 10_240,
                ..GpuDeviceSpec::default()
            }],
            ram_total_mb: 32_768,
            online: true,
            ..NodeHardwareProfile::default()
        });
        sup_inner.register_peer(NodeHardwareProfile {
            node_id: "host-opted-out".into(),
            host_name: "OPTED-OUT-HOST".into(),
            lan_ip: "192.168.1.40".into(),
            is_coordinator: false,
            node_mode: ClusterMachineRole::Host,
            contribute_host_hardware: false,
            link_class: LinkClass::WiredEthernet,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 4060".into(),
                vram_total_mb: 8_192,
                vram_free_mb: 8_000,
                ..GpuDeviceSpec::default()
            }],
            ram_total_mb: 32_768,
            online: true,
            ..NodeHardwareProfile::default()
        });
        lan_state_inner.cluster_supervisor = Arc::new(sup_inner);
        let lan_state = Arc::new(lan_state_inner);
        let sup = Arc::clone(&lan_state.cluster_supervisor);

        // Start BOTH :11435 mounted LAN server AND :11438 cluster daemon
        let (lan_addr, lan_tx, lan_handle) = start_lan_server(Arc::clone(&lan_state), 0)
            .await
            .unwrap();
        let (daemon_addr, daemon_tx, daemon_handle) =
            start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();

        let client = OfloControlClient::new(Some(Arc::clone(&store)));

        // 1. Baseline: ONLY Server PC + active OfloNode PC appear (opted-out Host strictly excluded!)
        let status0 = client
            .get_cluster_status("127.0.0.1", Some(daemon_addr.port()), None, true)
            .await
            .data
            .unwrap();
        assert_eq!(status0.contributing_nodes.len(), 2);
        assert!(status0
            .contributing_nodes
            .iter()
            .any(|n| n.node_id == "server-main" && n.role == "server" && n.is_local_machine));
        assert!(status0
            .contributing_nodes
            .iter()
            .any(|n| n.node_id == "oflo-node-1" && n.role == "node" && !n.is_local_machine));
        assert!(status0
            .contributing_nodes
            .iter()
            .all(|n| n.node_id != "host-opted-out"));

        // 2. Host PC reports contributeHostHardware == true via mounted :11435 route
        let host_report_on = HostContributionReport {
            node_id: "host-workstation".into(),
            machine_name: "WORKSTATION-PC".into(),
            lan_ip: "192.168.1.25".into(),
            contribute_host_hardware: true,
            gpu_name: "RTX 5070 Ti".into(),
            vram_total_mb: 16_384,
            vram_used_mb: 2_048,
            ram_total_mb: 65_536,
            util_pct: 40.0,
        };
        let up_res = client
            .report_host_contribution(
                &host_report_on,
                Some("127.0.0.1"),
                Some(lan_addr.port()),
                Some(&host_token),
                Some(true),
            )
            .await;
        assert!(up_res.ok, "contribute ON failed: {}", up_res.error);
        let up_body = up_res.data.unwrap();
        assert!(up_body.ok);
        assert!(up_body.contributing);
        assert_eq!(up_body.contributing_nodes.len(), 3);
        assert!(up_body
            .contributing_nodes
            .iter()
            .any(|n| n.node_id == "host-workstation"
                && n.role == "host"
                && n.vram_total_mb == 16_384));

        // Repeat heartbeat updates in-place with ZERO double-counting!
        let mut host_report_update = host_report_on.clone();
        host_report_update.vram_used_mb = 3_072;
        let up_res2 = client
            .report_host_contribution(
                &host_report_update,
                Some("127.0.0.1"),
                Some(daemon_addr.port()),
                Some(&host_token),
                Some(true),
            )
            .await
            .data
            .unwrap();
        assert_eq!(up_res2.contributing_nodes.len(), 3);
        assert_eq!(
            up_res2
                .contributing_nodes
                .iter()
                .find(|n| n.node_id == "host-workstation")
                .unwrap()
                .vram_used_mb,
            3_072
        );

        // /stats on :11435 reflects pooled VRAM (16384 + 12288 + 16384 = 45056) & contributingNodes
        let http = reqwest::Client::new();
        let stats_val: Value = http
            .get(format!("http://127.0.0.1:{}/stats", lan_addr.port()))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stats_val["gpu"]["vramTotalMb"].as_i64(), Some(45_056));
        assert_eq!(
            stats_val["contributingNodes"].as_array().map(Vec::len),
            Some(3)
        );

        // /oflo/models and shared effective_vram_total_mb (used by /oflo/model & /oflo/slots) report exact pooled VRAM
        let loaded_server_cfg = store.load();
        assert_eq!(lan_state.effective_vram_total_mb(&loaded_server_cfg, true), 45_056);
        let models_res = client
            .get_models(Some("127.0.0.1"), Some(lan_addr.port()), Some(&host_token))
            .await;
        assert!(models_res.ok, "get_models failed: {}", models_res.error);
        assert_eq!(models_res.data.unwrap().gpu_vram_total_mb, 45_056);

        // 3. Host PC toggles contributeHostHardware == false -> IMMEDIATELY removed!
        let mut host_report_off = host_report_on.clone();
        host_report_off.contribute_host_hardware = false;
        let off_res = client
            .report_host_contribution(
                &host_report_off,
                Some("127.0.0.1"),
                Some(lan_addr.port()),
                Some(&host_token),
                Some(true),
            )
            .await;
        assert!(off_res.ok, "contribute OFF failed: {}", off_res.error);
        let off_body = off_res.data.unwrap();
        assert!(off_body.ok);
        assert!(!off_body.contributing);
        assert_eq!(off_body.contributing_nodes.len(), 2);
        assert!(off_body
            .contributing_nodes
            .iter()
            .all(|n| n.node_id != "host-workstation"));
        assert_eq!(lan_state.effective_vram_total_mb(&loaded_server_cfg, true), 28_672);

        // Verify /stats immediately reverted to Server + OfloNode ONLY (16384 + 12288 = 28672)
        let stats_after_off: Value = http
            .get(format!("http://127.0.0.1:{}/stats", lan_addr.port()))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stats_after_off["gpu"]["vramTotalMb"].as_i64(), Some(28_672));
        assert_eq!(
            stats_after_off["contributingNodes"].as_array().map(Vec::len),
            Some(2)
        );

        // 4. Deterministic 30s TTL expiry verification
        let t0 = Utc::now();
        sup.record_host_contribution_at(
            &host_report_on,
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 25)),
            t0,
        )
        .unwrap();
        let before_expiry =
            sup.build_contributing_nodes_with_local_gpu(None, t0 + ChronoDuration::seconds(29));
        assert!(before_expiry
            .iter()
            .any(|n| n.node_id == "host-workstation"));
        let after_expiry =
            sup.build_contributing_nodes_with_local_gpu(None, t0 + ChronoDuration::seconds(31));
        assert!(after_expiry
            .iter()
            .all(|n| n.node_id != "host-workstation"));

        // 5. Security boundary checks on handle_cluster_peer_contribute:
        //    Tailscale 100.64.0.1 -> 403, public 8.8.8.8 -> 403, unauth RFC1918 -> 401,
        //    RFC1918 + Bearer -> 200, wired 169.254/16 + Bearer -> 200, non-wired 169.254/16 -> 403
        let empty_hdrs = HeaderMap::new();
        let mut valid_hdrs = HeaderMap::new();
        valid_hdrs.insert(
            "authorization",
            format!("Bearer {host_token}").parse().unwrap(),
        );
        let ts_addr = SocketAddr::new("100.64.0.1".parse().unwrap(), 52000);
        let pub_addr = SocketAddr::new("8.8.8.8".parse().unwrap(), 52001);
        let rfc_addr = SocketAddr::new("192.168.1.25".parse().unwrap(), 52002);
        let ll_addr = SocketAddr::new("169.254.42.9".parse().unwrap(), 52003);

        assert_eq!(
            handle_cluster_peer_contribute(
                ConnectInfo(ts_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup)),
                Json(host_report_on.clone()),
            )
            .await
            .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            handle_cluster_peer_contribute(
                ConnectInfo(pub_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup)),
                Json(host_report_on.clone()),
            )
            .await
            .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            handle_cluster_peer_contribute(
                ConnectInfo(rfc_addr),
                empty_hdrs,
                State(Arc::clone(&sup)),
                Json(host_report_on.clone()),
            )
            .await
            .status(),
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(
            handle_cluster_peer_contribute(
                ConnectInfo(rfc_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup)),
                Json(host_report_on.clone()),
            )
            .await
            .status(),
            StatusCode::OK
        );

        let mut ll_report = host_report_on.clone();
        ll_report.lan_ip = "169.254.42.9".into();
        assert_eq!(
            handle_cluster_peer_contribute(
                ConnectInfo(ll_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup)),
                Json(ll_report.clone()),
            )
            .await
            .status(),
            StatusCode::OK
        );

        // Tailscale IP inside JSON body -> 403 Forbidden
        let mut bad_body = host_report_on.clone();
        bad_body.lan_ip = "100.64.5.5".into();
        assert_eq!(
            handle_cluster_peer_contribute(
                ConnectInfo(rfc_addr),
                valid_hdrs.clone(),
                State(Arc::clone(&sup)),
                Json(bad_body),
            )
            .await
            .status(),
            StatusCode::FORBIDDEN
        );

        // 169.254.0.0/16 WITHOUT physical wired link-local NIC -> 403 Forbidden
        let sup_no_ll = make_test_supervisor(&tmp, Some(false), false);
        assert_eq!(
            handle_cluster_peer_contribute(
                ConnectInfo(ll_addr),
                valid_hdrs,
                State(sup_no_ll),
                Json(ll_report),
            )
            .await
            .status(),
            StatusCode::FORBIDDEN
        );

        // Client-side Tailscale rejection returns 403 before touching network
        let ts_client_res = client
            .report_host_contribution(
                &host_report_on,
                Some("100.64.0.9"),
                Some(lan_addr.port()),
                Some(&host_token),
                Some(true),
            )
            .await;
        assert!(!ts_client_res.ok);
        assert_eq!(ts_client_res.status_code, 403);

        let _ = daemon_tx.send(());
        let _ = daemon_handle.await;
        let _ = lan_tx.send(());
        let _ = lan_handle.await;
    }

    #[test]
    fn mismatched_peer_node_id_vs_host_report_deduplicates_with_zero_double_counting_and_nonlocal_single_node_gpu()
    {
        use crate::models::OfloRole;

        let tmp = TempDir::new().unwrap();
        let sup = make_test_supervisor(&tmp, Some(true), false);

        // Configure Server PC
        {
            let mut cfg = sup.config_store.load();
            cfg.role = OfloRole::Cluster;
            cfg.machine_name = "MAIN-SERVER".into();
            cfg.cluster.enabled = true;
            cfg.cluster.set_node_mode(ClusterMachineRole::Server);
            sup.config_store.save(cfg, false).unwrap();

            let mut local = sup.local_profile.lock().unwrap();
            local.node_id = "server-main".into();
            local.host_name = "MAIN-SERVER".into();
            local.lan_ip = "192.168.1.10".into();
            local.is_coordinator = true;
            local.node_mode = ClusterMachineRole::Server;
            local.contribute_host_hardware = true;
            local.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 5080".into(),
                vram_total_mb: 16_384,
                vram_free_mb: 12_288,
                ..GpuDeviceSpec::default()
            }];
        }

        // Register paired Host PC in `self.peers` under `node_id = "pc-workstation"`
        sup.register_peer(NodeHardwareProfile {
            node_id: "pc-workstation".into(),
            host_name: "WORKSTATION".into(),
            lan_ip: "192.168.1.25".into(),
            is_coordinator: false,
            node_mode: ClusterMachineRole::Host,
            contribute_host_hardware: false,
            link_class: LinkClass::WiredEthernet,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 5070 Ti".into(),
                vram_total_mb: 16_384,
                vram_free_mb: 14_336,
                ..GpuDeviceSpec::default()
            }],
            ram_total_mb: 65_536,
            online: true,
            ..NodeHardwareProfile::default()
        });

        let t0 = Utc::now();
        let server_gpu = GpuInfo {
            available: true,
            name: "RTX 5080".into(),
            utilization_pct: 10,
            vram_used_mb: 4_096,
            vram_total_mb: 16_384,
            temp_c: 52.0,
        };

        // C# StatsPoller posts contribute=true with a DIFFERENT nodeId ("host-workstation") but matching IP & machineName
        let report_on = HostContributionReport {
            node_id: "host-workstation".into(),
            machine_name: "WORKSTATION".into(),
            lan_ip: "192.168.1.25".into(),
            contribute_host_hardware: true,
            gpu_name: "RTX 5070 Ti".into(),
            vram_total_mb: 16_384,
            vram_used_mb: 2_048,
            ram_total_mb: 65_536,
            util_pct: 30.0,
        };
        sup.record_host_contribution_at(
            &report_on,
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 25)),
            t0,
        )
        .unwrap();

        let (pooled_on, nodes_on) = sup.build_pooled_gpu_summary(&server_gpu, t0);
        // Strictly 2 nodes (Server + Workstation ONCE), ZERO double-counting!
        assert_eq!(nodes_on.len(), 2, "Expected 2 unique nodes, got {nodes_on:?}");
        assert_eq!(pooled_on.vram_total_mb, 32_768);
        assert_eq!(pooled_on.vram_used_mb, 6_144);
        assert!(pooled_on.name.starts_with("2 GPUs pooled"));

        // Toggling OFF with mismatched nodeId immediately removes BOTH host_contributions AND peer flag
        let mut report_off = report_on.clone();
        report_off.contribute_host_hardware = false;
        sup.record_host_contribution_at(
            &report_off,
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 25)),
            t0 + ChronoDuration::seconds(1),
        )
        .unwrap();
        let (pooled_off, nodes_off) =
            sup.build_pooled_gpu_summary(&server_gpu, t0 + ChronoDuration::seconds(1));
        assert_eq!(nodes_off.len(), 1);
        assert_eq!(nodes_off[0].node_id, "server-main");
        assert_eq!(pooled_off.vram_total_mb, 16_384);
        assert_eq!(pooled_off.name, "RTX 5080");

        // Verify single-node non-local branch in build_pooled_gpu_summary never returns local_gpu
        let tmp_host = TempDir::new().unwrap();
        let sup_host = make_test_supervisor(&tmp_host, Some(true), false);
        {
            let mut cfg = sup_host.config_store.load();
            cfg.role = OfloRole::Cluster;
            cfg.machine_name = "OPTED-OUT-HOST".into();
            cfg.cluster.enabled = true;
            cfg.cluster.set_node_mode(ClusterMachineRole::Host);
            cfg.cluster.contribute_host_hardware = false;
            sup_host.config_store.save(cfg, false).unwrap();

            let mut local = sup_host.local_profile.lock().unwrap();
            local.node_id = "host-local".into();
            local.host_name = "OPTED-OUT-HOST".into();
            local.lan_ip = "192.168.1.25".into();
            local.is_coordinator = false;
            local.node_mode = ClusterMachineRole::Host;
            local.contribute_host_hardware = false;
        }
        sup_host.register_peer(NodeHardwareProfile {
            node_id: "server-remote".into(),
            host_name: "REMOTE-SERVER".into(),
            lan_ip: "192.168.1.10".into(),
            is_coordinator: true,
            node_mode: ClusterMachineRole::Server,
            contribute_host_hardware: true,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 5090".into(),
                vram_total_mb: 32_768,
                vram_free_mb: 28_000,
                ..GpuDeviceSpec::default()
            }],
            online: true,
            ..NodeHardwareProfile::default()
        });
        let local_host_gpu = GpuInfo {
            available: true,
            name: "RTX 4060".into(),
            utilization_pct: 80,
            vram_used_mb: 4_000,
            vram_total_mb: 8_192,
            temp_c: 70.0,
        };
        let (remote_only_gpu, remote_only_nodes) =
            sup_host.build_pooled_gpu_summary(&local_host_gpu, t0);
        assert_eq!(remote_only_nodes.len(), 1);
        assert!(!remote_only_nodes[0].is_local_machine);
        assert_eq!(remote_only_gpu.name, "RTX 5090");
        assert_eq!(remote_only_gpu.vram_total_mb, 32_768);
    }

    #[tokio::test]
    async fn unified_control_plane_routes_heartbeat_range_relay_and_train_barrier() {
        let tmp = TempDir::new().unwrap();
        let sup = make_test_supervisor(&tmp, Some(true), false);
        *sup.router_push_url.lock().unwrap() = String::new();

        // Prepare a training bundle & a registered model file
        let staging = tmp.path().join("staging");
        fs::create_dir_all(&staging).unwrap();
        fs::write(staging.join("train_lora.py"), b"print('train')").unwrap();
        let bundle = sup.register_training_bundle_dir(&staging).unwrap();
        assert_eq!(bundle.file_count, 1);

        let model_blob = tmp.path().join("demo.gguf");
        let model_bytes: Vec<u8> = (0..131_072).map(|i| (i % 251) as u8).collect();
        fs::write(&model_blob, &model_bytes).unwrap();
        let manifest = sup
            .model_relay
            .register_model_paths(
                "demo:q4",
                Some("demo-digest"),
                "gguf",
                &[("demo.gguf".into(), model_blob)],
            )
            .unwrap();
        assert_eq!(manifest.files.len(), 1);

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // 1) POST /oflo/cluster/config (loopback) + /oflo/cluster/worker/phase
        let cfg_resp = client
            .post(format!("{base}/oflo/cluster/config"))
            .json(&json!({ "leaseTtlSec": 10, "modelCacheCapGb": 80, "contributeHostHardware": true }))
            .send()
            .await
            .unwrap();
        assert_eq!(cfg_resp.status(), StatusCode::OK);

        let phase_resp = client
            .post(format!("{base}/oflo/cluster/worker/phase"))
            .json(&json!({ "phase": "ready" }))
            .send()
            .await
            .unwrap();
        assert_eq!(phase_resp.status(), StatusCode::OK);

        // 2) POST /oflo/cluster/heartbeat + stale epoch 409 fencing
        let hb_resp = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({
                "leaseTtlSec": 10,
                "capability": {
                    "nodeId": "host-1",
                    "hostName": "HOST-1",
                    "role": "host",
                    "contributeHardware": true,
                    "online": true,
                    "vramTotalMb": 16303,
                    "vramFreeMb": 15600,
                    "ramTotalMb": 65536,
                    "ramFreeMb": 48000,
                    "linkClass": "ethernetDirect",
                    "preferredIp": "192.168.137.2",
                    "trainingVenvReady": true,
                    "unslothAvailable": true,
                    "llamaCppReady": true,
                    "workerPhase": "ready"
                }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(hb_resp.status(), StatusCode::OK);

        sup.lease_registry.advance_epoch();
        let stale_resp = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({
                "clusterEpoch": 1,
                "capability": { "nodeId": "host-1", "contributeHardware": true, "online": true }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(stale_resp.status(), StatusCode::CONFLICT);

        // 3) GET /oflo/cluster/status exposes leases, inferencePoolMode, clusterErrors
        let status_json: Value = client
            .get(format!("{base}/oflo/cluster/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(status_json.get("leases").and_then(Value::as_array).is_some_and(|a| !a.is_empty()));
        assert!(status_json.get("inferencePoolMode").is_some());
        assert!(status_json.get("clusterErrors").is_some());

        // 4) Streaming HTTP Range (206 Partial Content) + X-Oflo-Sha256 on model file & bundle archive
        let range_resp = client
            .get(format!("{base}/oflo/cluster/models/demo-digest/files/0"))
            .header(header::RANGE, "bytes=1024-2047")
            .send()
            .await
            .unwrap();
        assert_eq!(range_resp.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            range_resp.headers().get("X-Oflo-Sha256").and_then(|v| v.to_str().ok()),
            Some(manifest.files[0].sha256.as_str())
        );
        let slice = range_resp.bytes().await.unwrap();
        assert_eq!(slice.as_ref(), &model_bytes[1024..2048]);

        let bm_resp = client
            .get(format!("{base}/oflo/cluster/training-bundle/manifest"))
            .send()
            .await
            .unwrap();
        assert_eq!(bm_resp.status(), StatusCode::OK);

        // 5) Training rounds begin -> shard -> delta -> barrier -> checkpoint -> workunits
        let begin_resp: Value = client
            .post(format!("{base}/oflo/cluster/train/rounds/begin"))
            .json(&json!({
                "sessionId": "s1",
                "round": 1,
                "totalSamples": 100,
                "model": {
                    "modelTag": "demo:q4",
                    "paramCountB": 7.0,
                    "activeParamCountB": 7.0,
                    "numLayers": 28,
                    "hiddenSize": 3584,
                    "intermediateSize": 18944,
                    "numExperts": 1,
                    "activeExperts": 1,
                    "vocabSize": 151936,
                    "quantBits": 4.0,
                    "ggufSizeMb": 4300
                },
                "tier3Workunits": [{ "id": "t3-1", "taskKind": "blind_audit", "payload": {"k": 1} }]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(begin_resp["ok"], true);

        let shard_resp = client
            .get(format!("{base}/oflo/cluster/train/rounds/1/shard/host-1"))
            .send()
            .await
            .unwrap();
        assert_eq!(shard_resp.status(), StatusCode::OK);

        let wu_claim: Value = client
            .post(format!("{base}/oflo/cluster/train/workunits/claim"))
            .json(&json!({ "nodeId": "host-1" }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(wu_claim["workUnit"]["id"], "t3-1");

        let wu_done = client
            .post(format!("{base}/oflo/cluster/train/workunits/t3-1/complete"))
            .json(&json!({ "nodeId": "host-1", "result": { "score": 0.99 } }))
            .send()
            .await
            .unwrap();
        assert_eq!(wu_done.status(), StatusCode::OK);

        // Release host-1 -> barrier unblocks cleanly for solo coordinator!
        let rel_resp = client
            .post(format!("{base}/oflo/cluster/lease/release"))
            .json(&json!({ "nodeId": "host-1", "reason": "toggle_off" }))
            .send()
            .await
            .unwrap();
        assert_eq!(rel_resp.status(), StatusCode::OK);

        let wake_resp = client
            .post(format!("{base}/oflo/cluster/worker/wake"))
            .json(&json!({ "reason": "test_wake" }))
            .send()
            .await
            .unwrap();
        assert_eq!(wake_resp.status(), StatusCode::OK);

        let _ = tx.send(());
        let _ = handle.await;
    }
}
