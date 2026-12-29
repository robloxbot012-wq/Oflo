use crate::cluster::compute_planner::{
    plan_cluster_training_shards, plan_inference_pool_with_options, InferencePoolOptions,
    InferencePoolPlan, ModelArchitectureSpec, TrainingRoundPlan,
};
use crate::cluster::container_train::{
    detect_local_hardware, discover_ranked_physical_nics, drain_local_inference_processes,
    generate_cluster_token_hex, normalize_container_parallelism, normalize_trainer_backend,
    normalize_workload, parallelism_mode_to_container_arg, probe_docker_runtime,
    resolve_effective_hf_cache_dir, resolve_native_python_exe, resolve_training_cluster_dir,
    ContainerLaunchRequest, ContainerLaunchRole, ContainerNodeTelemetryDto,
    ContainerTelemetrySnapshot, ContainerTrainLaunchConfig, ContainerTrainOrchestrator,
    ContainerTrainState, LiveInferenceDrainHooks, TerminalCleanupCallback, WorkerDrainTarget,
    WorkerRewakeCallback, DEFAULT_CONTROL_PORT, DEFAULT_TELEMETRY_PORT, DEFAULT_TENSOR_PORT,
};
use crate::strata::{
    find_moe_preset as find_preset, preset_qwen3_30b_a3b_iq4_xs, rebalance_after_node_drop,
    solve_placement, RooflineParams,
};
use crate::cluster::inference_orchestrator::{
    InferenceOrchestratorActor, InferenceOrchestratorHandle, LiveOrchestratorHooks, ReconcileInput,
    TransitionReason,
};
use crate::cluster::lease::{clamp_lease_ttl_sec, send_worker_wake, ClusterLeaseRegistry};
use crate::cluster::model_relay::{
    discover_local_training_gguf_shards, stream_file_response, ModelRelayStore,
};
use crate::cluster::models::{
    BoundListenerMeta, ClusterConfigPatchRequest, ClusterErrorEntry, ClusterLeaseRecord,
    ClusterMachineRole, ClusterNetworkLinkMode, ClusterNodeCapability, ClusterNodeRole,
    ClusterPeerOverride, ClusterTrainCheckpointResponse, ClusterTrainDeltaUploadRequest,
    ClusterTrainDeltaUploadResponse, ClusterTrainParticipant, ClusterTrainingActionResponse,
    ClusterTrainingPlan, ClusterTrainingPlanRequest, ClusterTrainingStatusSnapshot,
    ClusterTransportMode, ConnectionErrorKind, ContributingGpuNode, DriveSelectionResult,
    GpuDeviceSpec, HeartbeatRequest, HostContributionReport, HostContributionResponse,
    InferencePoolMode, InferenceRole, LeaseReleaseRequest, LinkClass, MoEModelProfile,
    NetcodeTelemetry, NodeActivitySummary, NodeHardwareProfile, PeerConnectionState,
    PipelineInferenceStage, PlacementPlan, RouterBackendsPushPayload, SessionPhase,
    StorageDriveProfile, SyncCoupling, TrainingTier, WireLinkClass, WorkUnitSpec, WorkerPhase,
    WorkerPhaseUpdateRequest, WorkerWakeRequest, DEFAULT_CLUSTER_DAEMON_PORT,
    DEFAULT_HELPER_DRAFT_PORT, DEFAULT_RPC_GUARD_PORT, DEFAULT_SLOT_GUARD_PORT,
};
use crate::cluster::profiler::{
    build_local_node_capability, probe_local_node_hardware, probe_ram_profile, GOODPUT_PROBE_BYTES,
};
use crate::cluster::rpc_guard::RpcGuardHandle;
use crate::cluster::staging::{
    discover_local_llama_engine_dirs, is_valid_sha256_hex, ArtifactRelayStore,
    PINNED_LLAMA_BUILD_REV,
};
use crate::cluster::models::WorkerLease;
use crate::cluster::train_coordinator::{
    AsyncCommitTelemetry, BeginRoundRequest, DemoteNodeRequest, RoundDeltaError,
    RoundDeltaMetadata, RoundDeltaSubmission, TrainRoundCoordinator, WorkUnitClaimRequest,
    WorkUnitCompleteError, WorkUnitCompleteRequest, WorkUnitEnqueueRequest,
};
use crate::cluster::worker_agent::WorkerControlHandle;
use crate::config::OfloConfigStore;
use crate::control_client::OfloControlClient;
use crate::engine::{resolve_llama_server_exe, resolve_rpc_server_exe};
use crate::gguf;
use crate::lan_pairing::{constant_time_eq, LanPairingManager};
use crate::lan_policy;
use crate::lan_server::{is_process_alive, TrainingLockState};
use crate::models::{GpuInfo, OfloConfig, ServerModeActionKind};
use crate::server_mode::ServerModeController;
use axum::body::Body;
use axum::extract::{ConnectInfo, Extension, Path as AxumPath, Query, State};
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

const DEFAULT_CLUSTER_BODY_LIMIT_BYTES: usize = 512 * 1024 * 1024;
const MAX_CLUSTER_DELTA_BYTES: usize = 1024 * 1024 * 1024;
const MAX_NODE_UPDATE_PUSH_BYTES: usize = 350 * 1024 * 1024;
pub const HOST_CONTRIBUTION_TTL_SECS: i64 = 30;
pub const CLUSTER_TRAINING_STALE_TIMEOUT_SECS: i64 = 20 * 60;

// ============================================================================
// Pure-Rust RFC 4648 Base64 Codec (Zero Extra Crate Dependencies)
// ============================================================================

#[allow(dead_code)]
const B64_ENCODE_TABLE: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

#[allow(dead_code)]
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
    if !filtered.len().is_multiple_of(4) {
        return Err("Base64 length must be a multiple of 4.".to_string());
    }
    let mut out = Vec::with_capacity((filtered.len() / 4) * 3);
    for (idx, chunk) in filtered.as_chunks::<4>().0.iter().enumerate() {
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

#[allow(dead_code)]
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
#[allow(dead_code)]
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
    exit_status: Option<std::process::ExitStatus>,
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
                            exit_status: None,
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
                exit_status: None,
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
            Ok(Self {
                child,
                pid,
                exit_status: None,
            })
        }
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn try_exit_status(&mut self) -> Option<std::process::ExitStatus> {
        if let Some(st) = self.exit_status {
            return Some(st);
        }
        if let Ok(Some(st)) = self.child.try_wait() {
            self.exit_status = Some(st);
            return Some(st);
        }
        None
    }

    pub fn try_exit_code(&mut self) -> Option<Option<i32>> {
        self.try_exit_status().map(|st| st.code())
    }

    pub fn is_alive(&mut self) -> bool {
        if self.exit_status.is_some() {
            return false;
        }
        match self.child.try_wait() {
            Ok(Some(st)) => {
                self.exit_status = Some(st);
                false
            }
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_ttl_sec: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_coupling: Option<SyncCoupling>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_staleness_tau: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinator_route_ip: Option<String>,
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_coordinator_endpoints: Vec<BoundListenerMeta>,
    pub peers: Vec<ClusterPeerSummary>,
    #[serde(default)]
    pub contributing_nodes: Vec<ContributingGpuNode>,
    #[serde(default)]
    pub configured_pending_nodes: Vec<ContributingGpuNode>,
    #[serde(default)]
    pub combined_vram_mb: u64,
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
    pub force_pipeline_pool: bool,
    #[serde(default)]
    pub orchestrator_phase: String,
    #[serde(default)]
    pub device_order: Vec<String>,
    #[serde(default)]
    pub tensor_split: Vec<f64>,
    #[serde(default)]
    pub pipeline_stages: Vec<PipelineInferenceStage>,
    #[serde(default)]
    pub node_activities: Vec<NodeActivitySummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_accept_rate: Option<f64>,
    #[serde(default)]
    pub cluster_errors: Vec<ClusterErrorEntry>,
    #[serde(default)]
    pub local_worker_phase: WorkerPhase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_worker_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_worker_work_unit: Option<WorkUnitSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_worker_throughput: Option<f64>,
    #[serde(default)]
    pub connection_state: PeerConnectionState,
    #[serde(default)]
    pub connection_error_kind: ConnectionErrorKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_ack_utc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_coordinator_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_coordinator_endpoints: Vec<String>,
    #[serde(default)]
    pub consecutive_heartbeat_failures: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_self_heal_action: Option<String>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_coupling: Option<SyncCoupling>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_replica: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_ttl_sec: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_staleness_tau: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_compression_ratio: Option<f64>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_phase: Option<WorkerPhase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coordinator_route_ip: Option<String>,
    #[serde(default)]
    pub lease_ttl_sec: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_coupling: Option<SyncCoupling>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub async_replica: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_staleness_tau: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_compression_ratio: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monotonic_speedup_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goodput_mbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_rerouted_reason: Option<String>,
    #[serde(default)]
    pub connection_state: PeerConnectionState,
    #[serde(default)]
    pub connection_error_kind: ConnectionErrorKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_ack_utc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_coordinator_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_coordinator_endpoints: Vec<String>,
    #[serde(default)]
    pub consecutive_heartbeat_failures: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_self_heal_action: Option<String>,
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

#[allow(dead_code)]
struct StoredRoundDelta {
    sample_count: u64,
    file_path: PathBuf,
}

#[allow(dead_code)]
struct StoredRoundCheckpoint {
    round: u32,
    sha256: String,
    file_path: PathBuf,
    byte_length: usize,
    contributor_node_ids: Vec<String>,
    total_sample_count: u64,
}

#[derive(Default)]
struct ActiveClusterTrainingRuntime {
    status: ClusterTrainingStatusSnapshot,
    active_plan: Option<ClusterTrainingPlan>,
    round_deltas: BTreeMap<u32, BTreeMap<String, StoredRoundDelta>>,
    round_checkpoints: BTreeMap<u32, StoredRoundCheckpoint>,
    worker_child: Option<ZeroZombieChildGuard>,
}

fn is_non_loopback_ip_str(ip: &str) -> bool {
    let trimmed = ip.trim();
    !trimmed.is_empty()
        && trimmed
            .parse::<IpAddr>()
            .ok()
            .is_some_and(|a| !lan_policy::is_loopback(a))
}

fn canonical_machine_slug(node_id: &str, host_name: &str) -> String {
    let raw = if !host_name.trim().is_empty() {
        host_name.trim().to_ascii_lowercase()
    } else {
        let lower = node_id.trim().to_ascii_lowercase();
        lower
            .strip_prefix("node-")
            .or_else(|| lower.strip_prefix("host-"))
            .unwrap_or(&lower)
            .to_string()
    };
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect()
}

fn dir_has_any_engine_exe(dir: &Path, exe_names: &[&str]) -> bool {
    for candidate_dir in [dir.to_path_buf(), dir.join("bin"), dir.join("llama.cpp")] {
        if exe_names.iter().any(|name| candidate_dir.join(name).is_file()) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone)]
struct ReportedHostContribution {
    node: ContributingGpuNode,
    lan_ip: String,
    expires_at_utc: DateTime<Utc>,
}

/// Callback invoked by `handle_node_join` when `OfloNode` pairs via GUI with no running `WorkerAgent`.
pub type WorkerSpawnFactory =
    Arc<dyn Fn(String, String) -> Option<WorkerControlHandle> + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthScope {
    CoordinatorIngress,
    WorkerWake,
}

use axum::serve::ListenerExt;

pub struct ClusterSupervisorState {
    pub node_id: String,
    pub config_store: Arc<OfloConfigStore>,
    pub pairing: Arc<LanPairingManager>,
    pub server_mode: Arc<ServerModeController>,
    pub artifact_relay: ArtifactRelayStore,
    pub lease_registry: Arc<ClusterLeaseRegistry>,
    pub model_relay: Arc<ModelRelayStore>,
    pub train_coordinator: Arc<TrainRoundCoordinator>,
    pub container_orchestrator: Arc<ContainerTrainOrchestrator>,
    pub worker_wake_notify: Arc<Notify>,
    pub network_refresh_notify: Arc<Notify>,
    worker_control: Mutex<Option<WorkerControlHandle>>,
    worker_spawn_factory: Mutex<Option<WorkerSpawnFactory>>,
    pub local_worker_phase: Mutex<(WorkerPhase, Option<String>, Option<f64>)>,
    pub local_worker_work_unit: Mutex<Option<WorkUnitSpec>>,
    pub local_worker_throughput: Mutex<Option<f64>>,
    pub inference_pool_mode: Mutex<InferencePoolMode>,
    pub inference_orchestrator: Mutex<Option<InferenceOrchestratorHandle>>,
    pub last_node_activities: Mutex<Vec<NodeActivitySummary>>,
    pub last_pipeline_stages: Mutex<Vec<PipelineInferenceStage>>,
    pub last_device_order: Mutex<Vec<String>>,
    pub last_tensor_split: Mutex<Vec<f64>>,
    pub router_push_url: Mutex<String>,
    router_push_gen: std::sync::atomic::AtomicU64,
    router_push_last_sent_gen: std::sync::atomic::AtomicU64,
    router_push_pending: Mutex<Option<(u64, RouterBackendsPushPayload)>>,
    router_push_lock: tokio::sync::Mutex<()>,
    pub desired_model_digest: Mutex<Option<String>>,
    pub desired_model_tag: Mutex<Option<String>>,
    pub training_capable: bool,
    pub bound_port: Mutex<u16>,
    pub bound_endpoints: Mutex<Vec<BoundListenerMeta>>,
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
    /// Injectable override for deterministic unit tests (isolating planner tests from host GPU load).
    pub local_capability_override: Mutex<Option<ClusterNodeCapability>>,
    /// Guard preventing concurrent remote OfloNode self-updates on `:11438`.
    pub node_update_in_progress: std::sync::atomic::AtomicBool,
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
            container_orchestrator: Arc::new(ContainerTrainOrchestrator::default()),
            worker_wake_notify: Arc::new(Notify::new()),
            network_refresh_notify: Arc::new(Notify::new()),
            worker_control: Mutex::new(None),
            worker_spawn_factory: Mutex::new(None),
            local_worker_phase: Mutex::new((WorkerPhase::Idle, None, None)),
            local_worker_work_unit: Mutex::new(None),
            local_worker_throughput: Mutex::new(None),
            inference_pool_mode: Mutex::new(InferencePoolMode::Solo),
            inference_orchestrator: Mutex::new(None),
            last_node_activities: Mutex::new(Vec::new()),
            last_pipeline_stages: Mutex::new(Vec::new()),
            last_device_order: Mutex::new(Vec::new()),
            last_tensor_split: Mutex::new(Vec::new()),
            router_push_url: Mutex::new(
                "http://127.0.0.1:11434/internal/cluster/backends".to_string(),
            ),
            router_push_gen: std::sync::atomic::AtomicU64::new(0),
            router_push_last_sent_gen: std::sync::atomic::AtomicU64::new(0),
            router_push_pending: Mutex::new(None),
            router_push_lock: tokio::sync::Mutex::new(()),
            desired_model_digest: Mutex::new(desired_digest),
            desired_model_tag: Mutex::new(desired_tag),
            training_capable: true,
            bound_port: Mutex::new(DEFAULT_CLUSTER_DAEMON_PORT),
            bound_endpoints: Mutex::new(Vec::new()),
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
            local_capability_override: Mutex::new(None),
            node_update_in_progress: std::sync::atomic::AtomicBool::new(false),
        }
    }

    pub fn attach_worker_control(&self, handle: WorkerControlHandle) {
        *self.worker_control.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
    }

    pub fn clear_worker_control(&self) {
        *self.worker_control.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Arms live containerized training execution (enabling live multi-PC inference drain +
    /// container/native launch when `/oflo/cluster/train/start` or `/train/start` is invoked).
    pub fn enable_live_container_training(self: &Arc<Self>, enabled: bool) {
        self.container_orchestrator.set_live_launch_enabled(enabled);
        if enabled {
            let st_restore = Arc::clone(self);
            let on_restore: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                let hot_st = Arc::clone(&st_restore);
                if let Ok(rt) = tokio::runtime::Handle::try_current() {
                    rt.spawn(async move {
                        let maybe_lora = hot_st
                            .container_orchestrator
                            .snapshot()
                            .exported_gguf_lora_path;
                        if let Some(ref p) = maybe_lora {
                            let lp = Path::new(p);
                            if lp.is_file() {
                                let _ = hot_st.apply_verified_lora_and_reload(lp).await;
                            }
                        }
                        hot_st.notify_orchestrator_training_ended();
                        let _ = hot_st.push_inference_pool_to_router().await;
                    });
                } else {
                    st_restore.notify_orchestrator_training_ended();
                }
            });
            self.container_orchestrator
                .set_drain_hooks(Arc::new(LiveInferenceDrainHooks::new(
                    self.node_id.clone(),
                    Some(on_restore),
                )));
        }
    }

    pub fn is_container_training_active(&self) -> bool {
        self.container_orchestrator.is_active()
    }

    pub fn set_worker_spawn_factory(&self, factory: WorkerSpawnFactory) {
        *self
            .worker_spawn_factory
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(factory);
    }

    pub fn has_worker_control(&self) -> bool {
        self.worker_control
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Re-enumerates live OS cluster NICs and refreshes `local_profile` (`lan_ip`, `link_class`,
    /// `link_speed_mbps`) so status snapshots never advertise stale IPs after Ethernet/Wi-Fi hotplug.
    pub fn refresh_local_network_profile(&self) {
        let cfg = self.config_store.load();
        let ifaces = lan_policy::get_local_cluster_interfaces(
            cfg.cluster.transport_mode,
            cfg.cluster.preferred_nic_name.as_deref(),
        );
        if let Some(best) = ifaces.first() {
            let mut lp = self.local_profile.lock().unwrap_or_else(|e| e.into_inner());
            lp.lan_ip = best.iface.address.to_string();
            lp.link_class = best.iface.link_class;
            lp.link_speed_mbps = best.iface.link_speed_mbps;
        }
    }

    /// Returns all currently bound non-loopback Coordinator URLs (`http://<ip>:<port>`) sorted
    /// fastest-first (Direct Ethernet > Switch Ethernet > Wi-Fi) for multi-NIC heartbeat advertisement.
    pub fn collect_advertised_coordinator_endpoints(&self, allow_link_local: bool) -> Vec<String> {
        let mut metas = self
            .bound_endpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        metas.retain(|m| {
            !lan_policy::is_loopback(m.local_ip)
                && (allow_link_local || !lan_policy::is_rfc3927_link_local(m.local_ip))
        });
        metas.sort_by(|a, b| {
            let rank = |m: &BoundListenerMeta| -> (u8, u8) {
                let tier = match m.wire_link_class {
                    WireLinkClass::EthernetDirect => 4,
                    WireLinkClass::EthernetSwitch => 3,
                    WireLinkClass::LanWifi => 1,
                };
                let lc = m.link_class.priority_rank();
                (tier, lc)
            };
            rank(b)
                .cmp(&rank(a))
                .then_with(|| a.local_ip.to_string().cmp(&b.local_ip.to_string()))
        });
        let mut out = Vec::with_capacity(metas.len());
        for m in metas {
            let url = format!("http://{}:{}", m.local_ip, m.port);
            if !out.iter().any(|u: &String| u.eq_ignore_ascii_case(&url)) {
                out.push(url);
            }
        }
        out
    }

    /// Retargets an active `WorkerAgent` or lazily spawns one via `worker_spawn_factory`
    /// with the full ordered multi-NIC endpoint list (`primary` + `backups`), fresh token,
    /// and transport mode so Ethernet/Wi-Fi failover is active immediately without restarts.
    pub fn retarget_or_spawn_worker_endpoints(
        &self,
        primary_ip_or_url: &str,
        extra_ips_or_urls: &[String],
        auth_token: &str,
        transport_mode: Option<ClusterTransportMode>,
    ) -> bool {
        let default_port = *self.bound_port.lock().unwrap_or_else(|e| e.into_inner());
        let target_port = if default_port > 0 {
            default_port
        } else {
            DEFAULT_CLUSTER_DAEMON_PORT
        };
        let to_url = |raw: &str| -> Option<String> {
            let trimmed = raw.trim().trim_end_matches('/');
            if trimmed.is_empty() {
                return None;
            }
            if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
                Some(trimmed.to_string())
            } else {
                Some(format!("http://{trimmed}:{target_port}"))
            }
        };

        let Some(primary_url) = to_url(primary_ip_or_url) else {
            return false;
        };
        let mut backups = Vec::new();
        for raw in extra_ips_or_urls {
            if let Some(u) = to_url(raw) {
                if !u.eq_ignore_ascii_case(&primary_url)
                    && !backups.iter().any(|b: &String| b.eq_ignore_ascii_case(&u))
                {
                    backups.push(u);
                }
            }
        }

        let existing_wc = self
            .worker_control
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(wc) = existing_wc {
            wc.retarget_coordinator_endpoints(
                primary_url,
                backups,
                auth_token.to_string(),
                transport_mode,
            );
            return true;
        }
        let factory_opt = self
            .worker_spawn_factory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(factory) = factory_opt {
            if let Some(wc) = factory(primary_url.clone(), auth_token.to_string()) {
                if !backups.is_empty() || transport_mode.is_some() {
                    wc.retarget_coordinator_endpoints(
                        primary_url,
                        backups,
                        auth_token.to_string(),
                        transport_mode,
                    );
                }
                self.attach_worker_control(wc);
                return true;
            }
        }
        false
    }

    pub fn set_local_worker_snapshot(
        &self,
        phase: WorkerPhase,
        error: Option<String>,
        progress_pct: Option<f64>,
        throughput_metric: Option<f64>,
        work_unit: Option<WorkUnitSpec>,
    ) {
        *self
            .local_worker_phase
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = (phase, error.clone(), progress_pct);
        *self
            .local_worker_throughput
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = throughput_metric;
        *self
            .local_worker_work_unit
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = work_unit;
        if let Some(ref err_msg) = error {
            self.lease_registry.record_error(
                &self.node_id,
                "worker_phase_error",
                err_msg,
                Utc::now(),
            );
        } else {
            self.lease_registry.clear_node_errors(&self.node_id);
        }
    }

    /// Asynchronously sends `POST /oflo/cluster/worker/wake` (2s timeout, Bearer auth) to active
    /// remote peers so they pick up newly assigned training/standby directives within `<200ms`.
    pub fn wake_remote_workers(
        self: &Arc<Self>,
        target_node_ids: Option<&[String]>,
        reason: String,
    ) {
        self.worker_wake_notify.notify_waiters();
        let now = Utc::now();
        let epoch = self.lease_registry.current_epoch();
        let token = self.pairing.get_expected_host_token().unwrap_or_default();
        let targets: Vec<String> = self
            .lease_registry
            .active_leases(now)
            .into_iter()
            .filter(|l| l.node_id != self.node_id)
            .filter(|l| {
                target_node_ids
                    .map(|ids| ids.iter().any(|id| id == &l.node_id))
                    .unwrap_or(true)
            })
            .map(|l| {
                l.observed_peer_ip
                    .filter(|ip| !ip.trim().is_empty() && is_non_loopback_ip_str(ip))
                    .unwrap_or(l.capability.preferred_ip)
            })
            .filter(|ip| !ip.trim().is_empty() && is_non_loopback_ip_str(ip))
            .collect();

        for peer_ip in targets {
            let tok = token.clone();
            let why = reason.clone();
            tokio::spawn(async move {
                let _ = send_worker_wake(
                    &peer_ip,
                    DEFAULT_CLUSTER_DAEMON_PORT,
                    &tok,
                    epoch,
                    &why,
                )
                .await;
            });
        }
    }

    pub fn is_cluster_training_active(&self) -> bool {
        if self.container_orchestrator.is_active() {
            return true;
        }
        if self.train_coordinator.has_active_round() {
            return true;
        }
        let mut guard = self
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !guard.status.active {
            return false;
        }
        let now = Utc::now();
        let child_exited = guard
            .worker_child
            .as_mut()
            .is_some_and(|child| !child.is_alive());
        if child_exited {
            guard.worker_child = None;
            guard.status.active = false;
            guard.status.updated_utc = Some(now.to_rfc3339());
            for p in &mut guard.status.participants {
                if p.status == "running"
                    || p.status == "training"
                    || p.status == "ready"
                    || p.status == "eval"
                {
                    p.status = "stopped".to_string();
                }
            }
            return false;
        }
        let is_stale = guard
            .status
            .updated_utc
            .as_deref()
            .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
            .map(|dt| {
                now.signed_duration_since(dt.with_timezone(&Utc))
                    > ChronoDuration::seconds(CLUSTER_TRAINING_STALE_TIMEOUT_SECS)
            })
            .unwrap_or(false);
        if is_stale {
            if let Some(mut child) = guard.worker_child.take() {
                child.terminate_now();
            }
            guard.status.active = false;
            guard.status.updated_utc = Some(now.to_rfc3339());
            for p in &mut guard.status.participants {
                if p.status == "running"
                    || p.status == "training"
                    || p.status == "ready"
                    || p.status == "eval"
                {
                    p.status = "stopped".to_string();
                }
            }
            return false;
        }
        true
    }

    pub fn cluster_training_dir(&self) -> PathBuf {
        self.config_store.state_dir().join("cluster-training")
    }

    pub fn cluster_training_status_snapshot(&self) -> ClusterTrainingStatusSnapshot {
        let _ = self.is_cluster_training_active();
        let (mut snap, has_local_worker_child) = {
            let guard = self
                .cluster_training
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            (guard.status.clone(), guard.worker_child.is_some())
        };
        let async_tel = self.train_coordinator.async_telemetry_snapshot();
        let guard_snap = self.train_coordinator.monotonic_guard_snapshot();
        if async_tel.accepted_count > 0
            || async_tel.rejected_stale_count > 0
            || async_tel.rejected_cosine_count > 0
            || async_tel.pending_count > 0
            || snap.active
        {
            snap.async_accepted_count = Some(async_tel.accepted_count);
            snap.async_rejected_stale_count = Some(async_tel.rejected_stale_count);
            snap.async_rejected_cosine_count = Some(async_tel.rejected_cosine_count);
            snap.async_pending_count = Some(async_tel.pending_count);
        }
        if async_tel.last_staleness_tau.is_some() {
            snap.last_staleness_tau = async_tel.last_staleness_tau;
        }
        if async_tel.delta_compression_ratio.is_some() {
            snap.delta_compression_ratio = async_tel.delta_compression_ratio;
        }
        if guard_snap.baseline_stack_sps.is_some() {
            snap.baseline_stack_sps = guard_snap.baseline_stack_sps;
        }
        if guard_snap.current_stack_sps.is_some() {
            snap.current_stack_sps = guard_snap.current_stack_sps;
        }
        if guard_snap.monotonic_speedup_pct.is_some() {
            snap.monotonic_speedup_pct = guard_snap.monotonic_speedup_pct;
        }
        if guard_snap.auto_rerouted_reason.is_some() {
            snap.auto_rerouted_reason = guard_snap.auto_rerouted_reason;
        }
        snap.bound_coordinator_endpoints = self
            .bound_endpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();

        // Overlay live container training telemetry & loud clusterError / degradedSoloReason.
        // Overlay when the container orchestrator is active, when no training is active, or when
        // the current snapshot belongs to a container run (so completing a container run flips
        // active -> false immediately while never masking an active non-container run).
        let orch = self.container_orchestrator.snapshot();
        let snap_belongs_to_container = snap.container_engine
            && !has_local_worker_child
            && !self.train_coordinator.has_active_round();
        if orch.run_epoch > 0
            && (orch.state.is_active() || !snap.active || snap_belongs_to_container)
        {
            snap.container_engine = true;
            snap.run_id = orch.run_id.clone();
            snap.state = Some(orch.state.as_str().to_string());
            if !orch.trainer_backend.is_empty() {
                snap.trainer_backend = Some(orch.trainer_backend.clone());
            }
            snap.hardware_backend = Some(orch.hardware_backend.as_str().to_string());
            snap.runtime_mode = Some(orch.runtime_mode.as_str().to_string());
            snap.telemetry_url = orch.telemetry_url.clone();
            snap.active = orch.state.is_active();
            snap.continuous_enabled = Some(orch.continuous_enabled);
            snap.round = Some(orch.round);
            if orch.round > 0 {
                snap.current_round = orch.round;
            }
            snap.completed_rounds = Some(orch.completed_rounds);
            if !orch.loop_health.trim().is_empty() {
                snap.loop_health = Some(orch.loop_health.clone());
            }
            snap.pause_reason = orch.pause_reason.clone();
            snap.best_eval_loss = orch.best_eval_loss;
            snap.best_adapter_version = orch.best_adapter_version.clone();
            snap.rollback_count = Some(orch.rollback_count);
            snap.consecutive_failures = Some(orch.consecutive_failures);
            snap.consecutive_rejections = Some(orch.consecutive_rejections);
            snap.restart_count = Some(orch.restart_count);
            if let Some(ref err) = orch.cluster_error {
                snap.cluster_error = Some(err.clone());
                snap.last_error = Some(err.clone());
            }
            if let Some(ref deg) = orch.degraded_solo_reason {
                snap.degraded_solo_reason = Some(deg.clone());
            }
            if let Some(ref tel) = orch.latest_telemetry {
                if orch.state.is_active() && !tel.state.trim().is_empty() {
                    snap.state = Some(tel.state.clone());
                }
                if !tel.parallelism_mode.trim().is_empty() {
                    snap.parallelism_mode = Some(tel.parallelism_mode.clone());
                }
                if !tel.workload.trim().is_empty() {
                    snap.method = tel.workload.clone();
                }
                if !tel.trainer_backend.trim().is_empty() {
                    snap.trainer_backend = Some(normalize_trainer_backend(&tel.trainer_backend));
                }
                snap.step = Some(tel.step);
                snap.total_steps = Some(tel.total_steps);
                snap.loss = tel.loss;
                snap.eval_loss = tel.eval_loss;
                snap.tokens_per_sec = Some(tel.tokens_per_sec);
                if tel.continuous_enabled {
                    snap.continuous_enabled = Some(true);
                }
                if tel.round > 0 {
                    snap.round = Some(tel.round);
                    snap.current_round = tel.round;
                }
                if tel.completed_rounds > 0 {
                    snap.completed_rounds = Some(tel.completed_rounds);
                }
                if !tel.loop_health.trim().is_empty() && snap.loop_health.is_none() {
                    snap.loop_health = Some(tel.loop_health.clone());
                }
                if tel.pause_reason.is_some() && snap.pause_reason.is_none() {
                    snap.pause_reason = tel.pause_reason.clone();
                }
                if tel.best_eval_loss.is_some() {
                    snap.best_eval_loss = tel.best_eval_loss;
                }
                if tel.best_adapter_version.is_some() {
                    snap.best_adapter_version = tel.best_adapter_version.clone();
                }
                if tel.rollback_count > 0 {
                    snap.rollback_count = Some(snap.rollback_count.unwrap_or(0).max(tel.rollback_count));
                }
                if tel.consecutive_rejections > 0 {
                    snap.consecutive_rejections = Some(tel.consecutive_rejections);
                }
                if let Some(ref ce) = tel.cluster_error {
                    if !ce.trim().is_empty() {
                        snap.cluster_error = Some(ce.clone());
                        snap.last_error = Some(ce.clone());
                    }
                }
                if let Some(ref deg) = tel.degraded_solo_reason {
                    if !deg.trim().is_empty() {
                        snap.degraded_solo_reason = Some(deg.clone());
                    }
                }
                let device_dtos: Vec<ContainerNodeTelemetryDto> =
                    tel.nodes.iter().map(ContainerNodeTelemetryDto::from).collect();
                if let Some(link_node) = device_dtos
                    .iter()
                    .find(|d| d.link_class.as_deref().is_some_and(|s| !s.is_empty()))
                {
                    snap.active_link_class = link_node.link_class.clone();
                    snap.rtt_ms = link_node.rtt_ms;
                    snap.goodput_mbps = link_node.goodput_mbps;
                }
                for p in &mut snap.participants {
                    if let Some(dev) = device_dtos.iter().find(|d| {
                        d.node_id.eq_ignore_ascii_case(&p.node_id)
                            || (!p.host_name.is_empty()
                                && d.hostname.eq_ignore_ascii_case(&p.host_name))
                    }) {
                        if !dev.device_backend.is_empty() {
                            p.device_backend = Some(dev.device_backend.clone());
                        }
                        p.active_link_class = dev.link_class.clone();
                        p.rtt_ms = dev.rtt_ms;
                        p.goodput_mbps = dev.goodput_mbps;
                        p.utilization_pct = Some(dev.utilization_pct);
                        p.mem_used_mb = Some(dev.mem_used_mb);
                        p.mem_total_mb = Some(dev.mem_total_mb);
                        p.temp_c = dev.temp_c;
                        p.stage_index = dev.stage_index;
                        p.layer_range = dev.layer_range.clone();
                    }
                }
                snap.devices = device_dtos;
            }
        }
        snap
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
        self.stop_cluster_training_scoped(None)
    }

    pub fn stop_cluster_training_scoped(
        &self,
        expected_session_id: Option<&str>,
    ) -> (bool, ClusterTrainingStatusSnapshot) {
        let had_active_round = self.train_coordinator.has_active_round();
        let active_sid = self.train_coordinator.active_session_id();
        let expected_trimmed = expected_session_id
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(exp_sid) = expected_trimmed {
            if active_sid.as_deref().is_some_and(|cur| cur != exp_sid) {
                let snap = self
                    .cluster_training
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .status
                    .clone();
                return (false, snap);
            }
        }
        let _ = self
            .train_coordinator
            .clear_active_session_scoped(expected_trimmed);
        let (was_active_flag, snap) = {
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
                if p.status == "running"
                    || p.status == "training"
                    || p.status == "ready"
                    || p.status == "eval"
                {
                    p.status = "stopped".to_string();
                }
            }
            let plan_path = self.cluster_training_dir().join("active-plan.json");
            if plan_path.exists() {
                let _ = fs::remove_file(&plan_path);
            }
            (was_active, guard.status.clone())
        };
        let now = Utc::now();
        self.lease_registry.clear_grace_assignments();
        for lease in self.lease_registry.active_leases(now) {
            if lease.node_id != self.node_id {
                let _ = self.lease_registry.assign_work_unit(
                    &lease.node_id,
                    TrainingTier::SoloExcluded,
                    InferenceRole::Offline,
                    None,
                    WorkUnitSpec::Standby,
                );
            }
        }
        (was_active_flag || had_active_round, snap)
    }

    pub fn end_training_session(
        self: &Arc<Self>,
        reason: &str,
    ) -> (bool, ClusterTrainingStatusSnapshot) {
        self.end_training_session_scoped(reason, None)
    }

    pub fn end_training_session_scoped(
        self: &Arc<Self>,
        reason: &str,
        expected_session_id: Option<&str>,
    ) -> (bool, ClusterTrainingStatusSnapshot) {
        let (was_active, snap) = self.stop_cluster_training_scoped(expected_session_id);
        let _ = self.recompute_inference_pool_payload(Utc::now());
        let push_st = Arc::clone(self);
        tokio::spawn(async move {
            let _ = push_st.push_inference_pool_to_router().await;
        });
        self.wake_remote_workers(None, reason.to_string());
        (was_active, snap)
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

        let mut plan = plan_cluster_training_shards(
            &base_model,
            method,
            &nodes,
            &cfg.cluster,
            req.sync_strategy,
            req.sync_every_steps,
            req.total_rounds,
            req.include_contributing_host,
        );

        let container_engine = req
            .container_engine
            .unwrap_or(cfg.cluster.training.container_engine);
        let trainer_backend = req
            .trainer_backend
            .as_deref()
            .map(normalize_trainer_backend)
            .unwrap_or_else(|| normalize_trainer_backend(&cfg.cluster.training.trainer_backend));
        let parallelism_mode = req
            .parallelism_mode
            .as_deref()
            .map(normalize_container_parallelism)
            .unwrap_or_else(|| {
                parallelism_mode_to_container_arg(cfg.cluster.training.parallelism_mode).to_string()
            });
        let require_cluster = req
            .require_cluster
            .unwrap_or(cfg.cluster.training.require_cluster);
        let hw = detect_local_hardware();
        let ranked_nics = discover_ranked_physical_nics(
            cfg.cluster.transport_mode,
            cfg.cluster.preferred_nic_name.as_deref(),
        );
        let active_link_class = ranked_nics.first().map(|n| n.link_class.as_str().to_string());
        let docker_probe = probe_docker_runtime(hw.primary_backend, true, !container_engine);

        plan.container_engine = container_engine;
        plan.trainer_backend = trainer_backend;
        plan.parallelism_mode = parallelism_mode;
        plan.hardware_backend = hw.primary_backend.as_str().to_string();
        plan.runtime_mode = docker_probe.recommended_mode.as_str().to_string();
        plan.active_link_class = active_link_class;
        plan.require_cluster = require_cluster;
        plan.control_port = DEFAULT_CONTROL_PORT;
        plan.tensor_port = DEFAULT_TENSOR_PORT;
        plan.telemetry_port = DEFAULT_TELEMETRY_PORT;
        plan.continuous = req.continuous.unwrap_or(cfg.cluster.training.continuous);
        plan.steps_per_round = req
            .steps_per_round
            .unwrap_or(cfg.cluster.training.steps_per_round)
            .max(1);
        plan.max_rounds = req.max_rounds.unwrap_or(cfg.cluster.training.max_rounds);
        plan.max_consecutive_restarts = req
            .max_consecutive_restarts
            .unwrap_or(cfg.cluster.training.max_consecutive_restarts)
            .max(1);
        plan.restart_backoff_base_ms = req
            .restart_backoff_base_ms
            .unwrap_or(cfg.cluster.training.restart_backoff_base_ms)
            .max(50);
        plan.restart_backoff_max_ms = req
            .restart_backoff_max_ms
            .unwrap_or(cfg.cluster.training.restart_backoff_max_ms)
            .max(plan.restart_backoff_base_ms);
        plan.rollback_eval_tolerance = req
            .rollback_eval_tolerance
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(cfg.cluster.training.rollback_eval_tolerance);
        plan
    }

    /// Orchestrates a full containerized (or native MPS/fallback) multi-PC training run:
    /// 1. Pauses active inference & drains Coordinator + every paired remote worker (`:11438`)
    ///    strictly BEFORE container preflight (`t=0s` VRAM poison fix).
    /// 2. Launches the Coordinator container (or native `oflo-train up`) with fixed ports
    ///    (`29500`/`29510`/`29520`), private token env-file, `--host-pid`, `workload`, and `trainer_backend`.
    /// 3. Dispatches `WorkUnitSpec::ContainerTrainWorker` to every participating remote worker and wakes them.
    /// 4. Subscribes to `:29520/api/v1/events` SSE to bridge live per-device telemetry and loud
    ///    `clusterError` / `degradedSoloReason` into `ClusterSupervisorState`, `clusterErrors`, and
    ///    atomic `training-status.json`.
    #[allow(clippy::result_large_err)]
    pub async fn start_container_training(
        self: &Arc<Self>,
        req: &ClusterTrainingPlanRequest,
    ) -> Result<ClusterTrainingActionResponse, (StatusCode, ClusterTrainingActionResponse)> {
        if self.is_cluster_training_active() {
            return Err((
                StatusCode::CONFLICT,
                ClusterTrainingActionResponse {
                    ok: false,
                    message: "Cluster training is already active.".to_string(),
                    status: Some(self.cluster_training_status_snapshot()),
                    plan: None,
                },
            ));
        }

        let plan = self.compute_training_plan(req);
        if plan.active_gpu_count == 0 && plan.participants.is_empty() {
            return Err((
                StatusCode::BAD_REQUEST,
                ClusterTrainingActionResponse {
                    ok: false,
                    message: "Cannot start containerized training: no eligible compute device found."
                        .to_string(),
                    status: Some(self.cluster_training_status_snapshot()),
                    plan: Some(plan),
                },
            ));
        }

        let cfg = self.config_store.load();
        let hw = detect_local_hardware();
        let force_native = !plan.container_engine;
        let docker_probe = probe_docker_runtime(hw.primary_backend, true, force_native);
        let ranked_nics = discover_ranked_physical_nics(
            cfg.cluster.transport_mode,
            cfg.cluster.preferred_nic_name.as_deref(),
        );
        let advertise_ip = ranked_nics
            .first()
            .map(|n| n.ip.clone())
            .unwrap_or_else(|| "127.0.0.1".to_string());
        let backup_advertise_ips: Vec<String> = ranked_nics
            .iter()
            .skip(1)
            .map(|n| n.ip.clone())
            .filter(|ip| ip != &advertise_ip)
            .collect();

        let now = Utc::now();
        let auth_token = self.pairing.get_expected_host_token().unwrap_or_default();
        let active_leases = self.lease_registry.active_leases(now);
        let mut worker_drain_targets: Vec<WorkerDrainTarget> = Vec::new();
        let mut remote_worker_ids: Vec<String> = Vec::new();
        for lease in &active_leases {
            if lease.node_id == self.node_id {
                continue;
            }
            let participating = plan
                .participants
                .iter()
                .any(|p| p.node_id == lease.node_id && p.included);
            if !participating {
                continue;
            }
            let peer_ip = lease
                .observed_peer_ip
                .clone()
                .filter(|ip| !ip.trim().is_empty() && is_non_loopback_ip_str(ip))
                .unwrap_or_else(|| lease.capability.preferred_ip.clone());
            if !peer_ip.trim().is_empty() {
                worker_drain_targets.push(WorkerDrainTarget {
                    node_id: lease.node_id.clone(),
                    peer_ip,
                    port: DEFAULT_CLUSTER_DAEMON_PORT,
                    bearer_token: auth_token.clone(),
                });
                remote_worker_ids.push(lease.node_id.clone());
            }
        }

        let expected_nodes = (1 + remote_worker_ids.len()) as u32;
        if plan.require_cluster && expected_nodes < 2 && plan.participants.len() < 2 {
            let err_msg = "requireCluster is enabled, but fewer than 2 online training nodes are paired. Pair a worker or disable requireCluster.".to_string();
            self.lease_registry.record_error(
                &self.node_id,
                "container_train_require_cluster",
                &err_msg,
                now,
            );
            return Err((
                StatusCode::PRECONDITION_FAILED,
                ClusterTrainingActionResponse {
                    ok: false,
                    message: err_msg,
                    status: Some(self.cluster_training_status_snapshot()),
                    plan: Some(plan),
                },
            ));
        }

        // Pause local inference orchestrator & cluster worker runtime after validation succeeds.
        *self.active.lock().unwrap_or_else(|e| e.into_inner()) = false;
        *self.telemetry.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.notify_orchestrator_training_started();
        let _ = self.stop_worker_runtime().await;

        let run_id = format!("ct-{}", uuid::Uuid::new_v4().simple());
        let cluster_token = generate_cluster_token_hex();
        let train_dir = self.config_store.resolve_training_dir(Some(&cfg));
        let state_dir = train_dir.join("state");
        let hf_cache_dir = resolve_effective_hf_cache_dir(&train_dir.join("hf-cache"));
        let output_dir = req
            .output_dir
            .as_deref()
            .map(PathBuf::from)
            .unwrap_or_else(|| train_dir.join("adapters").join(&run_id));
        let resolved_dataset_path = req
            .dataset_path
            .as_deref()
            .map(PathBuf::from)
            .or_else(|| {
                let prepared = train_dir.join("datasets").join("train.jsonl");
                prepared.is_file().then_some(prepared)
            });
        let _ = fs::create_dir_all(&state_dir);
        let _ = fs::create_dir_all(&hf_cache_dir);
        let _ = fs::create_dir_all(&output_dir);
        let token_env_file = state_dir.join(format!("oflo-train-{run_id}.env"));

        let repo_root = self.config_store.resolve_repo_root();
        let (schedule_start, schedule_end) = if cfg.training.schedule.enabled {
            (
                Some(cfg.training.schedule.start_time_local.clone()),
                Some(cfg.training.schedule.end_time_local.clone()),
            )
        } else {
            (None, None)
        };
        let mut strata_policy = cfg.cluster.training.strata.clone();
        if strata_policy.strata_nvme_cache_dir.trim().is_empty() {
            let drives = crate::cluster::profiler::probe_fixed_storage_drives(false);
            let resolved_nvme = crate::strata::resolve_fastest_strata_train_cache_dir(
                &drives,
                &strata_policy.strata_nvme_cache_dir,
                &state_dir,
            );
            strata_policy.strata_nvme_cache_dir = resolved_nvme.to_string_lossy().into_owned();
        }
        let loop_config = ContainerTrainLaunchConfig {
            continuous: plan.continuous,
            steps_per_round: plan.steps_per_round,
            max_rounds: plan.max_rounds,
            max_consecutive_restarts: plan.max_consecutive_restarts,
            restart_backoff_base_ms: plan.restart_backoff_base_ms,
            restart_backoff_max_ms: plan.restart_backoff_max_ms,
            rollback_eval_tolerance: plan.rollback_eval_tolerance,
            eval_every_rounds: 1,
            resume_path: Some(output_dir.join("checkpoints").join("latest")),
            pause_file: Some(state_dir.join("pause-for-query.json")),
            stop_file: Some(state_dir.join("stop-requested.flag")),
            schedule_start,
            schedule_end,
            strata: strata_policy,
        };
        let launch_req = ContainerLaunchRequest {
            run_id: run_id.clone(),
            role: ContainerLaunchRole::Coordinator,
            node_id: self.node_id.clone(),
            model_id: plan.base_model.clone(),
            workload: normalize_workload(&plan.method),
            trainer_backend: plan.trainer_backend.clone(),
            parallelism_mode: plan.parallelism_mode.clone(),
            expected_nodes: expected_nodes.max(plan.participants.len().max(1) as u32),
            require_cluster: plan.require_cluster,
            allow_degraded: req.allow_degraded.unwrap_or(!plan.require_cluster),
            advertise_ip: advertise_ip.clone(),
            coordinator_endpoint: None,
            control_port: plan.control_port,
            tensor_port: plan.tensor_port,
            telemetry_port: plan.telemetry_port,
            host_pid: std::process::id(),
            token_env_file,
            oflo_state_dir: state_dir,
            hf_cache_dir,
            output_dir,
            dataset_path: resolved_dataset_path,
            reward_plugin: req.reward_plugin.clone(),
            steps: req.total_rounds.map(|r| r.saturating_mul(plan.sync_every_steps.max(1))),
            max_seq_len: None,
            diloco_sync_steps: Some(plan.sync_every_steps),
            hardware_backend: hw.primary_backend,
            runtime_mode: docker_probe.recommended_mode,
            image_tag: docker_probe.image_tag.clone(),
            training_cluster_src_dir: resolve_training_cluster_dir(Some(&repo_root)),
            native_python_exe: resolve_native_python_exe(Some(&repo_root)),
            loop_config,
        };

        // Bridge live `:29520` SSE telemetry and loud errors straight into ClusterSupervisorState & lease_registry.
        let sup_weak = Arc::downgrade(self);
        let telemetry_sink = Arc::new(move |epoch: u64, snap: ContainerTelemetrySnapshot| {
            if let Some(sup) = sup_weak.upgrade() {
                let cur_orch = sup.container_orchestrator.snapshot();
                if cur_orch.run_epoch != epoch || !cur_orch.state.is_active() {
                    return;
                }
                let ts_now = Utc::now();
                if let Some(ref ce) = snap.cluster_error {
                    if !ce.trim().is_empty() {
                        sup.lease_registry.record_error(
                            &sup.node_id,
                            "container_train_error",
                            ce,
                            ts_now,
                        );
                    }
                }
                for node in &snap.nodes {
                    if let Some(ref nerr) = node.error {
                        if !nerr.trim().is_empty() {
                            sup.lease_registry.record_error(
                                &node.node_id,
                                "container_train_node_error",
                                nerr,
                                ts_now,
                            );
                        }
                    }
                }
                let mut guard = sup
                    .cluster_training
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.status.updated_utc = Some(ts_now.to_rfc3339());
                if !snap.state.trim().is_empty() {
                    guard.status.state = Some(snap.state.clone());
                    guard.status.active = matches!(
                        snap.state.to_ascii_lowercase().as_str(),
                        "starting"
                            | "preflight"
                            | "calibrating"
                            | "ready"
                            | "running"
                            | "syncing"
                            | "evaluating"
                            | "exporting"
                            | "paused"
                            | "recovering"
                            | "degraded_solo"
                            | "stopping"
                    );
                }
                if !snap.parallelism_mode.trim().is_empty() {
                    guard.status.parallelism_mode = Some(snap.parallelism_mode.clone());
                }
                if snap.continuous_enabled {
                    guard.status.continuous_enabled = Some(true);
                }
                if snap.round > 0 {
                    guard.status.round = Some(snap.round);
                    guard.status.current_round = snap.round;
                }
                if snap.completed_rounds > 0 {
                    guard.status.completed_rounds = Some(snap.completed_rounds);
                }
                if !snap.loop_health.trim().is_empty() {
                    guard.status.loop_health = Some(snap.loop_health.clone());
                }
                guard.status.pause_reason = snap.pause_reason.clone();
                if snap.best_eval_loss.is_some() {
                    guard.status.best_eval_loss = snap.best_eval_loss;
                }
                if snap.best_adapter_version.is_some() {
                    guard.status.best_adapter_version = snap.best_adapter_version.clone();
                }
                guard.status.rollback_count = Some(snap.rollback_count);
                guard.status.consecutive_failures = Some(snap.consecutive_failures);
                guard.status.consecutive_rejections = Some(snap.consecutive_rejections);
                if snap.restart_count.is_some() {
                    guard.status.restart_count = snap.restart_count;
                }
                if let Some(ref ce) = snap.cluster_error {
                    if !ce.trim().is_empty() {
                        guard.status.cluster_error = Some(ce.clone());
                        guard.status.last_error = Some(ce.clone());
                    }
                }
                if let Some(ref deg) = snap.degraded_solo_reason {
                    if !deg.trim().is_empty() {
                        guard.status.degraded_solo_reason = Some(deg.clone());
                    }
                }
            }
        });

        // Re-wake paired remote workers whenever the continuous supervisor restarts after a crash
        // or resumes from a pause-for-query cycle.
        let sup_rewake = Arc::downgrade(self);
        let rewake_worker_ids = remote_worker_ids.clone();
        let rewake_advertise_ip = advertise_ip.clone();
        let rewake_backup_ips = backup_advertise_ips.clone();
        let rewake_control_port = plan.control_port;
        let rewake_tensor_port = plan.tensor_port;
        let rewake_expected_nodes = expected_nodes.max(2);
        let rewake_model_id = plan.base_model.clone();
        let rewake_workload = normalize_workload(&plan.method);
        let rewake_trainer_backend = plan.trainer_backend.clone();
        let rewake_parallelism = plan.parallelism_mode.clone();
        let rewake_cluster_token = cluster_token.clone();
        let rewake_continuous = plan.continuous;
        let rewake_steps_per_round = plan.steps_per_round;
        let rewake_max_rounds = plan.max_rounds;
        let rewake_max_restarts = plan.max_consecutive_restarts;
        let rewake_backoff_base = plan.restart_backoff_base_ms;
        let rewake_backoff_max = plan.restart_backoff_max_ms;
        let rewake_eval_tol = plan.rollback_eval_tolerance;
        let worker_rewake_hook: WorkerRewakeCallback = Arc::new(move |rid: &str, restart_epoch: u32| {
            if rewake_worker_ids.is_empty() {
                return;
            }
            if let Some(sup) = sup_rewake.upgrade() {
                for wid in &rewake_worker_ids {
                    let wu = WorkUnitSpec::ContainerTrainWorker {
                        run_id: rid.to_string(),
                        coordinator_host: rewake_advertise_ip.clone(),
                        coordinator_backup_hosts: rewake_backup_ips.clone(),
                        control_port: rewake_control_port,
                        tensor_port: rewake_tensor_port,
                        expected_nodes: rewake_expected_nodes,
                        model_id: Some(rewake_model_id.clone()),
                        workload: rewake_workload.clone(),
                        trainer_backend: rewake_trainer_backend.clone(),
                        parallelism_mode: rewake_parallelism.clone(),
                        cluster_token: rewake_cluster_token.clone(),
                        image_tag: None,
                        runtime_mode: None,
                        advertise_ip: None,
                        drain_inference_before_launch: true,
                        continuous: rewake_continuous,
                        steps_per_round: rewake_steps_per_round,
                        max_rounds: rewake_max_rounds,
                        max_consecutive_restarts: rewake_max_restarts,
                        restart_backoff_base_ms: rewake_backoff_base,
                        restart_backoff_max_ms: rewake_backoff_max,
                        rollback_eval_tolerance: rewake_eval_tol,
                        restart_epoch,
                    };
                    let _ = sup.lease_registry.assign_work_unit(
                        wid,
                        TrainingTier::FullGpu,
                        InferenceRole::Offline,
                        Some(rid.to_string()),
                        wu,
                    );
                }
                sup.wake_remote_workers(
                    Some(&rewake_worker_ids),
                    format!("container_train_restart_{restart_epoch}"),
                );
            }
        });

        let sup_term = Arc::downgrade(self);
        let on_terminal_hook: TerminalCleanupCallback = Arc::new(
            move |_ep: u64, state: ContainerTrainState, err: Option<String>| {
                if let Some(sup) = sup_term.upgrade() {
                    let reason = if state == ContainerTrainState::Failed {
                        "container_train_circuit_open"
                    } else {
                        "container_train_completed"
                    };
                    if let Some(ref e) = err {
                        sup.lease_registry.record_error(
                            &sup.node_id,
                            "container_train_terminal_error",
                            e,
                            Utc::now(),
                        );
                    }
                    let _ = sup.end_training_session_scoped(reason, None);
                    sup.notify_orchestrator_training_ended();
                }
            },
        );

        let (_spec, _drain_receipt) = match self
            .container_orchestrator
            .start_run_with_hooks(
                launch_req,
                cluster_token.clone(),
                worker_drain_targets,
                Some(telemetry_sink),
                Some(worker_rewake_hook),
                Some(on_terminal_hook),
            )
            .await
        {
            Ok(res) => res,
            Err(err) => {
                self.notify_orchestrator_training_ended();
                self.lease_registry.record_error(
                    &self.node_id,
                    "container_train_start_failed",
                    &err,
                    Utc::now(),
                );
                let mut status_snap = self.cluster_training_status_snapshot();
                status_snap.active = false;
                status_snap.cluster_error = Some(err.clone());
                status_snap.last_error = Some(err.clone());
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    ClusterTrainingActionResponse {
                        ok: false,
                        message: err,
                        status: Some(status_snap),
                        plan: Some(plan),
                    },
                ));
            }
        };

        // Dispatch ContainerTrainWorker directive to every participating paired remote worker.
        for wid in &remote_worker_ids {
            let wu = WorkUnitSpec::ContainerTrainWorker {
                run_id: run_id.clone(),
                coordinator_host: advertise_ip.clone(),
                coordinator_backup_hosts: backup_advertise_ips.clone(),
                control_port: plan.control_port,
                tensor_port: plan.tensor_port,
                expected_nodes: expected_nodes.max(2),
                model_id: Some(plan.base_model.clone()),
                workload: normalize_workload(&plan.method),
                trainer_backend: plan.trainer_backend.clone(),
                parallelism_mode: plan.parallelism_mode.clone(),
                cluster_token: cluster_token.clone(),
                image_tag: None, // Let each worker auto-match its own GPU vendor image (CUDA/ROCm/CPU)!
                runtime_mode: None, // Let each worker auto-match its own GPU vendor & Docker/native runtime!
                advertise_ip: None,
                drain_inference_before_launch: true,
                continuous: plan.continuous,
                steps_per_round: plan.steps_per_round,
                max_rounds: plan.max_rounds,
                max_consecutive_restarts: plan.max_consecutive_restarts,
                restart_backoff_base_ms: plan.restart_backoff_base_ms,
                restart_backoff_max_ms: plan.restart_backoff_max_ms,
                rollback_eval_tolerance: plan.rollback_eval_tolerance,
                restart_epoch: 0,
            };
            let _ = self.lease_registry.assign_work_unit(
                wid,
                TrainingTier::FullGpu,
                InferenceRole::Offline,
                Some(run_id.clone()),
                wu,
            );
        }
        if !remote_worker_ids.is_empty() {
            self.wake_remote_workers(Some(&remote_worker_ids), "container_train_start".to_string());
        }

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
            parallelism_mode: Some(plan.parallelism_mode.clone()),
            run_id: Some(run_id.clone()),
            state: Some("running".to_string()),
            container_engine: true,
            trainer_backend: Some(plan.trainer_backend.clone()),
            hardware_backend: Some(plan.hardware_backend.clone()),
            runtime_mode: Some(plan.runtime_mode.clone()),
            active_link_class: plan.active_link_class.clone(),
            telemetry_url: Some(format!("http://127.0.0.1:{}", plan.telemetry_port)),
            ..ClusterTrainingStatusSnapshot::default()
        };

        let plan_dir = self.cluster_training_dir();
        if let Ok(plan_json) = serde_json::to_vec_pretty(&plan) {
            let _ = write_bytes_atomic(&plan_dir.join("active-plan.json"), &plan_json);
        }

        {
            let mut guard = self
                .cluster_training
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.status = status_snap;
            guard.active_plan = Some(plan.clone());
            guard.round_deltas.clear();
            guard.round_checkpoints.clear();
        }

        let final_status = self.cluster_training_status_snapshot();
        Ok(ClusterTrainingActionResponse {
            ok: true,
            message: format!(
                "Containerized cluster training started (runId={run_id}, model='{}', workload='{}', backend='{}', runtime='{}', {} participant(s)).",
                plan.base_model,
                plan.method,
                plan.trainer_backend,
                plan.runtime_mode,
                plan.participants.len()
            ),
            status: Some(final_status),
            plan: Some(plan),
        })
    }

    /// Stops any active containerized training run, restores drained inference on Coordinator &
    /// all workers, resets workers to `Standby`, and triggers inference pool reconciliation.
    pub async fn stop_container_training(
        self: &Arc<Self>,
        reason: &str,
        expected_session_id: Option<&str>,
    ) -> (bool, ClusterTrainingStatusSnapshot) {
        let (stopped_container, _warnings) = self.container_orchestrator.stop_run(reason).await;
        let (stopped_session, _snap) = self.end_training_session_scoped(reason, expected_session_id);
        if stopped_container || stopped_session {
            self.notify_orchestrator_training_ended();
        }
        (
            stopped_container || stopped_session,
            self.cluster_training_status_snapshot(),
        )
    }

    pub fn has_physical_wired_link_local_nic(&self) -> bool {
        if let Some(ov) = self.wired_link_local_nic_override {
            return ov;
        }
        static CACHE: std::sync::OnceLock<std::sync::Mutex<Option<(std::time::Instant, bool)>>> =
            std::sync::OnceLock::new();
        let lock = CACHE.get_or_init(|| std::sync::Mutex::new(None));
        if let Ok(guard) = lock.lock() {
            if let Some((ts, cached)) = *guard {
                if ts.elapsed() < Duration::from_secs(2) {
                    return cached;
                }
            }
        }
        let val = lan_policy::get_local_cluster_interfaces(ClusterTransportMode::EthernetDirect, None)
            .iter()
            .any(|c| c.is_link_local && c.iface.link_class == LinkClass::WiredEthernet);
        if let Ok(mut guard) = lock.lock() {
            *guard = Some((std::time::Instant::now(), val));
        }
        val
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
        let mut peers = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        let in_slug = canonical_machine_slug(&peer.node_id, &peer.host_name);
        let in_ip = peer.lan_ip.trim();
        let in_ip_non_lo = is_non_loopback_ip_str(in_ip);
        let stale_keys: Vec<String> = peers
            .iter()
            .filter(|(k, existing)| {
                if k.as_str() == peer.node_id.as_str() {
                    return false;
                }
                if existing.node_id.eq_ignore_ascii_case(&peer.node_id) {
                    return true;
                }
                let ex_slug = canonical_machine_slug(&existing.node_id, &existing.host_name);
                if !in_slug.is_empty() && !ex_slug.is_empty() && ex_slug == in_slug {
                    return true;
                }
                let ex_ip = existing.lan_ip.trim();
                in_ip_non_lo && is_non_loopback_ip_str(ex_ip) && ex_ip == in_ip
            })
            .map(|(k, _)| k.clone())
            .collect();
        for stale in stale_keys {
            peers.remove(&stale);
        }
        peers.insert(peer.node_id.clone(), peer);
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
                ..ContributingGpuNode::default()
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
    ///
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
        let mut seen_slugs: BTreeSet<String> = BTreeSet::new();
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
                let local_slug = canonical_machine_slug(&local.node_id, &machine_name);
                if !local_slug.is_empty() {
                    seen_slugs.insert(local_slug);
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
                    ..ContributingGpuNode::default()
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
            let peer_slug = canonical_machine_slug(&peer.node_id, &peer.host_name);

            // Match any live Host contribution report by nodeId, non-loopback lanIp, machineName, or canonical machine slug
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
                            let contrib_slug = canonical_machine_slug(
                                &contrib.node.node_id,
                                &contrib.node.machine_name,
                            );
                            let slug_hit = !peer_slug.is_empty()
                                && !contrib_slug.is_empty()
                                && peer_slug == contrib_slug;
                            ip_hit || machine_hit || slug_hit
                        })
                        .map(|(rk, v)| (rk.clone(), v))
                });

            let already_seen = seen_ids.contains(&key)
                || (peer_ip_non_lo && seen_ips.contains(peer_ip_trimmed))
                || (!peer_host_lower.is_empty() && seen_machines.contains(&peer_host_lower))
                || (!peer_slug.is_empty() && seen_slugs.contains(&peer_slug));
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
            if !peer_slug.is_empty() {
                seen_slugs.insert(peer_slug);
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
                let live_slug =
                    canonical_machine_slug(&live.node.node_id, &live.node.machine_name);
                if !live_slug.is_empty() {
                    seen_slugs.insert(live_slug);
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
                    ..ContributingGpuNode::default()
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
            let contrib_slug =
                canonical_machine_slug(&contrib.node.node_id, &contrib.node.machine_name);
            if seen_ids.contains(key)
                || seen_ids.contains(&contrib_id_lower)
                || (contrib_ip_non_lo && seen_ips.contains(contrib_ip_trimmed))
                || (!contrib_machine_lower.is_empty()
                    && seen_machines.contains(&contrib_machine_lower))
                || (!contrib_slug.is_empty() && seen_slugs.contains(&contrib_slug))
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
            if !contrib_slug.is_empty() {
                seen_slugs.insert(contrib_slug);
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
        let mut seen_ids: BTreeSet<String> = BTreeSet::new();
        let mut seen_slugs: BTreeSet<String> = BTreeSet::new();
        let mut seen_ips: BTreeSet<String> = BTreeSet::new();

        seen_ids.insert(local.node_id.to_ascii_lowercase());
        let local_slug = canonical_machine_slug(&local.node_id, &local.host_name);
        if !local_slug.is_empty() {
            seen_slugs.insert(local_slug);
        }
        if is_non_loopback_ip_str(&local.lan_ip) {
            seen_ips.insert(local.lan_ip.trim().to_string());
        }
        nodes.push(local);

        let mut peer_candidates: Vec<&NodeHardwareProfile> = peers_map.values().collect();
        peer_candidates.sort_by(|a, b| {
            b.online
                .cmp(&a.online)
                .then_with(|| b.contribute_host_hardware.cmp(&a.contribute_host_hardware))
                .then_with(|| b.total_vram_mb().cmp(&a.total_vram_mb()))
                .then_with(|| a.node_id.cmp(&b.node_id))
        });

        for p in peer_candidates {
            let id_lower = p.node_id.to_ascii_lowercase();
            let slug = canonical_machine_slug(&p.node_id, &p.host_name);
            let ip_trimmed = p.lan_ip.trim();
            let ip_non_lo = is_non_loopback_ip_str(ip_trimmed);
            if seen_ids.contains(&id_lower)
                || (!slug.is_empty() && seen_slugs.contains(&slug))
                || (ip_non_lo && seen_ips.contains(ip_trimmed))
            {
                continue;
            }
            seen_ids.insert(id_lower);
            if !slug.is_empty() {
                seen_slugs.insert(slug);
            }
            if ip_non_lo {
                seen_ips.insert(ip_trimmed.to_string());
            }
            nodes.push(p.clone());
        }

        // Merge active contributing leases (authoritative workers heartbeating via
        // /oflo/cluster/lease/heartbeat even when not listed in `self.peers`).
        let mut active_leases = self.lease_registry.active_leases(Utc::now());
        active_leases.sort_by(|a, b| a.node_id.cmp(&b.node_id));
        for lease in active_leases {
            let cap = &lease.capability;
            if !cap.contribute_hardware {
                continue;
            }
            let id_lower = lease.node_id.to_ascii_lowercase();
            let host_name = if cap.host_name.trim().is_empty() {
                lease.node_id.clone()
            } else {
                cap.host_name.clone()
            };
            let slug = canonical_machine_slug(&lease.node_id, &host_name);
            let lan_ip = lease
                .observed_peer_ip
                .as_deref()
                .filter(|ip| is_non_loopback_ip_str(ip))
                .unwrap_or(cap.preferred_ip.as_str())
                .trim()
                .to_string();
            let ip_non_lo = is_non_loopback_ip_str(&lan_ip);
            let gpus = if !cap.gpus.is_empty() {
                cap.gpus.clone()
            } else if cap.vram_total_mb > 0 {
                vec![GpuDeviceSpec {
                    index: 0,
                    name: cap.gpu_name.clone(),
                    vram_total_mb: cap.vram_total_mb,
                    vram_free_mb: cap.vram_free_mb,
                    mem_bw_gbps: cap.gpu_bw_gbps.unwrap_or(0.0),
                    ..GpuDeviceSpec::default()
                }]
            } else {
                Vec::new()
            };
            let link_class = match cap.link_class {
                crate::cluster::models::WireLinkClass::EthernetDirect
                | crate::cluster::models::WireLinkClass::EthernetSwitch => LinkClass::WiredEthernet,
                crate::cluster::models::WireLinkClass::LanWifi => LinkClass::Wifi,
            };
            let already_seen = seen_ids.contains(&id_lower)
                || (!slug.is_empty() && seen_slugs.contains(&slug))
                || (ip_non_lo && seen_ips.contains(&lan_ip));
            if already_seen {
                if let Some(existing) = nodes.iter_mut().find(|n| {
                    n.node_id.eq_ignore_ascii_case(&lease.node_id)
                        || (!slug.is_empty()
                            && canonical_machine_slug(&n.node_id, &n.host_name) == slug)
                        || (ip_non_lo && n.lan_ip.trim() == lan_ip)
                }) {
                    if !existing.is_coordinator {
                        if !existing.online {
                            existing.online = true;
                        }
                        if existing.gpus.is_empty() && !gpus.is_empty() {
                            existing.gpus = gpus;
                        }
                    }
                }
                continue;
            }
            seen_ids.insert(id_lower);
            if !slug.is_empty() {
                seen_slugs.insert(slug);
            }
            if ip_non_lo {
                seen_ips.insert(lan_ip.clone());
            }
            nodes.push(NodeHardwareProfile {
                node_id: lease.node_id.clone(),
                host_name,
                lan_ip,
                is_coordinator: false,
                node_mode: ClusterMachineRole::Host,
                contribute_host_hardware: cap.contribute_hardware,
                link_class,
                link_speed_mbps: cap.estimated_bandwidth_mbps.round().max(0.0) as u64,
                gpus,
                ram_total_mb: cap.ram_total_mb,
                ram_free_mb: cap.ram_free_mb,
                online: true,
                ..NodeHardwareProfile::default()
            });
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

        let mut peers: Vec<ClusterPeerSummary> = Vec::with_capacity(nodes.len());
        let mut peer_seen_ids: BTreeSet<String> = BTreeSet::new();
        let mut peer_seen_slugs: BTreeSet<String> = BTreeSet::new();
        let mut peer_seen_ips: BTreeSet<String> = BTreeSet::new();
        for n in &nodes {
            let id_lower = n.node_id.to_ascii_lowercase();
            let slug = canonical_machine_slug(&n.node_id, &n.host_name);
            let ip_trimmed = n.lan_ip.trim();
            let ip_non_lo = is_non_loopback_ip_str(ip_trimmed);
            if peer_seen_ids.contains(&id_lower)
                || (!slug.is_empty() && peer_seen_slugs.contains(&slug))
                || (ip_non_lo && peer_seen_ips.contains(ip_trimmed))
            {
                continue;
            }
            peer_seen_ids.insert(id_lower);
            if !slug.is_empty() {
                peer_seen_slugs.insert(slug);
            }
            if ip_non_lo {
                peer_seen_ips.insert(ip_trimmed.to_string());
            }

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
                    ClusterNodeRole::ElasticHelper { .. } => (
                        "helper".to_string(),
                        "Elastic Draft Helper".to_string(),
                        false,
                    ),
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

            let lease_meta = self.lease_registry.get_lease(&n.node_id);
            let async_tel_peer = self.train_coordinator.async_telemetry_snapshot();
            peers.push(ClusterPeerSummary {
                node_id: n.node_id.clone(),
                host_name: n.host_name.clone(),
                lan_ip: n.lan_ip.clone(),
                is_coordinator: n.is_coordinator,
                node_mode: n.effective_node_mode(),
                contribute_host_hardware: n.contribute_host_hardware,
                link_class: n.link_class,
                link_speed_mbps: n.link_speed_mbps,
                rtt_ms_p50: lease_meta
                    .as_ref()
                    .and_then(|l| l.last_rtt_ms)
                    .unwrap_or_else(|| n.estimated_rtt_ms()),
                goodput_mbps: lease_meta
                    .as_ref()
                    .and_then(|l| l.capability.measured_goodput_mbps)
                    .unwrap_or_else(|| n.estimated_goodput_mbps()),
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
                lease_remaining_sec: lease_meta
                    .as_ref()
                    .map(|l| (l.expires_utc - Utc::now()).num_seconds().max(0))
                    .unwrap_or_else(|| {
                        if active {
                            (cfg.cluster.lease_ttl_ms / 1000) as i64
                        } else {
                            0
                        }
                    }),
                lease_ttl_sec: lease_meta.as_ref().map(|l| l.lease_ttl_sec),
                sync_coupling: lease_meta.as_ref().map(|l| l.sync_coupling),
                last_staleness_tau: async_tel_peer.per_node_last_tau.get(&n.node_id).copied(),
                coordinator_route_ip: lease_meta.and_then(|l| l.coordinator_route_ip),
                online: n.online,
                healthy: n.online,
            });
        }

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

        // Authoritative Shared Contract B: `contributingNodes` and `combinedVramMb` strictly
        // reflect `lease_registry.active_leases(now)` (+ local server node when contributing).
        // Passive unleased `host_contributions` appear ONLY in `configuredPendingNodes`.
        let now_snap = Utc::now();
        let active_leases = self.lease_registry.active_leases(now_snap);
        let mut contributing_nodes: Vec<ContributingGpuNode> = Vec::new();
        let mut leased_ids: BTreeSet<String> = BTreeSet::new();
        let mut leased_ips: BTreeSet<String> = BTreeSet::new();
        let async_tel = self.train_coordinator.async_telemetry_snapshot();
        let guard_snap = self.train_coordinator.monotonic_guard_snapshot();
        let bound_endpoints_snap = self
            .bound_endpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if cfg.cluster.effective_node_mode().is_server() && cfg.cluster.local_contributes_hardware() {
            let gpu_name = local
                .gpus
                .first()
                .map(|g| g.name.clone())
                .unwrap_or_default();
            let vram_total_mb = local.total_vram_mb();
            let vram_used_mb: u64 = local
                .gpus
                .iter()
                .map(|g| g.vram_total_mb.saturating_sub(g.vram_free_mb))
                .sum();
            leased_ids.insert(local.node_id.to_ascii_lowercase());
            if is_non_loopback_ip_str(&local.lan_ip) {
                leased_ips.insert(local.lan_ip.trim().to_string());
            }
            contributing_nodes.push(ContributingGpuNode {
                node_id: local.node_id.clone(),
                machine_name: cfg.machine_name.clone(),
                role: "server".to_string(),
                gpu_name,
                vram_total_mb,
                vram_used_mb,
                ram_total_mb: local.ram_total_mb,
                util_pct: 0.0,
                online: true,
                is_local_machine: true,
                link_class: Some(WireLinkClass::EthernetDirect),
                sync_coupling: Some(SyncCoupling::SynchronousWired),
                lease_ttl_sec: Some(cfg.cluster.lease_ttl_sec),
                parallelism_mode: train_opt.as_ref().and_then(|t| t.parallelism_mode.clone()),
                async_accepted_count: Some(async_tel.accepted_count),
                async_rejected_stale_count: Some(async_tel.rejected_stale_count),
                async_rejected_cosine_count: Some(async_tel.rejected_cosine_count),
                async_pending_count: Some(async_tel.pending_count),
                last_staleness_tau: async_tel.last_staleness_tau,
                delta_compression_ratio: async_tel.delta_compression_ratio,
                baseline_stack_sps: guard_snap.baseline_stack_sps,
                current_stack_sps: guard_snap.current_stack_sps,
                monotonic_speedup_pct: guard_snap.monotonic_speedup_pct,
                auto_rerouted_reason: guard_snap.auto_rerouted_reason.clone(),
                bound_coordinator_endpoints: bound_endpoints_snap.clone(),
            });
        }
        for lease in &active_leases {
            let lid = lease.node_id.to_ascii_lowercase();
            if leased_ids.contains(&lid) {
                continue;
            }
            leased_ids.insert(lid);
            if let Some(ref ip) = lease.observed_peer_ip {
                if is_non_loopback_ip_str(ip) {
                    leased_ips.insert(ip.trim().to_string());
                }
            }
            if is_non_loopback_ip_str(&lease.capability.preferred_ip) {
                leased_ips.insert(lease.capability.preferred_ip.trim().to_string());
            }
            let peer_guard = guard_snap.peers.get(&lease.node_id);
            contributing_nodes.push(ContributingGpuNode {
                node_id: lease.node_id.clone(),
                machine_name: if lease.capability.host_name.trim().is_empty() {
                    lease.node_id.clone()
                } else {
                    lease.capability.host_name.clone()
                },
                role: if lease.capability.role.trim().is_empty() {
                    "host".to_string()
                } else {
                    lease.capability.role.clone()
                },
                gpu_name: lease.capability.gpu_name.clone(),
                vram_total_mb: lease.capability.vram_total_mb,
                vram_used_mb: lease
                    .capability
                    .vram_total_mb
                    .saturating_sub(lease.capability.vram_free_mb),
                ram_total_mb: lease.capability.ram_total_mb,
                util_pct: lease.capability.gpu_util_pct,
                online: true,
                is_local_machine: lease.node_id == self.node_id,
                link_class: Some(lease.effective_link_class),
                sync_coupling: Some(lease.sync_coupling),
                lease_ttl_sec: Some(lease.lease_ttl_sec),
                parallelism_mode: train_opt.as_ref().and_then(|t| t.parallelism_mode.clone()),
                async_accepted_count: async_tel.per_node_accepted.get(&lease.node_id).copied(),
                async_rejected_stale_count: async_tel.per_node_rejected_stale.get(&lease.node_id).copied(),
                async_rejected_cosine_count: async_tel.per_node_rejected_cosine.get(&lease.node_id).copied(),
                async_pending_count: None,
                last_staleness_tau: async_tel.per_node_last_tau.get(&lease.node_id).copied(),
                delta_compression_ratio: async_tel.delta_compression_ratio,
                baseline_stack_sps: guard_snap.baseline_stack_sps,
                current_stack_sps: guard_snap.current_stack_sps,
                monotonic_speedup_pct: guard_snap.monotonic_speedup_pct,
                auto_rerouted_reason: peer_guard.and_then(|g| g.auto_rerouted_reason.clone()),
                bound_coordinator_endpoints: Vec::new(),
            });
        }
        let combined_vram_mb: u64 = contributing_nodes.iter().map(|n| n.vram_total_mb).sum();
        let configured_pending_nodes: Vec<ContributingGpuNode> = {
            let mut map = self
                .host_contributions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            map.retain(|_, entry| entry.expires_at_utc > now_snap);
            map.values()
                .filter(|c| {
                    let id_l = c.node.node_id.to_ascii_lowercase();
                    !leased_ids.contains(&id_l)
                        && !(is_non_loopback_ip_str(&c.lan_ip)
                            && leased_ips.contains(c.lan_ip.trim()))
                })
                .map(|c| c.node.clone())
                .collect()
        };
        let leases = self.lease_registry.all_leases();
        let inference_pool_mode = *self
            .inference_pool_mode
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut cluster_errors = self.lease_registry.cluster_errors();
        let (local_worker_phase, local_worker_error, _) = self
            .local_worker_phase
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let local_worker_work_unit = self
            .local_worker_work_unit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let local_worker_throughput = *self
            .local_worker_throughput
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        let orch_snap = self
            .inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|h| h.snapshot());
        if let Some(orch_err) = orch_snap
            .as_ref()
            .and_then(|s| s.last_error.as_ref())
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            if !cluster_errors.iter().any(|e| e.message == orch_err) {
                cluster_errors.push(ClusterErrorEntry {
                    node_id: self.node_id.clone(),
                    code: "inference_orchestrator_error".to_string(),
                    message: orch_err.to_string(),
                    observed_utc: now_snap,
                });
            }
        }
        let orchestrator_phase = orch_snap
            .as_ref()
            .map(|s| s.orchestrator_phase.clone())
            .unwrap_or_else(|| {
                if self.is_cluster_training_active() {
                    "training_paused".to_string()
                } else {
                    match inference_pool_mode {
                        InferencePoolMode::Solo => "solo",
                        InferencePoolMode::WiredRpc => "wired_rpc",
                        InferencePoolMode::SpeculativeDraft => "speculative_draft",
                        InferencePoolMode::ParallelSlots => "parallel_slots",
                        InferencePoolMode::Hybrid => "hybrid",
                    }
                    .to_string()
                }
            });
        let pipeline_stages = orch_snap
            .as_ref()
            .filter(|s| !s.pipeline_stages.is_empty())
            .map(|s| s.pipeline_stages.clone())
            .unwrap_or_else(|| {
                self.last_pipeline_stages
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            });
        let node_activities = orch_snap
            .as_ref()
            .filter(|s| !s.node_activities.is_empty())
            .map(|s| s.node_activities.clone())
            .unwrap_or_else(|| {
                self.last_node_activities
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            });
        let device_order = orch_snap
            .as_ref()
            .filter(|s| !s.device_order.is_empty())
            .map(|s| s.device_order.clone())
            .unwrap_or_else(|| {
                self.last_device_order
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            });
        let tensor_split = orch_snap
            .as_ref()
            .filter(|s| !s.tensor_split.is_empty())
            .map(|s| s.tensor_split.clone())
            .unwrap_or_else(|| {
                self.last_tensor_split
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            });
        let measured_tok_per_sec = orch_snap.as_ref().and_then(|s| s.measured_tok_per_sec);
        let speculative_accept_rate = orch_snap.as_ref().and_then(|s| s.speculative_accept_rate);
        let worker_conn = self
            .worker_control
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|wc| wc.connection_health_snapshot());
        let (
            connection_state,
            connection_error_kind,
            last_heartbeat_ack_utc,
            active_coordinator_url,
            known_coordinator_endpoints,
            consecutive_heartbeat_failures,
            last_self_heal_action,
        ) = if let Some(ch) = worker_conn {
            (
                ch.connection_state,
                ch.error_kind,
                ch.last_ack_utc.map(|t| t.to_rfc3339()),
                (!ch.active_coordinator_url.is_empty()).then_some(ch.active_coordinator_url),
                ch.known_coordinator_endpoints,
                ch.consecutive_failures,
                ch.last_self_heal_action,
            )
        } else if cfg.cluster.effective_node_mode().is_server() {
            (
                PeerConnectionState::Connected,
                ConnectionErrorKind::None,
                None,
                None,
                self.collect_advertised_coordinator_endpoints(
                    cfg.cluster.transport_mode.allows_wired_link_local(),
                ),
                0,
                None,
            )
        } else {
            let unpaired = cfg.lan_host.is_none() && cfg.cluster.manual_peer_ips.is_empty();
            (
                if unpaired {
                    PeerConnectionState::Unpaired
                } else {
                    PeerConnectionState::Disconnected
                },
                ConnectionErrorKind::None,
                None,
                None,
                Vec::new(),
                0,
                None,
            )
        };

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
            bound_coordinator_endpoints: bound_endpoints_snap,
            peers,
            contributing_nodes,
            configured_pending_nodes,
            combined_vram_mb,
            local_drives: local.storage_drives,
            drive_selection,
            active_plan: plan,
            telemetry,
            training: train_opt,
            leases,
            inference_pool_mode,
            force_pipeline_pool: cfg.cluster.force_pipeline_pool,
            orchestrator_phase,
            device_order,
            tensor_split,
            pipeline_stages,
            node_activities,
            measured_tok_per_sec,
            speculative_accept_rate,
            cluster_errors,
            local_worker_phase,
            local_worker_error,
            local_worker_work_unit,
            local_worker_throughput,
            connection_state,
            connection_error_kind,
            last_heartbeat_ack_utc,
            active_coordinator_url,
            known_coordinator_endpoints,
            consecutive_heartbeat_failures,
            last_self_heal_action,
            warnings,
            message: if active {
                format!("LAN Cluster active (epoch #{epoch}).")
            } else {
                "LAN Cluster daemon ready (standby).".to_string()
            },
        }
    }

    pub fn local_coordinator_capability(&self) -> ClusterNodeCapability {
        if let Some(overridden) = self
            .local_capability_override
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return overridden;
        }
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
            cfg.cluster.transport_mode,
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
        let engine_dir = self.config_store.resolve_engine_dir();
        let engine_manifest = self.model_relay.get_engine_bundle_manifest();
        let discovered_dirs = discover_local_llama_engine_dirs(Some(&engine_dir));
        let rpc_names: &[&str] = if cfg!(windows) {
            &["ggml-rpc-server.exe", "rpc-server.exe"]
        } else {
            &["ggml-rpc-server", "rpc-server"]
        };
        let llama_names: &[&str] = if cfg!(windows) {
            &["llama-server.exe"]
        } else {
            &["llama-server"]
        };
        let rpc_ready = resolve_rpc_server_exe(&engine_dir).is_file()
            || engine_manifest.as_ref().is_some_and(|m| m.has_rpc_server)
            || discovered_dirs
                .iter()
                .any(|d| dir_has_any_engine_exe(d, rpc_names));
        let llama_ready = resolve_llama_server_exe(&engine_dir).is_file()
            || engine_manifest.as_ref().is_some_and(|m| m.has_llama_server)
            || discovered_dirs
                .iter()
                .any(|d| dir_has_any_engine_exe(d, llama_names));
        cap.training_venv_ready = self.training_capable;
        cap.unsloth_available = self.training_capable;
        cap.llama_cpp_ready = llama_ready || rpc_ready;
        cap.rpc_server_ready = rpc_ready;
        let (phase, err, sync_pct) = self
            .local_worker_phase
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        cap.worker_phase = phase;
        cap.worker_error = err;
        cap.sync_progress_pct = sync_pct;
        cap.observed_steps_per_sec = *self
            .local_worker_throughput
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        cap
    }

    /// Resolves generalized active model sizing `(model_gguf_mb, model_layers, is_moe)` from
    /// real GGUF header metadata (when present in config or on disk) plus tag/size heuristics
    /// so ANY Mixture-of-Experts or dense model works without hardcoding model names.
    fn resolve_active_model_sizing(
        cfg: &crate::models::OfloConfig,
        model_tag: &str,
        model_digest: &str,
    ) -> (u64, Option<u32>, bool) {
        let arch_spec = ModelArchitectureSpec::infer_from_tag_and_bytes(
            model_tag,
            model_digest,
            cfg.active_model.size_bytes.max(0) as u64,
        );
        let gguf_hdr = cfg.active_model.gguf.clone().or_else(|| {
            cfg.active_model
                .gguf_paths
                .first()
                .and_then(|p| crate::gguf::read_gguf_header_from_path(std::path::Path::new(p)))
        });
        let model_layers = gguf_hdr
            .as_ref()
            .filter(|h| h.block_count > 0)
            .map(|h| h.block_count as u32);
        let is_moe = gguf_hdr
            .as_ref()
            .is_some_and(|h| h.expert_count > 1)
            || arch_spec.is_moe();
        // When single-shard GGUF tensor totals are known directly from the header, prefer exact
        // active tensor bytes (automatically excluding unused MTP/mmproj tensors).
        let model_gguf_mb = if cfg.active_model.gguf_paths.len() <= 1 {
            if let Some(ref h) = gguf_hdr {
                let active_bytes = h.routed_expert_bytes.saturating_add(h.non_expert_bytes);
                let active_mb = active_bytes / (1024 * 1024);
                if active_mb >= 512 {
                    active_mb
                } else {
                    arch_spec.effective_gguf_size_mb().max(512)
                }
            } else {
                arch_spec.effective_gguf_size_mb().max(512)
            }
        } else {
            arch_spec.effective_gguf_size_mb().max(512)
        };
        (model_gguf_mb, model_layers, is_moe)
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

        let model_tag = if !cfg.active_model.tag.trim().is_empty() {
            let live = cfg.active_model.tag.clone();
            *self
                .desired_model_tag
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(live.clone());
            live
        } else {
            self.desired_model_tag
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_default()
        };
        let model_digest = if !cfg.active_model.digest.trim().is_empty() {
            let live = cfg.active_model.digest.clone();
            *self
                .desired_model_digest
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(live.clone());
            live
        } else {
            self.desired_model_digest
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .unwrap_or_default()
        };
        let (model_gguf_mb, model_layers, is_moe) =
            Self::resolve_active_model_sizing(&cfg, &model_tag, &model_digest);
        let max_slots = cfg.slots.resolved_count.max(1) as u32;
        let ctx_size = cfg.slots.kv_per_slot_tokens.max(4096) as u32;
        let effective_kv = cfg.slots.effective_kv_cache_type();
        let kv_cache_mb = crate::strata::estimate_worker_kv_cache_mb(
            cfg.active_model.gguf.as_ref(),
            effective_kv,
            ctx_size,
            max_slots,
        );
        let token = self
            .pairing
            .get_expected_host_token()
            .unwrap_or_default();

        let draft_demoted = self.is_orchestrator_draft_demoted();
        let opts = InferencePoolOptions {
            force_pipeline_pool: cfg.cluster.force_pipeline_pool,
            draft_model_hint: cfg
                .cluster
                .draft_model_path
                .clone()
                .or_else(|| cfg.cluster.draft_model_tag.clone()),
            draft_demoted,
            model_layers,
            is_moe,
            kv_cache_type: Some(effective_kv.to_string()),
            gguf_header: cfg.active_model.gguf.clone(),
        };
        let plan = plan_inference_pool_with_options(
            self.lease_registry.current_epoch(),
            &primary_cap.preferred_ip,
            &token,
            &primary_cap,
            &remote_workers,
            &model_tag,
            &model_digest,
            model_gguf_mb,
            kv_cache_mb,
            max_slots,
            ctx_size,
            &opts,
        );

        *self
            .inference_pool_mode
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = plan.pool_mode;
        *self
            .last_pipeline_stages
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = plan.per_node_layers.clone();
        *self
            .last_node_activities
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = plan.node_activities.clone();
        *self
            .last_device_order
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = plan.device_order.clone();
        *self
            .last_tensor_split
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = plan.tensor_split.clone();

        if !self.is_cluster_training_active() && !self.is_inference_orchestrator_active() {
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

    pub fn is_inference_orchestrator_active(&self) -> bool {
        self.inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    pub fn is_orchestrator_draft_demoted(&self) -> bool {
        self.inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|h| h.is_draft_demoted())
    }

    /// Triggers asynchronous inference orchestration if the live orchestrator actor is attached.
    pub fn notify_inference_reconcile(&self, reason: TransitionReason) {
        if let Some(h) = self
            .inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            h.request_reconcile(reason);
        }
    }

    pub fn notify_orchestrator_training_started(&self) {
        if let Some(h) = self
            .inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            h.notify_training_started();
        }
    }

    /// Validates a standalone GGUF LoRA file (`GGUF` magic) and hot-reloads Phase 1 Strata inference
    /// via rollback-safe `switch_engine_atomic` before waking inference on `TrainingEnded`.
    pub async fn apply_verified_lora_and_reload(&self, gguf_lora_path: &Path) -> Result<(), String> {
        let meta = fs::metadata(gguf_lora_path)
            .map_err(|e| format!("GGUF LoRA missing at '{}': {e}", gguf_lora_path.display()))?;
        if meta.len() < 32 {
            return Err(format!("GGUF LoRA '{}' is truncated ({} bytes)", gguf_lora_path.display(), meta.len()));
        }
        let mut magic = [0u8; 4];
        {
            use std::io::Read;
            let mut fh = fs::File::open(gguf_lora_path)
                .map_err(|e| format!("Failed reading GGUF LoRA '{}': {e}", gguf_lora_path.display()))?;
            fh.read_exact(&mut magic)
                .map_err(|e| format!("Failed reading GGUF magic: {e}"))?;
        }
        if &magic != b"GGUF" {
            return Err(format!("File '{}' lacks valid GGUF header magic", gguf_lora_path.display()));
        }

        let cfg = self.config_store.load();
        if !cfg.cluster.training.strata.hot_reload_strata_inference {
            return Ok(());
        }
        let model_tag = cfg.active_model.tag.trim().to_string();
        if model_tag.is_empty() {
            return Ok(());
        }

        let engine_cfg_path = self.config_store.state_dir().join("engine-config.json");
        if engine_cfg_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&engine_cfg_path) {
                if let Ok(mut doc) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(obj) = doc.as_object_mut() {
                        obj.insert(
                            "loraPath".to_string(),
                            serde_json::Value::String(gguf_lora_path.to_string_lossy().into_owned()),
                        );
                        obj.insert("loraScale".to_string(), serde_json::json!(1.0));
                        let _ = fs::write(
                            &engine_cfg_path,
                            serde_json::to_string_pretty(&doc).unwrap_or_default(),
                        );
                    }
                }
            }
        }

        let catalog = crate::ollama::OllamaCatalogService::new(Arc::clone(&self.config_store));
        crate::engine::switch_engine_atomic(&self.config_store, &model_tag, None, &catalog, None)
            .await
            .map(|_| ())
    }

    pub fn notify_orchestrator_training_ended(&self) {
        if let Some(h) = self
            .inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            h.notify_training_ended();
        }
    }

    pub fn start_inference_orchestrator_actor(self: &Arc<Self>) -> tokio::task::JoinHandle<()> {
        let st_collect = Arc::clone(self);
        let st_train = Arc::clone(self);
        let st_assign = Arc::clone(self);
        let st_clear = Arc::clone(self);
        let st_ready = Arc::clone(self);
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .pool_max_idle_per_host(8)
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let hooks = Arc::new(LiveOrchestratorHooks {
            collect_fn: move || {
                let now = Utc::now();
                let cfg = st_collect.config_store.load();
                let primary_node = st_collect.local_coordinator_capability();
                let remote_workers: Vec<ClusterNodeCapability> = st_collect
                    .lease_registry
                    .active_leases(now)
                    .into_iter()
                    .filter(|l| l.node_id != st_collect.node_id)
                    .map(|l| l.capability)
                    .collect();
                let model_tag = if !cfg.active_model.tag.trim().is_empty() {
                    let live = cfg.active_model.tag.clone();
                    *st_collect
                        .desired_model_tag
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(live.clone());
                    live
                } else {
                    st_collect
                        .desired_model_tag
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                        .unwrap_or_default()
                };
                let model_digest = if !cfg.active_model.digest.trim().is_empty() {
                    let live = cfg.active_model.digest.clone();
                    *st_collect
                        .desired_model_digest
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(live.clone());
                    live
                } else {
                    st_collect
                        .desired_model_digest
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                        .unwrap_or_default()
                };
                let (model_gguf_mb, model_layers, is_moe) =
                    Self::resolve_active_model_sizing(&cfg, &model_tag, &model_digest);
                let router_url = st_collect
                    .router_push_url
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let router_base_url = router_url
                    .trim_end_matches("/internal/cluster/backends")
                    .to_string();
                let primary_max_slots = cfg.slots.resolved_count.max(1) as u32;
                let ctx_size = cfg.slots.kv_per_slot_tokens.max(4096) as u32;
                let effective_kv = cfg.slots.effective_kv_cache_type();
                let kv_cache_mb = crate::strata::estimate_worker_kv_cache_mb(
                    cfg.active_model.gguf.as_ref(),
                    effective_kv,
                    ctx_size,
                    primary_max_slots,
                );
                ReconcileInput {
                    cluster_epoch: st_collect.lease_registry.current_epoch(),
                    coordinator_ip: primary_node.preferred_ip.clone(),
                    auth_token: st_collect
                        .pairing
                        .get_expected_host_token()
                        .unwrap_or_default(),
                    primary_node,
                    remote_workers,
                    model_tag,
                    model_digest,
                    model_gguf_mb,
                    kv_cache_mb,
                    primary_max_slots,
                    ctx_size,
                    options: InferencePoolOptions {
                        force_pipeline_pool: cfg.cluster.force_pipeline_pool,
                        draft_model_hint: cfg
                            .cluster
                            .draft_model_path
                            .clone()
                            .or_else(|| cfg.cluster.draft_model_tag.clone()),
                        draft_demoted: st_collect.is_orchestrator_draft_demoted(),
                        model_layers,
                        is_moe,
                        kv_cache_type: Some(effective_kv.to_string()),
                        gguf_header: cfg.active_model.gguf.clone(),
                    },
                    training_active: st_collect.is_cluster_training_active(),
                    router_base_url,
                    state_dir: st_collect.config_store.state_dir().to_path_buf(),
                    engine_dir: st_collect.config_store.resolve_engine_dir(),
                }
            },
            training_fn: move || st_train.is_cluster_training_active(),
            assign_fn: move |plan: &InferencePoolPlan| {
                *st_assign
                    .inference_pool_mode
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = plan.pool_mode;
                *st_assign
                    .last_pipeline_stages
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = plan.per_node_layers.clone();
                *st_assign
                    .last_node_activities
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = plan.node_activities.clone();
                *st_assign
                    .last_device_order
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = plan.device_order.clone();
                *st_assign
                    .last_tensor_split
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = plan.tensor_split.clone();
                if !st_assign.is_cluster_training_active() {
                    let ep = st_assign.lease_registry.current_epoch();
                    for a in &plan.assignments {
                        if a.node_id != st_assign.node_id {
                            let _ = st_assign.lease_registry.assign_work_unit(
                                &a.node_id,
                                TrainingTier::SoloExcluded,
                                a.role,
                                Some(format!("inf-ep{ep}")),
                                a.work_unit.clone(),
                            );
                        }
                    }
                    st_assign.worker_wake_notify.notify_waiters();
                }
            },
            clear_fn: move || {
                let now = Utc::now();
                for lease in st_clear.lease_registry.active_leases(now) {
                    if lease.node_id != st_clear.node_id
                        && matches!(
                            lease.assigned_work_unit,
                            WorkUnitSpec::RpcBackbone { .. }
                                | WorkUnitSpec::SlotWorker { .. }
                                | WorkUnitSpec::DraftHelper { .. }
                        )
                    {
                        let _ = st_clear.lease_registry.assign_work_unit(
                            &lease.node_id,
                            TrainingTier::SoloExcluded,
                            InferenceRole::Offline,
                            None,
                            WorkUnitSpec::Standby,
                        );
                    }
                }
            },
            rpc_ready_fn: {
                let st_rpc = Arc::clone(&st_ready);
                move |node_ids: &[String]| {
                    let leases = st_rpc.lease_registry.active_leases(Utc::now());
                    node_ids.iter().all(|nid| {
                        leases.iter().any(|l| {
                            l.node_id == *nid
                                && l.capability.worker_phase == WorkerPhase::RpcServing
                        })
                    })
                }
            },
            draft_ready_fn: move |node_ids: &[String]| {
                let leases = st_ready.lease_registry.active_leases(Utc::now());
                node_ids.iter().all(|nid| {
                    leases.iter().any(|l| {
                        l.node_id == *nid
                            && l.capability.worker_phase == WorkerPhase::SlotServing
                    })
                })
            },
            http,
        });
        let (handle, join) = InferenceOrchestratorActor::spawn(
            hooks,
            Duration::from_millis(6_000),
            Duration::from_millis(8_000),
        );
        *self
            .inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(handle);
        join
    }

    /// Serializes and coalesces router backend pushes using a monotonic generation counter so
    /// bursty heartbeats or overlapping state transitions never deliver stale payloads out of order.
    pub async fn flush_coalesced_router_push(&self, payload: RouterBackendsPushPayload) -> bool {
        let generation = self
            .router_push_gen
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1;
        {
            let mut pending = self
                .router_push_pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if pending
                .as_ref()
                .is_none_or(|(prev_gen, _)| generation >= *prev_gen)
            {
                *pending = Some((generation, payload));
            }
        }

        let _serial = self.router_push_lock.lock().await;
        let mut last_ok = false;
        loop {
            let next = self
                .router_push_pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            let Some((pending_gen, next_payload)) = next else {
                break;
            };
            let last_sent = self
                .router_push_last_sent_gen
                .load(std::sync::atomic::Ordering::Acquire);
            if pending_gen <= last_sent {
                continue;
            }
            let url = self
                .router_push_url
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if url.trim().is_empty() {
                self.router_push_last_sent_gen
                    .store(pending_gen, std::sync::atomic::Ordering::Release);
                return false;
            }
            last_ok = shared_router_push_client()
                .post(&url)
                .json(&next_payload)
                .send()
                .await
                .is_ok_and(|r| r.status().is_success());
            self.router_push_last_sent_gen
                .store(pending_gen, std::sync::atomic::Ordering::Release);
        }
        last_ok
    }

    pub async fn push_inference_pool_to_router(&self) -> bool {
        self.notify_inference_reconcile(TransitionReason::LeaseChanged);
        let payload = self.recompute_inference_pool_payload(Utc::now());
        self.flush_coalesced_router_push(payload).await
    }

    pub fn register_engine_bundle_for_relay(self: &Arc<Self>) {
        let st = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let engine_dir = st.config_store.resolve_engine_dir();
            let search_dirs = discover_local_llama_engine_dirs(Some(&engine_dir));
            let _ = st.model_relay.build_or_refresh_engine_bundle(&search_dirs);
        });
    }

    pub fn register_active_model_for_relay(self: &Arc<Self>) {
        // Always refresh LAN engine binary bundle on the blocking threadpool (non-fatal if absent).
        self.register_engine_bundle_for_relay();

        let cfg = self.config_store.load();
        let tag = cfg.active_model.tag.trim().to_string();
        let digest = cfg.active_model.digest.trim().to_string();
        let ollama_gguf_paths: Vec<PathBuf> = cfg
            .active_model
            .gguf_paths
            .iter()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .collect();
        let training_dir = self.config_store.resolve_training_dir(Some(&cfg));
        let training_gguf_shards = discover_local_training_gguf_shards(&training_dir);

        if tag.is_empty() && ollama_gguf_paths.is_empty() && training_gguf_shards.is_empty() {
            return;
        }
        if !tag.is_empty() {
            *self.desired_model_tag.lock().unwrap_or_else(|e| e.into_inner()) = Some(tag.clone());
        }
        if !digest.is_empty() {
            *self.desired_model_digest.lock().unwrap_or_else(|e| e.into_inner()) = Some(digest.clone());
        }
        if ollama_gguf_paths.is_empty() && training_gguf_shards.is_empty() {
            return;
        }
        let st = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            let explicit_dig = if digest.is_empty() { None } else { Some(digest.as_str()) };
            let mut registered_primary = false;
            if !ollama_gguf_paths.is_empty() {
                if let Ok(manifest) = st.model_relay.register_gguf_shards(
                    &tag,
                    explicit_dig,
                    &ollama_gguf_paths,
                ) {
                    *st.desired_model_digest.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(manifest.digest);
                    registered_primary = true;
                }
            }
            if !training_gguf_shards.is_empty() {
                let train_dig = if registered_primary { None } else { explicit_dig };
                let train_tag = if tag.is_empty() { "local-training-gguf" } else { tag.as_str() };
                if let Ok(manifest) = st.model_relay.register_gguf_shards(
                    train_tag,
                    train_dig,
                    &training_gguf_shards,
                ) {
                    if !registered_primary {
                        *st.desired_model_digest.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(manifest.digest);
                    }
                }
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
        let mut coord = self
            .paired_coordinator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        // Overlay live WorkerAgent state when attached (so /oflo/node/status reflects live pairing).
        let live_wc = self
            .worker_control
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let live_conn_health = live_wc.as_ref().map(|wc| wc.connection_health_snapshot());
        let (live_worker_phase, live_worker_error, live_work_unit) = if let Some(ref wc) = live_wc {
            let (phase, err, _pct, wu, coord_url) = wc.live_appliance_snapshot();
            if !coord_url.trim().is_empty() {
                if let Some(host_part) = coord_url
                    .trim_start_matches("http://")
                    .trim_start_matches("https://")
                    .split('/')
                    .next()
                {
                    let ip_only = host_part.split(':').next().unwrap_or("");
                    if !ip_only.is_empty() {
                        coord.paired = true;
                        coord.ip = ip_only.to_string();
                        if coord.host_name.is_empty() {
                            coord.host_name = ip_only.to_string();
                        }
                    }
                }
            }
            if let Some(ref ch) = live_conn_health {
                if let Some(ack) = ch.last_ack_utc {
                    coord.last_seen_utc = Some(ack.to_rfc3339());
                }
            }
            (Some(phase), err, Some(wu))
        } else {
            let (phase, err, _) = self
                .local_worker_phase
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let wu = self
                .local_worker_work_unit
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            (Some(phase), err, wu)
        };

        let local_wlc = local
            .lan_ip
            .trim()
            .parse::<IpAddr>()
            .map(|ip| lan_policy::classify_wire_link_class(ip, local.link_class))
            .unwrap_or(match local.link_class {
                LinkClass::WiredEthernet => WireLinkClass::EthernetSwitch,
                LinkClass::Wifi => WireLinkClass::LanWifi,
                _ => WireLinkClass::EthernetDirect,
            });
        let effective_lease_ttl = crate::cluster::lease::resolve_lease_ttl_for_link(
            local_wlc,
            Some(cfg.cluster.lease_ttl_sec),
            cfg.cluster.lease_ttl_sec,
        );
        let (live_sync_coupling, live_async_replica) = match live_work_unit.as_ref() {
            Some(WorkUnitSpec::TrainShard {
                sync_coupling,
                async_replica,
                ..
            }) => (Some(*sync_coupling), Some(*async_replica)),
            Some(WorkUnitSpec::TrainEvalOffload { .. }) => {
                (Some(SyncCoupling::Tier3Offload), Some(false))
            }
            Some(WorkUnitSpec::TrainPipelineStage { .. }) => {
                (Some(SyncCoupling::SynchronousWired), Some(false))
            }
            _ => {
                if local_wlc == WireLinkClass::LanWifi {
                    (Some(SyncCoupling::BoundedAsyncWifi), Some(false))
                } else {
                    (None, None)
                }
            }
        };
        let train_snap = self.cluster_training_status_snapshot();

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
                sync_coupling: live_sync_coupling,
                async_replica: live_async_replica,
                lease_ttl_sec: Some(effective_lease_ttl),
                last_staleness_tau: train_snap.last_staleness_tau,
                delta_compression_ratio: train_snap.delta_compression_ratio,
            })
        };

        let (
            node_conn_state,
            node_err_kind,
            node_last_ack_utc,
            node_active_coord_url,
            node_known_coord_eps,
            node_consec_failures,
            node_self_heal_action,
            node_live_rtt_ms,
        ) = if let Some(ref ch) = live_conn_health {
            (
                ch.connection_state,
                ch.error_kind,
                ch.last_ack_utc.map(|t| t.to_rfc3339()),
                (!ch.active_coordinator_url.is_empty()).then(|| ch.active_coordinator_url.clone()),
                ch.known_coordinator_endpoints.clone(),
                ch.consecutive_failures,
                ch.last_self_heal_action.clone(),
                ch.last_rtt_ms,
            )
        } else if !coord.paired {
            (
                PeerConnectionState::Unpaired,
                ConnectionErrorKind::None,
                None,
                None,
                Vec::new(),
                0,
                None,
                None,
            )
        } else if matches!(live_worker_phase, Some(WorkerPhase::OfflineSolo)) {
            (
                PeerConnectionState::Disconnected,
                ConnectionErrorKind::NetworkUnreachable,
                None,
                None,
                Vec::new(),
                1,
                None,
                None,
            )
        } else {
            (
                PeerConnectionState::Connecting,
                ConnectionErrorKind::None,
                None,
                None,
                Vec::new(),
                0,
                None,
                None,
            )
        };

        let operating_state = match active_lease.as_ref().map(|l| l.role.as_str()) {
            Some("Backbone") => "ActiveBackbone",
            Some("ElasticHelper") => "ElasticHelper",
            _ => match node_conn_state {
                PeerConnectionState::Disconnected | PeerConnectionState::AuthRejected
                    if coord.paired =>
                {
                    "Offline"
                }
                PeerConnectionState::Reconnecting if coord.paired => "Standby",
                _ => "Ready",
            },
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
        let coord_ip_label = coord.ip.clone();
        let coord_paired = coord.paired;
        let coord_route_ip = (!coord_ip_label.trim().is_empty()).then(|| coord_ip_label.clone());
        let goodput_mbps = Some(local.estimated_goodput_mbps()).filter(|v| v.is_finite() && *v > 0.0);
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
                rtt_ms: node_live_rtt_ms,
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
            worker_phase: live_worker_phase,
            worker_error: live_worker_error,
            coordinator_route_ip: coord_route_ip,
            lease_ttl_sec: effective_lease_ttl,
            sync_coupling: live_sync_coupling,
            async_replica: live_async_replica,
            last_staleness_tau: train_snap.last_staleness_tau,
            delta_compression_ratio: train_snap.delta_compression_ratio,
            monotonic_speedup_pct: train_snap.monotonic_speedup_pct,
            goodput_mbps,
            auto_rerouted_reason: train_snap.auto_rerouted_reason,
            connection_state: node_conn_state,
            connection_error_kind: node_err_kind,
            last_heartbeat_ack_utc: node_last_ack_utc,
            active_coordinator_url: node_active_coord_url,
            known_coordinator_endpoints: node_known_coord_eps,
            consecutive_heartbeat_failures: node_consec_failures,
            last_self_heal_action: node_self_heal_action,
            status_message: match node_conn_state {
                PeerConnectionState::Connected => {
                    format!("Connected to Main Server PC ({coord_ip_label})")
                }
                PeerConnectionState::Reconnecting => {
                    format!("Reconnecting to Main Server PC ({coord_ip_label})...")
                }
                PeerConnectionState::Disconnected if coord_paired => {
                    format!("Main Server PC unreachable ({coord_ip_label}) — self-healing...")
                }
                PeerConnectionState::AuthRejected => {
                    "Pairing token rejected by Main Server PC — re-pair required.".to_string()
                }
                _ => "OfloNode cluster appliance daemon online.".to_string(),
            },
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
    guard_cluster_req_scoped(state, remote_ip, headers, AuthScope::CoordinatorIngress)
}

fn guard_cluster_req_scoped(
    state: &ClusterSupervisorState,
    remote_ip: IpAddr,
    headers: &HeaderMap,
    scope: AuthScope,
) -> Result<(), Response> {
    let norm_ip = lan_policy::normalize_ip(remote_ip);
    if lan_policy::is_loopback(norm_ip) {
        return Ok(());
    }
    let cfg = state.config_store.load();
    let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
    let has_ll = if allow_ll && lan_policy::is_rfc3927_link_local(norm_ip) {
        state.has_physical_wired_link_local_nic()
    } else {
        false
    };
    if scope == AuthScope::WorkerWake {
        let allowed_ip = lan_policy::is_trusted_lan_or_loopback(norm_ip)
            || (allow_ll
                && has_ll
                && lan_policy::is_trusted_cluster_lan_ip(norm_ip, LinkClass::WiredEthernet));
        if !allowed_ip {
            return Err((
                StatusCode::FORBIDDEN,
                Json(json!({ "ok": false, "error": "forbidden_ip" })),
            )
                .into_response());
        }
        let provided = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
            .map(str::trim)
            .unwrap_or("");
        if provided.is_empty() {
            return Err((
                StatusCode::UNAUTHORIZED,
                Json(json!({ "ok": false, "error": "bearer_token_required" })),
            )
                .into_response());
        }
        if !state.pairing.validate_cluster_bearer_token(provided, true) {
            return Err((
                StatusCode::UNAUTHORIZED,
                Json(json!({ "ok": false, "error": "invalid_bearer_token" })),
            )
                .into_response());
        }
        return Ok(());
    }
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
        .route(
            "/oflo/cluster/worker/drain-inference",
            post(handle_cluster_worker_drain_inference),
        )
        .route(
            "/oflo/cluster/worker/restore-inference",
            post(handle_cluster_worker_restore_inference),
        )
        .route(
            "/oflo/cluster/worker/status",
            get(handle_cluster_worker_status),
        )
        .route("/oflo/cluster/config", post(handle_cluster_config_patch))
        .route(
            "/oflo/cluster/network/refresh",
            post(handle_cluster_network_refresh),
        )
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
            "/oflo/cluster/engine-bundle/manifest",
            get(handle_engine_bundle_manifest),
        )
        .route(
            "/oflo/cluster/engine-bundle/archive",
            get(handle_engine_bundle_archive),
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
            "/oflo/cluster/train/session/end",
            post(handle_train_session_end),
        )
        .route(
            "/oflo/cluster/train/session-end",
            post(handle_train_session_end),
        )
        .route(
            "/oflo/cluster/train/prewarm",
            post(handle_train_prewarm),
        )
        .route(
            "/oflo/cluster/train/rounds/begin",
            post(handle_train_round_begin)
                .layer(axum::extract::DefaultBodyLimit::max(DEFAULT_CLUSTER_BODY_LIMIT_BYTES)),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/shard/{node_id}",
            get(handle_train_round_shard),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/shard/{node_id}/file",
            get(handle_train_round_shard_file),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/delta",
            post(handle_train_round_delta)
                .layer(axum::extract::DefaultBodyLimit::max(MAX_CLUSTER_DELTA_BYTES)),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/barrier",
            get(handle_train_round_barrier),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/demote",
            post(handle_train_round_demote),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/checkpoint",
            post(handle_train_round_checkpoint_upload)
                .get(handle_train_round_checkpoint_download)
                .layer(axum::extract::DefaultBodyLimit::max(MAX_CLUSTER_DELTA_BYTES)),
        )
        .route(
            "/oflo/cluster/train/rounds/{round}/workunits",
            get(handle_train_round_workunits),
        )
        .route(
            "/oflo/cluster/train/workunits/enqueue",
            post(handle_train_workunit_enqueue),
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
        // Paired LAN/Ethernet-Direct remote OfloNode auto-update endpoints (authenticated via paired Bearer token)
        .route("/oflo/node/update/status", get(handle_node_update_status))
        .route(
            "/oflo/node/update/push",
            post(handle_node_update_push)
                .layer(axum::extract::DefaultBodyLimit::max(MAX_NODE_UPDATE_PUSH_BYTES)),
        )
        // Native Rust backend control/supervision routes on :11438
        .route("/oflo/backend/telemetry", get(handle_backend_telemetry))
        .route(
            "/oflo/backend/training/logs",
            get(handle_backend_training_logs),
        )
        .route(
            "/oflo/backend/training/supervisor/start",
            post(handle_backend_training_supervisor_start),
        )
        .route(
            "/oflo/backend/training/supervisor/stop",
            post(handle_backend_training_supervisor_stop),
        )
        .layer(axum::extract::DefaultBodyLimit::max(DEFAULT_CLUSTER_BODY_LIMIT_BYTES))
        .with_state(state)
}

fn build_bound_listener_meta(
    local_addr: SocketAddr,
    preferred_nic: Option<&str>,
) -> BoundListenerMeta {
    let ip = lan_policy::normalize_ip(local_addr.ip());
    if lan_policy::is_loopback(ip) {
        return BoundListenerMeta {
            local_ip: ip,
            port: local_addr.port(),
            link_class: LinkClass::Loopback,
            wire_link_class: WireLinkClass::EthernetDirect,
            adapter_name: "loopback".to_string(),
            is_link_local: false,
        };
    }
    let ifaces =
        lan_policy::get_local_cluster_interfaces(ClusterTransportMode::Auto, preferred_nic);
    if let IpAddr::V4(v4) = ip {
        if let Some(cif) = ifaces.iter().find(|c| c.iface.address == v4) {
            return BoundListenerMeta {
                local_ip: ip,
                port: local_addr.port(),
                link_class: cif.iface.link_class,
                wire_link_class: lan_policy::classify_wire_link_class(ip, cif.iface.link_class),
                adapter_name: cif.adapter_name.clone(),
                is_link_local: cif.is_link_local,
            };
        }
    }
    BoundListenerMeta {
        local_ip: ip,
        port: local_addr.port(),
        link_class: LinkClass::Unknown,
        wire_link_class: WireLinkClass::LanWifi,
        adapter_name: String::new(),
        is_link_local: lan_policy::is_rfc3927_link_local(ip),
    }
}

/// Conservative end-to-end link classification: downgrades to the weaker of listener NIC and peer NIC.
pub fn min_wire_link_class(listener: WireLinkClass, peer: WireLinkClass) -> WireLinkClass {
    listener.min_conservative(peer)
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
    let cfg_now = state.config_store.load();
    let meta = build_bound_listener_meta(local_addr, cfg_now.cluster.preferred_nic_name.as_deref());
    *state
        .bound_endpoints
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = vec![meta.clone()];

    if port != 0
        && cfg_now.cluster.effective_node_mode().is_server()
        && state.model_relay.get_engine_bundle_manifest().is_none()
    {
        state.register_engine_bundle_for_relay();
    }

    let (tx, mut rx) = oneshot::channel::<()>();
    if cfg_now.cluster.effective_node_mode().is_server() {
        let _orch_join = state.start_inference_orchestrator_actor();
        state.notify_inference_reconcile(TransitionReason::Startup);
    }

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
        .layer(Extension(meta))
        .into_make_service_with_connect_info::<SocketAddr>();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = (&mut rx).await;
            })
            .await;
        reaper_task.abort();
        let _ = state.stop_worker_runtime().await;
        let _ = state.stop_container_training("daemon_shutdown", None).await;
    });

    Ok((local_addr, tx, handle))
}

/// Starts `:11438` bound simultaneously to all trusted private wired + Wi-Fi NICs + `127.0.0.1`
/// (enforcing private NIC binding without exposing public/Tailscale interfaces) and attaches
/// socket-ground-truth `Extension(BoundListenerMeta)` to every per-NIC listener.
fn bind_reusable_tcp_listener(addr: SocketAddr) -> std::io::Result<tokio::net::TcpListener> {
    let domain = match addr {
        SocketAddr::V4(_) => socket2::Domain::IPV4,
        SocketAddr::V6(_) => socket2::Domain::IPV6,
    };
    let sock = socket2::Socket::new(domain, socket2::Type::STREAM, Some(socket2::Protocol::TCP))?;
    let _ = sock.set_reuse_address(true);
    let _ = sock.set_tcp_nodelay(true);
    sock.bind(&addr.into())?;
    sock.listen(1024)?;
    sock.set_nonblocking(true)?;
    let std_listener: std::net::TcpListener = sock.into();
    tokio::net::TcpListener::from_std(std_listener)
}

struct ActiveBoundListener {
    shutdown_tx: tokio::sync::watch::Sender<bool>,
    handle: tokio::task::JoinHandle<()>,
    meta: BoundListenerMeta,
}

fn spawn_bound_axum_listener(
    state: Arc<ClusterSupervisorState>,
    listener: tokio::net::TcpListener,
    meta: BoundListenerMeta,
    mut parent_shutdown_rx: tokio::sync::watch::Receiver<bool>,
) -> ActiveBoundListener {
    let (local_tx, mut local_rx) = tokio::sync::watch::channel(false);
    let app = build_cluster_router(state)
        .layer(Extension(meta.clone()))
        .into_make_service_with_connect_info::<SocketAddr>();
    let handle = tokio::spawn(async move {
        let nodelay_listener = listener.tap_io(|stream| {
            let _ = stream.set_nodelay(true);
        });
        let _ = axum::serve(nodelay_listener, app)
            .with_graceful_shutdown(async move {
                tokio::select! {
                    _ = parent_shutdown_rx.wait_for(|&v| v) => {}
                    _ = local_rx.wait_for(|&v| v) => {}
                }
            })
            .await;
    });
    ActiveBoundListener {
        shutdown_tx: local_tx,
        handle,
        meta,
    }
}

fn publish_active_bound_endpoints(
    state: &ClusterSupervisorState,
    active_map: &std::collections::HashMap<IpAddr, ActiveBoundListener>,
) {
    let mut metas: Vec<BoundListenerMeta> = active_map.values().map(|e| e.meta.clone()).collect();
    metas.sort_by(|a, b| {
        let a_lo = lan_policy::is_loopback(a.local_ip);
        let b_lo = lan_policy::is_loopback(b.local_ip);
        a_lo.cmp(&b_lo)
            .then_with(|| b.link_class.priority_rank().cmp(&a.link_class.priority_rank()))
            .then_with(|| a.is_link_local.cmp(&b.is_link_local))
            .then_with(|| a.local_ip.to_string().cmp(&b.local_ip.to_string()))
    });
    *state
        .bound_endpoints
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = metas;
    state.refresh_local_network_profile();
}

/// Multi-bind `:11438` Cluster Daemon startup with self-healing NIC lifecycle reconciliation:
/// binds every trusted LAN/Ethernet/Wi-Fi IP + `127.0.0.1`, prunes vanished NICs cleanly,
/// detects and immediately rebinds dead listeners or hot-plugged NICs (Ethernet cable plug/unplug,
/// Wi-Fi reconnect, sleep/wake), and reacts immediately to `/oflo/cluster/network/refresh`.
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
        match bind_reusable_tcp_listener(SocketAddr::new(ip, port)) {
            Ok(l) => {
                addrs.push(l.local_addr()?);
                listeners.push(l);
            }
            Err(_) if !lan_policy::is_loopback(ip) => {
                // Non-fatal if a secondary LAN IP disappears transiently; loopback stays bound
                // and the self-healing NIC reconciler will bind it as soon as it becomes ready.
            }
            Err(e) => return Err(e),
        }
    }
    if listeners.is_empty() {
        let l = bind_reusable_tcp_listener(SocketAddr::new(
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            port,
        ))?;
        addrs.push(l.local_addr()?);
        listeners.push(l);
    }
    if let Some(first) = addrs.first() {
        *state.bound_port.lock().unwrap_or_else(|e| e.into_inner()) = first.port();
    }

    let cfg_now = state.config_store.load();
    let listener_metas: Vec<BoundListenerMeta> = addrs
        .iter()
        .map(|&a| build_bound_listener_meta(a, cfg_now.cluster.preferred_nic_name.as_deref()))
        .collect();
    *state
        .bound_endpoints
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = listener_metas.clone();

    if cfg_now.cluster.effective_node_mode().is_server()
        && state.model_relay.get_engine_bundle_manifest().is_none()
    {
        state.register_engine_bundle_for_relay();
    }

    let (tx, rx) = oneshot::channel::<()>();
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        let _ = rx.await;
        let _ = shutdown_tx.send(true);
    });

    if cfg_now.cluster.effective_node_mode().is_server() {
        let _orch_join = state.start_inference_orchestrator_actor();
        state.notify_inference_reconcile(TransitionReason::Startup);
    }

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

    let active_listeners: Arc<tokio::sync::Mutex<std::collections::HashMap<IpAddr, ActiveBoundListener>>> =
        Arc::new(tokio::sync::Mutex::new(std::collections::HashMap::new()));
    {
        let mut map = active_listeners.lock().await;
        for (listener, meta) in listeners.into_iter().zip(listener_metas) {
            let norm_ip = lan_policy::normalize_ip(meta.local_ip);
            let entry = spawn_bound_axum_listener(
                Arc::clone(&state),
                listener,
                meta,
                shutdown_rx.clone(),
            );
            map.insert(norm_ip, entry);
        }
        publish_active_bound_endpoints(&state, &map);
    }

    let actual_port = addrs.first().map(|a| a.port()).unwrap_or(port);
    let enable_nic_hot_bind = actual_port > 0
        && !bind_ips.iter().any(|ip| ip.is_unspecified())
        && (bind_ips.len() > 1 || bind_ips.iter().any(|ip| !lan_policy::is_loopback(*ip)));

    let nic_watcher_task = if enable_nic_hot_bind {
        let watch_state = Arc::clone(&state);
        let watch_map = Arc::clone(&active_listeners);
        let mut watch_sr = shutdown_rx.clone();
        Some(tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(3));
            interval.tick().await; // skip immediate first tick
            loop {
                tokio::select! {
                    _ = watch_sr.wait_for(|&v| v) => break,
                    _ = interval.tick() => {}
                    _ = watch_state.network_refresh_notify.notified() => {}
                }
                if *watch_sr.borrow() {
                    break;
                }
                let cfg = watch_state.config_store.load();
                let ifaces = lan_policy::get_local_cluster_interfaces(
                    ClusterTransportMode::Auto,
                    cfg.cluster.preferred_nic_name.as_deref(),
                );
                let desired_non_loopback: std::collections::HashSet<IpAddr> = ifaces
                    .iter()
                    .map(|cif| IpAddr::V4(cif.iface.address))
                    .collect();

                let mut map = watch_map.lock().await;
                let mut changed = false;

                // 1. Prune vanished non-loopback NICs OR dead/finished listeners so stale/broken
                //    sockets are never stuck forever in bound_endpoints.
                let stale_or_dead: Vec<IpAddr> = map
                    .iter()
                    .filter(|(ip, entry)| {
                        entry.handle.is_finished()
                            || (!lan_policy::is_loopback(**ip) && !desired_non_loopback.contains(ip))
                    })
                    .map(|(ip, _)| *ip)
                    .collect();
                for dead_ip in stale_or_dead {
                    if let Some(removed) = map.remove(&dead_ip) {
                        let _ = removed.shutdown_tx.send(true);
                        removed.handle.abort();
                        changed = true;
                    }
                }

                // 2. Ensure loopback + every currently active trusted NIC IP has a live listener.
                let mut desired_all: Vec<IpAddr> = desired_non_loopback.into_iter().collect();
                let lo = IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
                if !desired_all.contains(&lo) {
                    desired_all.push(lo);
                }
                for ip in desired_all {
                    if map.contains_key(&ip) {
                        continue;
                    }
                    if let Ok(listener) = bind_reusable_tcp_listener(SocketAddr::new(ip, actual_port))
                    {
                        if let Ok(local_addr) = listener.local_addr() {
                            let meta = build_bound_listener_meta(
                                local_addr,
                                cfg.cluster.preferred_nic_name.as_deref(),
                            );
                            let entry = spawn_bound_axum_listener(
                                Arc::clone(&watch_state),
                                listener,
                                meta,
                                watch_sr.clone(),
                            );
                            map.insert(ip, entry);
                            changed = true;
                        }
                    }
                }

                if changed {
                    publish_active_bound_endpoints(&watch_state, &map);
                    // Also wake any attached local WorkerAgent so it re-ranks routes immediately.
                    if let Some(wc) = watch_state
                        .worker_control
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                    {
                        wc.refresh_network();
                    }
                }
            }
        }))
    } else {
        None
    };

    let mut shutdown_wait = shutdown_rx;
    let handle = tokio::spawn(async move {
        let _ = shutdown_wait.wait_for(|&v| v).await;
        if let Some(wt) = nic_watcher_task {
            wt.abort();
        }
        let entries: Vec<ActiveBoundListener> = {
            let mut map = active_listeners.lock().await;
            map.drain().map(|(_, v)| v).collect()
        };
        for entry in entries {
            let _ = entry.shutdown_tx.send(true);
            let _ = entry.handle.await;
        }
        reaper_task.abort();
        let _ = state.stop_worker_runtime().await;
        let _ = state.stop_container_training("daemon_shutdown", None).await;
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
    static PROBE_BUF: std::sync::OnceLock<axum::body::Bytes> = std::sync::OnceLock::new();
    let payload = PROBE_BUF
        .get_or_init(|| axum::body::Bytes::from(vec![0x5Au8; 8 * 1024 * 1024]))
        .slice(..size);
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
    st.register_active_model_for_relay();
    st.notify_inference_reconcile(TransitionReason::ModelChanged);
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
    let mut snap = st.cluster_training_status_snapshot();
    if !snap.active && st.train_coordinator.has_active_round() {
        snap.active = true;
    }
    let ema = st.train_coordinator.ema_snapshot();
    let local_cap = st.local_coordinator_capability();
    let local_throughput = *st
        .local_worker_throughput
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut val = serde_json::to_value(&snap).unwrap_or_else(|_| json!({}));
    if let Some(arr) = val.get_mut("participants").and_then(Value::as_array_mut) {
        for item in arr.iter_mut() {
            let Some(obj) = item.as_object_mut() else {
                continue;
            };
            let node_id = obj
                .get("nodeId")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if node_id.is_empty() {
                continue;
            }
            if node_id == st.node_id {
                let metric = ema
                    .get(&node_id)
                    .copied()
                    .or(local_throughput)
                    .or(local_cap.observed_steps_per_sec);
                let local_tier = st
                    .train_coordinator
                    .get_shard(snap.current_round, &node_id)
                    .map(|s| s.participant.fit.tier)
                    .unwrap_or(TrainingTier::FullGpu);
                obj.insert(
                    "workerPhase".to_string(),
                    serde_json::to_value(local_cap.worker_phase).unwrap_or(Value::Null),
                );
                obj.insert(
                    "workerError".to_string(),
                    serde_json::to_value(&local_cap.worker_error).unwrap_or(Value::Null),
                );
                obj.insert(
                    "throughputMetric".to_string(),
                    serde_json::to_value(metric).unwrap_or(Value::Null),
                );
                obj.insert(
                    "assignedTrainingTier".to_string(),
                    serde_json::to_value(local_tier).unwrap_or(Value::Null),
                );
                obj.insert("role".to_string(), json!(local_cap.role));
                obj.insert(
                    "tier".to_string(),
                    serde_json::to_value(local_tier).unwrap_or(Value::Null),
                );
            } else if let Some(lease) = st.lease_registry.get_lease(&node_id) {
                let metric = ema
                    .get(&node_id)
                    .copied()
                    .or(lease.capability.observed_steps_per_sec);
                obj.insert(
                    "workerPhase".to_string(),
                    serde_json::to_value(lease.capability.worker_phase).unwrap_or(Value::Null),
                );
                obj.insert(
                    "workerError".to_string(),
                    serde_json::to_value(&lease.capability.worker_error).unwrap_or(Value::Null),
                );
                obj.insert(
                    "throughputMetric".to_string(),
                    serde_json::to_value(metric).unwrap_or(Value::Null),
                );
                obj.insert(
                    "assignedTrainingTier".to_string(),
                    serde_json::to_value(lease.assigned_training_tier).unwrap_or(Value::Null),
                );
                obj.insert("role".to_string(), json!(lease.capability.role));
                obj.insert(
                    "tier".to_string(),
                    serde_json::to_value(lease.assigned_training_tier).unwrap_or(Value::Null),
                );
            }
        }
    }
    Json(val).into_response()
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
    let cfg = st.config_store.load();
    let use_container_orchestrator = match req.container_engine {
        Some(true) => true,
        Some(false) => false,
        None => {
            st.container_orchestrator.is_live_launch_enabled()
                && cfg.cluster.training.container_engine
        }
    };
    if use_container_orchestrator {
        return match st.start_container_training(&req).await {
            Ok(resp) => Json(resp).into_response(),
            Err((code, resp)) => (code, Json(resp)).into_response(),
        };
    }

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
        parallelism_mode: Some(plan.parallelism_mode.clone()),
        container_engine: plan.container_engine,
        trainer_backend: Some(plan.trainer_backend.clone()),
        hardware_backend: Some(plan.hardware_backend.clone()),
        runtime_mode: Some(plan.runtime_mode.clone()),
        active_link_class: plan.active_link_class.clone(),
        ..ClusterTrainingStatusSnapshot::default()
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

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct SessionScopedStopBody {
    #[serde(default)]
    session_id: Option<String>,
}

async fn handle_cluster_train_stop(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<SessionScopedStopBody>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let exp_sid = body.and_then(|b| b.0.session_id);
    let (was_active, snap) = st
        .stop_container_training("train_stop", exp_sid.as_deref())
        .await;
    Json(ClusterTrainingActionResponse {
        ok: true,
        message: if was_active {
            "Cluster training stopped cleanly, container/rounds cleared, and inference restored."
                .to_string()
        } else {
            "Cluster training was already idle or belonged to another active session.".to_string()
        },
        status: Some(snap),
        plan: None,
    })
    .into_response()
}

async fn handle_train_session_end(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<SessionScopedStopBody>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let exp_sid = body.and_then(|b| b.0.session_id);
    let (was_active, snap) = st
        .stop_container_training("train_session_end", exp_sid.as_deref())
        .await;
    Json(json!({
        "ok": true,
        "wasActive": was_active,
        "active": snap.active,
        "status": snap,
        "message": if was_active {
            "Training session ended cleanly; remote workers returned to standby/inference."
        } else {
            "Training session was already inactive or belonged to another active session."
        }
    }))
    .into_response()
}

#[allow(dead_code)]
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

#[allow(dead_code)]
#[derive(Deserialize, Default)]
struct CheckpointQuery {
    #[serde(default)]
    raw: Option<String>,
}

#[allow(dead_code)]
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
    bound_meta: Option<Extension<BoundListenerMeta>>,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<HeartbeatRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let requested_epoch = req.cluster_epoch;
    let requested_ttl = req.lease_ttl_sec;
    let last_rtt_ms = req.last_rtt_ms.filter(|v| v.is_finite() && *v >= 0.0);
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
    let observed_peer_ip = lan_policy::normalize_ip(addr.ip());
    if cap.preferred_ip.trim().is_empty() {
        cap.preferred_ip = observed_peer_ip.to_string();
    }
    let cfg_now = st.config_store.load();
    let default_bound_port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());
    let fallback_port = if default_bound_port > 0 {
        default_bound_port
    } else {
        DEFAULT_CLUSTER_DAEMON_PORT
    };

    // Socket-ground-truth per-peer routing + conservative end-to-end link classification:
    // If a non-loopback per-NIC `BoundListenerMeta` accepted this TCP connection, use its exact
    // local IP/port and conservatively downgrade `cap.link_class` via `min_wire_link_class`.
    let (coord_route_opt, coord_port, listener_wlc): (Option<String>, u16, Option<WireLinkClass>) =
        if let Some(Extension(ref meta)) = bound_meta {
            if !lan_policy::is_loopback(meta.local_ip) {
                (
                    Some(meta.local_ip.to_string()),
                    meta.port,
                    Some(meta.wire_link_class),
                )
            } else if !lan_policy::is_loopback(observed_peer_ip) {
                if let Some(matched) = lan_policy::select_matching_local_cluster_iface(
                    Some(observed_peer_ip),
                    cfg_now.cluster.transport_mode,
                    cfg_now.cluster.preferred_nic_name.as_deref(),
                ) {
                    let wlc = lan_policy::classify_wire_link_class(
                        IpAddr::V4(matched.iface.address),
                        matched.iface.link_class,
                    );
                    (Some(matched.iface.address.to_string()), meta.port, Some(wlc))
                } else {
                    (Some(meta.local_ip.to_string()), meta.port, None)
                }
            } else {
                (Some(meta.local_ip.to_string()), meta.port, None)
            }
        } else if !lan_policy::is_loopback(observed_peer_ip) {
            // Safe fallback when `Extension<BoundListenerMeta>` is absent in unit tests.
            let bound_list = st
                .bound_endpoints
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let from_bound = if let IpAddr::V4(peer_v4) = observed_peer_ip {
                let pb = peer_v4.octets();
                bound_list
                    .iter()
                    .find(|m| {
                        matches!(m.local_ip, IpAddr::V4(lv4) if !lv4.is_loopback() && lv4.octets()[..3] == pb[..3])
                    })
                    .or_else(|| {
                        bound_list.iter().find(|m| {
                            matches!(m.local_ip, IpAddr::V4(lv4) if !lv4.is_loopback() && lv4.octets()[..2] == pb[..2])
                        })
                    })
                    .cloned()
            } else {
                None
            };
            if let Some(m) = from_bound {
                (
                    Some(m.local_ip.to_string()),
                    m.port,
                    Some(m.wire_link_class),
                )
            } else if let Some(matched) = lan_policy::select_matching_local_cluster_iface(
                Some(observed_peer_ip),
                cfg_now.cluster.transport_mode,
                cfg_now.cluster.preferred_nic_name.as_deref(),
            ) {
                let wlc = lan_policy::classify_wire_link_class(
                    IpAddr::V4(matched.iface.address),
                    matched.iface.link_class,
                );
                (
                    Some(matched.iface.address.to_string()),
                    fallback_port,
                    Some(wlc),
                )
            } else {
                (None, fallback_port, None)
            }
        } else {
            (Some("127.0.0.1".to_string()), fallback_port, None)
        };

    if let Some(l_wlc) = listener_wlc {
        cap.link_class = min_wire_link_class(l_wlc, cap.link_class);
    }

    let coordinator_base_url = coord_route_opt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|ip| format!("http://{}:{coord_port}", ip.trim()));

    let now = Utc::now();
    let prev_lease = st.lease_registry.get_lease(&cap.node_id);
    let prev_phase = prev_lease.as_ref().map(|l| l.capability.worker_phase);
    let prev_rpc_ready = prev_lease.as_ref().map(|l| l.capability.rpc_server_ready);
    let incoming_phase = cap.worker_phase;
    let incoming_rpc_ready = cap.rpc_server_ready;
    let rec = match st.lease_registry.upsert_heartbeat_with_route(
        now,
        cap,
        requested_epoch,
        requested_ttl,
        Some(observed_peer_ip.to_string()),
        coord_route_opt,
        last_rtt_ms,
    ) {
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
    let orchestrator_active = st.is_inference_orchestrator_active();
    let router_payload = st.recompute_inference_pool_payload(now);
    let desired_mode = *st
        .inference_pool_mode
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let should_reconcile = prev_lease.is_none()
        || prev_lease.as_ref().is_some_and(|l| l.lease_state != rec.lease_state)
        || prev_phase != Some(incoming_phase)
        || prev_rpc_ready != Some(incoming_rpc_ready)
        || st
            .inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|h| {
                let s = h.snapshot();
                s.orchestrator_phase == "solo"
                    && desired_mode != InferencePoolMode::Solo
                    && s.last_error.is_none()
            });
    if should_reconcile {
        st.notify_inference_reconcile(TransitionReason::LeaseChanged);
    }
    if !orchestrator_active {
        let push_st = Arc::clone(&st);
        tokio::spawn(async move {
            let _ = push_st.flush_coalesced_router_push(router_payload).await;
        });
    }

    let updated = st
        .lease_registry
        .get_lease(&rec.node_id)
        .unwrap_or(rec);
    let bundle_ver = st
        .model_relay
        .get_training_bundle_manifest()
        .map(|m| m.version_sha256);
    let engine_bundle_ver = st
        .model_relay
        .get_engine_bundle_manifest()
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

    let allow_ll = cfg_now.cluster.transport_mode.allows_wired_link_local();
    let advertised_endpoints = st.collect_advertised_coordinator_endpoints(allow_ll);
    Json(st.lease_registry.build_directive_with_endpoints(
        &updated,
        bundle_ver,
        engine_bundle_ver,
        desired_digest,
        desired_tag,
        coordinator_base_url,
        advertised_endpoints,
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
    body: Option<Json<WorkerWakeRequest>>,
) -> Response {
    if let Err(resp) = guard_cluster_req_scoped(&st, addr.ip(), &headers, AuthScope::WorkerWake) {
        return resp;
    }
    let reason = body
        .map(|b| b.0.reason)
        .filter(|r| !r.trim().is_empty())
        .unwrap_or_else(|| "wake".to_string());
    st.worker_wake_notify.notify_waiters();
    Json(json!({
        "ok": true,
        "woken": true,
        "reason": reason,
        "clusterEpoch": st.lease_registry.current_epoch(),
    }))
    .into_response()
}

/// Pre-flight multi-PC inference drain endpoint (`:11438/oflo/cluster/worker/drain-inference`).
/// Invoked by Coordinator BEFORE launching training containers so remote `rpc-server`,
/// `llama-server`, and `ollama` processes release VRAM before `t=0s` preflight.
async fn handle_cluster_worker_drain_inference(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req_scoped(&st, addr.ip(), &headers, AuthScope::WorkerWake) {
        return resp;
    }
    let _ = st.stop_worker_runtime().await;
    let wc_opt = st
        .worker_control
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let res = if let Some(wc) = wc_opt {
        wc.drain_inference_now().await
    } else {
        drain_local_inference_processes(&st.node_id).await
    };
    let status = if res.ok {
        StatusCode::OK
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    (
        status,
        Json(json!({
            "ok": res.ok,
            "drained": res.ok,
            "nodeId": res.node_id,
            "stoppedProcesses": res.stopped_processes,
            "vramFreeMb": res.vram_free_mb_after,
            "error": res.error,
        })),
    )
        .into_response()
}

/// Post-training inference restoration endpoint (`:11438/oflo/cluster/worker/restore-inference`).
async fn handle_cluster_worker_restore_inference(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req_scoped(&st, addr.ip(), &headers, AuthScope::WorkerWake) {
        return resp;
    }
    let wc_opt = st
        .worker_control
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(wc) = wc_opt {
        wc.restore_inference_now().await;
    }
    st.worker_wake_notify.notify_waiters();
    Json(json!({
        "ok": true,
        "restored": true,
        "nodeId": st.node_id,
    }))
    .into_response()
}

async fn handle_cluster_worker_status(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let (phase, worker_error, sync_progress_pct) = st
        .local_worker_phase
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let throughput_metric = *st
        .local_worker_throughput
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let active_work_unit = st
        .local_worker_work_unit
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Json(json!({
        "ok": true,
        "phase": phase,
        "workerError": worker_error,
        "syncProgressPct": sync_progress_pct,
        "throughputMetric": throughput_metric,
        "activeWorkUnit": active_work_unit,
    }))
    .into_response()
}

async fn handle_cluster_config_patch(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<ClusterConfigPatchRequest>,
) -> Response {
    let is_loopback = lan_policy::is_loopback(addr.ip());
    if !is_loopback {
        if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
            return resp;
        }
    }
    let mut cfg = st.config_store.load();
    if is_loopback {
        if let Some(en) = req.enabled {
            cfg.cluster.enabled = en;
        }
        if let Some(contrib) = req.contribute_host_hardware {
            cfg.cluster.contribute_host_hardware = contrib;
            st.local_profile
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contribute_host_hardware = contrib;
            // ROLE-1 fix: immediately flip live WorkerAgent `contribute_hardware` AtomicBool!
            if let Some(wc) = st
                .worker_control
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                wc.set_contribute_hardware(contrib);
            }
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
        let mut retarget_requested = false;
        let mut requested_transport_mode: Option<ClusterTransportMode> = None;
        if let Some(mode) = req.transport_mode {
            cfg.cluster.set_transport_mode(mode);
            requested_transport_mode = Some(mode);
        }
        if let Some(ref ip) = req.coordinator_ip {
            let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
            if let Ok(clean) = lan_policy::validate_cluster_peer_ip(ip, allow_ll) {
                cfg.cluster
                    .manual_peer_ips
                    .retain(|existing| !existing.eq_ignore_ascii_case(&clean));
                cfg.cluster.manual_peer_ips.insert(0, clean);
                retarget_requested = true;
            }
        }
        if let Some(ref extra_ips) = req.coordinator_ips {
            let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
            for raw in extra_ips {
                if let Ok(clean) = lan_policy::validate_cluster_peer_ip(raw, allow_ll) {
                    if !cfg
                        .cluster
                        .manual_peer_ips
                        .iter()
                        .any(|existing| existing.eq_ignore_ascii_case(&clean))
                    {
                        cfg.cluster.manual_peer_ips.push(clean);
                        retarget_requested = true;
                    }
                }
            }
        }
        if let Some(tag) = req.desired_model_tag {
            *st.desired_model_tag.lock().unwrap_or_else(|e| e.into_inner()) = Some(tag);
        }
        if let Some(dig) = req.desired_model_digest {
            *st.desired_model_digest.lock().unwrap_or_else(|e| e.into_inner()) = Some(dig);
        }
        if retarget_requested && !cfg.cluster.effective_node_mode().is_server() {
            if let Some(primary) = cfg.cluster.manual_peer_ips.first().cloned() {
                let backups = cfg.cluster.manual_peer_ips[1..].to_vec();
                let fresh_tok = st
                    .pairing
                    .get_paired_host_token()
                    .or_else(|| st.pairing.get_expected_host_token())
                    .unwrap_or_default();
                let _ = st.retarget_or_spawn_worker_endpoints(
                    &primary,
                    &backups,
                    &fresh_tok,
                    requested_transport_mode,
                );
            }
        } else if let Some(mode) = requested_transport_mode {
            if let Some(wc) = st
                .worker_control
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                wc.set_transport_mode(mode);
            }
        }
        if requested_transport_mode.is_some() || retarget_requested {
            st.refresh_local_network_profile();
            st.network_refresh_notify.notify_waiters();
        }
    }
    if let Some(force_pp) = req.force_pipeline_pool {
        cfg.cluster.force_pipeline_pool = force_pp;
    }
    if let Some(dtag) = req.draft_model_tag {
        cfg.cluster.draft_model_tag = if dtag.trim().is_empty() { None } else { Some(dtag) };
    }
    if let Some(dpath) = req.draft_model_path {
        cfg.cluster.draft_model_path = if dpath.trim().is_empty() { None } else { Some(dpath) };
    }
    if let Some(te) = req.training_enabled {
        cfg.cluster.training.enabled = te;
    }
    if let Some(ses) = req.sync_every_steps {
        cfg.cluster.training.sync_every_steps = ses.clamp(1, 512);
    }
    if let Some(ce) = req.container_engine {
        cfg.cluster.training.container_engine = ce;
    }
    if let Some(ref tb) = req.trainer_backend {
        cfg.cluster.training.trainer_backend = normalize_trainer_backend(tb);
    }
    if let Some(rc) = req.require_cluster {
        cfg.cluster.training.require_cluster = rc;
    }
    if let Some(ads) = req.allow_degraded_solo {
        cfg.cluster.training.allow_degraded_solo = Some(ads);
    }
    if let Some(ref pm) = req.parallelism_mode {
        cfg.cluster.training.parallelism_mode =
            crate::cluster::models::ParallelismMode::parse_loose(pm);
    }
    if let Some(cont) = req.continuous {
        cfg.cluster.training.continuous = cont;
    }
    if let Some(spr) = req.steps_per_round {
        cfg.cluster.training.steps_per_round = spr.max(1);
    }
    if let Some(mr) = req.max_rounds {
        cfg.cluster.training.max_rounds = mr;
    }
    if let Some(mcr) = req.max_consecutive_restarts {
        cfg.cluster.training.max_consecutive_restarts = mcr.max(1);
    }
    if let Some(base) = req.restart_backoff_base_ms {
        cfg.cluster.training.restart_backoff_base_ms = base.max(50);
    }
    if let Some(max_b) = req.restart_backoff_max_ms {
        cfg.cluster.training.restart_backoff_max_ms = max_b.max(cfg.cluster.training.restart_backoff_base_ms);
    }
    if let Some(tol) = req.rollback_eval_tolerance {
        if tol.is_finite() && tol >= 0.0 {
            cfg.cluster.training.rollback_eval_tolerance = tol;
        }
    }
    let _ = st.config_store.save(cfg.clone(), false);
    st.lease_registry.notify_config_updated();
    st.worker_wake_notify.notify_waiters();
    st.notify_inference_reconcile(TransitionReason::ConfigChanged);

    Json(json!({
        "ok": true,
        "clusterEpoch": st.lease_registry.current_epoch(),
        "contributeHostHardware": cfg.cluster.contribute_host_hardware,
        "forcePipelinePool": cfg.cluster.force_pipeline_pool,
        "leaseTtlSec": cfg.cluster.lease_ttl_sec,
        "modelCacheCapGb": cfg.cluster.model_cache_cap_gb,
        "trainingEnabled": cfg.cluster.training.enabled,
        "syncEverySteps": cfg.cluster.training.sync_every_steps,
        "containerEngine": cfg.cluster.training.container_engine,
        "trainerBackend": cfg.cluster.training.trainer_backend,
        "requireCluster": cfg.cluster.training.require_cluster,
        "allowDegradedSolo": cfg.cluster.training.allow_degraded_solo,
        "parallelismMode": cfg.cluster.training.parallelism_mode,
        "continuous": cfg.cluster.training.continuous,
        "stepsPerRound": cfg.cluster.training.steps_per_round,
        "maxRounds": cfg.cluster.training.max_rounds,
        "maxConsecutiveRestarts": cfg.cluster.training.max_consecutive_restarts,
        "restartBackoffBaseMs": cfg.cluster.training.restart_backoff_base_ms,
        "restartBackoffMaxMs": cfg.cluster.training.restart_backoff_max_ms,
        "rollbackEvalTolerance": cfg.cluster.training.rollback_eval_tolerance,
    }))
    .into_response()
}

async fn handle_cluster_network_refresh(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if !lan_policy::is_loopback(addr.ip()) {
        if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
            return resp;
        }
    }
    st.refresh_local_network_profile();
    st.network_refresh_notify.notify_waiters();
    if let Some(wc) = st
        .worker_control
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    {
        wc.refresh_network();
    }
    let cfg = st.config_store.load();
    let allow_ll = cfg.cluster.transport_mode.allows_wired_link_local();
    let endpoints = st.collect_advertised_coordinator_endpoints(allow_ll);
    let conn = st
        .worker_control
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|wc| wc.connection_health_snapshot());
    Json(json!({
        "ok": true,
        "boundEndpoints": endpoints,
        "connectionHealth": conn,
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

async fn handle_engine_bundle_manifest(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    match st.model_relay.get_engine_bundle_manifest() {
        Some(m) => Json(m).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "engine_bundle_not_ready" })),
        )
            .into_response(),
    }
}

async fn handle_engine_bundle_archive(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let Some((path, manifest)) = st.model_relay.get_engine_bundle_archive() else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "engine_bundle_not_ready" })),
        )
            .into_response();
    };
    let etag_val = format!("\"{}\"", manifest.version_sha256);
    let range_hdr = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    if range_hdr.is_none() {
        if let Some(inm) = headers
            .get(header::IF_NONE_MATCH)
            .and_then(|v| v.to_str().ok())
        {
            let matched = inm.split(',').any(|token| {
                let t = token.trim();
                let stripped = t.strip_prefix("W/").unwrap_or(t).trim_matches('"');
                t == "*" || stripped.eq_ignore_ascii_case(&manifest.version_sha256)
            });
            if matched {
                let mut resp = StatusCode::NOT_MODIFIED.into_response();
                if let Ok(hv) = HeaderValue::from_str(&etag_val) {
                    resp.headers_mut().insert(header::ETAG, hv);
                }
                if let Ok(hv) = HeaderValue::from_str(&manifest.version_sha256) {
                    resp.headers_mut().insert("X-Oflo-Sha256", hv);
                }
                return resp;
            }
        }
    }
    let mut resp = stream_file_response(
        path,
        Some(manifest.version_sha256),
        range_hdr,
        "application/x-tar",
    )
    .await;
    if let Ok(hv) = HeaderValue::from_str(&etag_val) {
        resp.headers_mut().insert(header::ETAG, hv);
    }
    resp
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

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct TrainPrewarmRequest {
    #[serde(default)]
    session_id: Option<String>,
    #[serde(default)]
    model: Option<ModelArchitectureSpec>,
    #[serde(default)]
    base_model_tag: Option<String>,
    #[serde(default)]
    base_model_digest: Option<String>,
    #[serde(default)]
    lora_r: Option<u32>,
    #[serde(default)]
    lora_alpha: Option<u32>,
    #[serde(default)]
    target_modules: Option<Vec<String>>,
    #[serde(default)]
    max_seq_len: Option<u32>,
    #[serde(default)]
    target_effective_batch: Option<u32>,
    #[serde(default)]
    sync_every_steps: Option<u32>,
    #[serde(default)]
    start_round: Option<u32>,
    #[serde(default)]
    coordinator_base_url: Option<String>,
    #[serde(default)]
    parallelism_mode: Option<String>,
    #[serde(default)]
    pipeline_stage0_supported: Option<bool>,
    #[serde(default)]
    pub master_addr: Option<String>,
    #[serde(default)]
    pub master_port: Option<u16>,
}

fn resolve_training_model_spec(
    st: &ClusterSupervisorState,
    cfg: &OfloConfig,
    explicit_model: Option<ModelArchitectureSpec>,
    base_model_tag: Option<&str>,
    base_model_digest: Option<&str>,
) -> (String, ModelArchitectureSpec) {
    let desired_tag = st
        .desired_model_tag
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default();
    let desired_digest = st
        .desired_model_digest
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default();

    let resolved_tag = explicit_model
        .as_ref()
        .map(|m| m.model_tag.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            base_model_tag
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .or_else(|| {
            let t = cfg.active_model.tag.trim();
            if !t.is_empty() {
                Some(t.to_string())
            } else {
                None
            }
        })
        .unwrap_or_else(|| desired_tag.trim().to_string());

    let model_spec = explicit_model.unwrap_or_else(|| {
        let digest = base_model_digest
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let d = cfg.active_model.digest.trim();
                if !d.is_empty() {
                    Some(d)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| desired_digest.trim());
        let size_bytes = cfg.active_model.size_bytes.max(0) as u64;
        ModelArchitectureSpec::infer_from_tag_and_bytes(&resolved_tag, digest, size_bytes)
    });

    (resolved_tag, model_spec)
}

fn build_cluster_train_participants(
    st: &ClusterSupervisorState,
    plan: &TrainingRoundPlan,
    local_cap: &ClusterNodeCapability,
    cfg: &OfloConfig,
    last_completed_round: u32,
) -> (Vec<ClusterTrainParticipant>, u64, Vec<String>) {
    let mut participants = Vec::with_capacity(plan.participants.len());
    let mut combined_vram_mb: u64 = 0;
    let mut remote_participant_ids: Vec<String> = Vec::new();

    for (idx, p) in plan.participants.iter().enumerate() {
        let cap_opt = if p.node_id == st.node_id {
            Some(local_cap.clone())
        } else {
            st.lease_registry
                .get_lease(&p.node_id)
                .map(|l| l.capability)
        };
        let included = matches!(
            p.fit.tier,
            TrainingTier::FullGpu | TrainingTier::CpuOffload | TrainingTier::EvalOffload
        );
        let vram_mb = cap_opt.as_ref().map(|c| c.vram_total_mb).unwrap_or(0);
        if included {
            combined_vram_mb = combined_vram_mb.saturating_add(vram_mb);
            if p.node_id != st.node_id {
                remote_participant_ids.push(p.node_id.clone());
            }
        }
        let status = match p.fit.tier {
            TrainingTier::FullGpu | TrainingTier::CpuOffload => "training".to_string(),
            TrainingTier::EvalOffload => "eval".to_string(),
            TrainingTier::SoloExcluded => "excluded".to_string(),
        };
        let node_mode = cap_opt
            .as_ref()
            .and_then(|c| ClusterMachineRole::parse_loose(&c.role))
            .unwrap_or(if p.node_id == st.node_id {
                cfg.cluster.effective_node_mode()
            } else {
                ClusterMachineRole::Host
            });
        let link_class = cap_opt
            .as_ref()
            .map(|c| match c.link_class {
                crate::cluster::models::WireLinkClass::EthernetDirect
                | crate::cluster::models::WireLinkClass::EthernetSwitch => {
                    LinkClass::WiredEthernet
                }
                crate::cluster::models::WireLinkClass::LanWifi => LinkClass::Wifi,
            })
            .unwrap_or(LinkClass::Unknown);
        participants.push(ClusterTrainParticipant {
            node_id: p.node_id.clone(),
            host_name: cap_opt
                .as_ref()
                .map(|c| c.host_name.clone())
                .unwrap_or_else(|| p.node_id.clone()),
            lan_ip: cap_opt
                .as_ref()
                .map(|c| c.preferred_ip.clone())
                .unwrap_or_default(),
            node_mode,
            contribute_host_hardware: cap_opt
                .as_ref()
                .map(|c| c.contribute_hardware)
                .unwrap_or(true),
            is_dedicated_node: node_mode.is_server(),
            link_class,
            gpu_name: cap_opt
                .as_ref()
                .map(|c| c.gpu_name.clone())
                .unwrap_or_default(),
            gpu_count: cap_opt
                .as_ref()
                .map(|c| {
                    if !c.gpus.is_empty() {
                        c.gpus.len() as u32
                    } else if vram_mb > 0 {
                        1
                    } else {
                        0
                    }
                })
                .unwrap_or(if vram_mb > 0 { 1 } else { 0 }),
            vram_total_mb: vram_mb,
            est_fp16_tflops: 0.0,
            shard_percent: (p.shard_ratio * 10_000.0).round() / 100.0,
            shard_index: idx,
            included,
            excluded_reason: if included {
                None
            } else {
                Some(p.fit.reason.clone())
            },
            last_completed_round,
            status,
            ..ClusterTrainParticipant::default()
        });
    }

    (participants, combined_vram_mb, remote_participant_ids)
}

async fn handle_train_prewarm(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<TrainPrewarmRequest>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let cfg = st.config_store.load();
    let now = Utc::now();
    let start_round = req.start_round.unwrap_or(0);
    let session_id = req
        .session_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| format!("session-r{start_round}"));
    let (resolved_model_tag, model_spec) = resolve_training_model_spec(
        &st,
        &cfg,
        req.model,
        req.base_model_tag.as_deref(),
        req.base_model_digest.as_deref(),
    );

    let lora_r = req.lora_r.filter(|&v| v > 0).unwrap_or(16);
    let lora_alpha = req
        .lora_alpha
        .filter(|&v| v > 0)
        .unwrap_or_else(|| lora_r.saturating_mul(2).max(32));
    let target_modules = req.target_modules.unwrap_or_default();
    let max_seq_len = req.max_seq_len.filter(|&v| v > 0).unwrap_or(2048);
    let target_effective_batch = req.target_effective_batch.filter(|&v| v > 0).unwrap_or(8);
    let sync_every_steps = req.sync_every_steps.filter(|&v| v > 0).unwrap_or(20);

    let local_cap = st.local_coordinator_capability();
    let bound_port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());
    let effective_port = if bound_port > 0 {
        bound_port
    } else {
        DEFAULT_CLUSTER_DAEMON_PORT
    };
    let coord_url = req
        .coordinator_base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if !local_cap.preferred_ip.trim().is_empty() {
                format!("http://{}:{effective_port}", local_cap.preferred_ip.trim())
            } else {
                format!("http://127.0.0.1:{effective_port}")
            }
        });

    let mut participants_caps = vec![local_cap.clone()];
    let mut peer_base_urls: BTreeMap<String, String> = BTreeMap::new();
    let mut warm_training_nodes: BTreeSet<String> = BTreeSet::new();
    if st.is_cluster_training_active() {
        warm_training_nodes.insert(local_cap.node_id.clone());
        warm_training_nodes.insert(st.node_id.clone());
    }
    for lease in st.lease_registry.active_leases(now) {
        if lease.node_id != st.node_id {
            if let Some(ref route_ip) = lease.coordinator_route_ip {
                let clean = route_ip.trim();
                if !clean.is_empty() {
                    peer_base_urls.insert(
                        lease.node_id.clone(),
                        format!("http://{clean}:{effective_port}"),
                    );
                }
            }
            let holds_matching_train_unit = matches!(
                &lease.assigned_work_unit,
                WorkUnitSpec::TrainShard { base_model_digest: d, .. }
                    | WorkUnitSpec::TrainPipelineStage { base_model_digest: d, .. }
                if d.is_empty()
                    || model_spec.model_digest.is_empty()
                    || d == &model_spec.model_digest
            );
            if holds_matching_train_unit {
                warm_training_nodes.insert(lease.node_id.clone());
            }
            participants_caps.push(lease.capability);
        }
    }
    let ema = st.train_coordinator.ema_snapshot();
    let opts = crate::cluster::compute_planner::RoundPlanOptions {
        parallelism_mode: req
            .parallelism_mode
            .as_deref()
            .map(crate::cluster::models::ParallelismMode::parse_loose)
            .unwrap_or(crate::cluster::models::ParallelismMode::Auto),
        master_addr: req.master_addr.clone(),
        master_port: req.master_port,
        scoped_ema: st.train_coordinator.scoped_ema_snapshot(),
        demotions: st.train_coordinator.demotions_snapshot(),
        warm_training_nodes,
        pipeline_stage0_supported: req.pipeline_stage0_supported.unwrap_or(false),
        peer_base_urls,
        ..Default::default()
    };
    let plan = crate::cluster::compute_planner::plan_training_round_with_options(
        &session_id,
        start_round,
        &coord_url,
        &participants_caps,
        &model_spec,
        lora_r,
        lora_alpha,
        target_modules,
        max_seq_len,
        target_effective_batch,
        sync_every_steps,
        100,
        &ema,
        &opts,
    );

    // Assign TrainShard / TrainEvalOffload to participating remote leases BEFORE marking active & waking.
    for p in &plan.participants {
        if p.node_id == st.node_id {
            continue;
        }
        let included = matches!(
            p.fit.tier,
            TrainingTier::FullGpu | TrainingTier::CpuOffload | TrainingTier::EvalOffload
        );
        if included {
            let work_id = format!("{session_id}-prewarm-r{start_round}-{}", p.node_id);
            let _ = st.lease_registry.assign_work_unit(
                &p.node_id,
                p.fit.tier,
                InferenceRole::Offline,
                Some(work_id),
                p.work_unit.clone(),
            );
        }
    }

    let (participants, combined_vram_mb, prewarmed_remote_nodes) = build_cluster_train_participants(
        &st,
        &plan,
        &local_cap,
        &cfg,
        start_round.saturating_sub(1),
    );

    {
        let mut guard = st
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.status.active = true;
        guard.status.current_round = start_round;
        if !resolved_model_tag.is_empty() {
            guard.status.base_model = resolved_model_tag;
        }
        guard.status.sync_every_steps = plan.sync_every_steps;
        guard.status.parallelism_mode = Some(plan.parallelism_mode.as_str().to_string());
        guard.status.updated_utc = Some(now.to_rfc3339());
        guard.status.participants = participants.clone();
        guard.status.combined_vram_mb = combined_vram_mb;
    }

    // Wake participating remote workers immediately so they drop RPC and pre-load VRAM at t=0s.
    if !prewarmed_remote_nodes.is_empty() {
        st.wake_remote_workers(
            Some(&prewarmed_remote_nodes),
            format!("train_prewarm_r{start_round}"),
        );
    }

    Json(json!({
        "ok": true,
        "sessionId": session_id,
        "round": start_round,
        "parallelismMode": plan.parallelism_mode,
        "pipelineStages": plan.pipeline_stages,
        "participants": participants,
        "combinedVramMb": combined_vram_mb,
        "prewarmedRemoteNodes": prewarmed_remote_nodes,
        "plan": plan,
    }))
    .into_response()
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
    st.notify_orchestrator_training_started();
    let cfg = st.config_store.load();
    let (resolved_model_tag, model_spec) = resolve_training_model_spec(
        &st,
        &cfg,
        req.model.take(),
        req.base_model_tag.as_deref(),
        req.base_model_digest.as_deref(),
    );
    req.model = Some(model_spec);
    if req
        .coordinator_base_url
        .as_deref()
        .is_none_or(|s| s.trim().is_empty())
    {
        let bound_port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());
        let effective_port = if bound_port > 0 {
            bound_port
        } else {
            DEFAULT_CLUSTER_DAEMON_PORT
        };
        let local_ip = st.local_coordinator_capability().preferred_ip;
        let host = if local_ip.trim().is_empty() {
            "127.0.0.1".to_string()
        } else {
            local_ip.trim().to_string()
        };
        req.coordinator_base_url = Some(format!("http://{host}:{effective_port}"));
    }
    let now = Utc::now();
    let local_cap = st.local_coordinator_capability();
    let res = st
        .train_coordinator
        .begin_round(req, local_cap.clone(), &st.lease_registry, now);

    // Mark cluster training active immediately so concurrent heartbeat inference-pool
    // recomputation NEVER overwrites TrainShard leases back to RpcBackbone!
    let (participants, combined_vram_mb, remote_participant_ids) = build_cluster_train_participants(
        &st,
        &res.plan,
        &local_cap,
        &cfg,
        res.round.saturating_sub(1),
    );

    {
        let mut guard = st
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.status.active = true;
        guard.status.current_round = res.round;
        if !resolved_model_tag.is_empty() {
            guard.status.base_model = resolved_model_tag;
        }
        guard.status.sync_every_steps = res.plan.sync_every_steps;
        guard.status.parallelism_mode = Some(res.plan.parallelism_mode.as_str().to_string());
        guard.status.updated_utc = Some(now.to_rfc3339());
        guard.status.participants = participants;
        guard.status.combined_vram_mb = combined_vram_mb;
    }

    // Wake all remote participants asynchronously so workers start within <200ms
    if !remote_participant_ids.is_empty() {
        st.wake_remote_workers(
            Some(&remote_participant_ids),
            format!("train_round_{}_begin", res.round),
        );
    }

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

async fn handle_train_round_shard_file(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath((round, node_id)): AxumPath<(u32, String)>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    match st.train_coordinator.get_shard_file(round, &node_id) {
        Some((path, sha, sample_count)) => {
            let range_hdr = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
            let mut resp = stream_file_response(path, Some(sha), range_hdr, "application/x-ndjson").await;
            if let Ok(hv) = HeaderValue::from_str(&sample_count.to_string()) {
                resp.headers_mut().insert(
                    axum::http::header::HeaderName::from_static("x-oflo-sample-count"),
                    hv,
                );
            }
            resp
        }
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": "shard_file_not_found", "round": round, "nodeId": node_id })),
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

    let (node_id, sample_count, exp_sha, fmt, raw_bytes, meta) = if is_json {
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
        let meta = RoundDeltaMetadata {
            actual_trained_samples: req.actual_trained_samples,
            steps_completed: req.steps_completed,
            observed_samples_per_sec: req.observed_samples_per_sec,
            observed_steps_per_sec: req.observed_steps_per_sec,
            observed_tokens_per_sec: req.observed_tokens_per_sec,
            base_checkpoint_sha256: req.base_checkpoint_sha256,
            ..RoundDeltaMetadata::default()
        };
        (req.node_id, req.sample_count, sha, "safetensors".to_string(), bytes, meta)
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
        let actual_trained_samples = headers
            .get("x-oflo-actual-trained-samples")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok());
        let steps_completed = headers
            .get("x-oflo-steps-completed")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u32>().ok());
        let samples_per_sec = headers
            .get("x-oflo-samples-per-sec")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let steps_per_sec = headers
            .get("x-oflo-steps-per-sec")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let tokens_per_sec = headers
            .get("x-oflo-tokens-per-sec")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let base_checkpoint_sha256 = headers
            .get("x-oflo-base-checkpoint-sha256")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let base_checkpoint_round = headers
            .get("x-oflo-base-checkpoint-round")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u32>().ok());
        let payload_kind = headers
            .get("x-oflo-payload-kind")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let wire_dtype = headers
            .get("x-oflo-wire-dtype")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let raw_sha256 = headers
            .get("x-oflo-raw-sha256")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let raw_bytes = headers
            .get("x-oflo-raw-bytes")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<u64>().ok());
        let sync_mode = headers
            .get("x-oflo-sync-mode")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty());
        let sha = headers
            .get("x-oflo-sha256")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let fmt = headers
            .get("x-oflo-delta-format")
            .or_else(|| headers.get("x-oflo-format"))
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "safetensors".to_string());
        let meta = RoundDeltaMetadata {
            actual_trained_samples,
            steps_completed,
            observed_samples_per_sec: samples_per_sec,
            observed_steps_per_sec: steps_per_sec,
            observed_tokens_per_sec: tokens_per_sec,
            base_checkpoint_sha256,
            base_checkpoint_round,
            payload_kind,
            wire_dtype,
            raw_sha256,
            raw_bytes,
            sync_mode,
        };
        (node_id, sample_count, sha, fmt, body.to_vec(), meta)
    };

    match st.train_coordinator.submit_delta_checked(
        round,
        &node_id,
        sample_count,
        exp_sha.as_deref(),
        &fmt,
        &raw_bytes,
        &meta,
    ) {
        Ok(res) => Json(res).into_response(),
        Err(RoundDeltaError::Conflict(e)) => (
            StatusCode::CONFLICT,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
        Err(RoundDeltaError::ConflictWithHint {
            message,
            staleness_tau,
            latest_checkpoint_round,
            latest_checkpoint_sha256,
        }) => (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "error": message,
                "resyncRequired": true,
                "stalenessTau": staleness_tau,
                "latestCheckpointRound": latest_checkpoint_round,
                "latestCheckpointSha256": latest_checkpoint_sha256,
            })),
        )
            .into_response(),
        Err(RoundDeltaError::BadRequest(e)) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
    }
}

async fn handle_train_round_demote(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(round): AxumPath<u32>,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<DemoteNodeRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let rec = st.train_coordinator.record_demotion(round, req);
    Json(json!({ "ok": true, "round": round, "demotion": rec })).into_response()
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

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct CheckpointUploadQuery {
    #[serde(default)]
    sidecar: Option<String>,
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
    Query(q): Query<CheckpointUploadQuery>,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: axum::body::Bytes,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    if body.len() > MAX_CLUSTER_DELTA_BYTES {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({ "ok": false, "error": "checkpoint_payload_too_large", "maxBytes": MAX_CLUSTER_DELTA_BYTES })),
        )
            .into_response();
    }

    // Optional compressed sidecar upload (`?sidecar=zstd`): stores `merged-round-{r}.bin.zst`
    // beside canonical uncompressed `merged-round-{r}.bin` after verifying 4-byte Zstd magic.
    if q.sidecar
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("zstd") || s.eq_ignore_ascii_case("safetensors+zstd"))
    {
        let raw_sha = headers
            .get("x-oflo-raw-sha256")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let wire_sha = headers
            .get("x-oflo-sha256")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        return match st
            .train_coordinator
            .store_checkpoint_sidecar_zstd(round, &body, raw_sha, wire_sha)
        {
            Ok((path, w_sha, r_sha, byte_len)) => {
                let mut resp = Json(json!({
                    "ok": true,
                    "round": round,
                    "sidecar": "zstd",
                    "wireSha256": w_sha,
                    "rawSha256": r_sha,
                    "byteLength": byte_len,
                    "filePath": path.to_string_lossy(),
                }))
                .into_response();
                if let Ok(hv) = HeaderValue::from_str(&w_sha) {
                    resp.headers_mut().insert(
                        axum::http::header::HeaderName::from_static("x-oflo-sha256"),
                        hv,
                    );
                }
                if !r_sha.is_empty() {
                    if let Ok(hv) = HeaderValue::from_str(&r_sha) {
                        resp.headers_mut().insert(
                            axum::http::header::HeaderName::from_static("x-oflo-raw-sha256"),
                            hv,
                        );
                    }
                }
                resp.headers_mut().insert(
                    axum::http::header::HeaderName::from_static("x-oflo-format"),
                    HeaderValue::from_static("safetensors+zstd"),
                );
                resp
            }
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": e })),
            )
                .into_response(),
        };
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

    let consumed_async_keys: Vec<String> = headers
        .get("x-oflo-consumed-async-keys")
        .and_then(|v| v.to_str().ok())
        .map(|raw| {
            let trimmed = raw.trim();
            if trimmed.starts_with('[') {
                if let Ok(arr) = serde_json::from_str::<Vec<String>>(trimmed) {
                    return arr
                        .into_iter()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
            }
            trimmed
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let async_telemetry: Option<AsyncCommitTelemetry> = headers
        .get("x-oflo-async-telemetry")
        .and_then(|v| v.to_str().ok())
        .and_then(|raw| serde_json::from_str::<AsyncCommitTelemetry>(raw).ok());

    match st.train_coordinator.store_checkpoint_with_commit(
        round,
        contributors,
        total_samples,
        &bytes,
        &consumed_async_keys,
        async_telemetry.as_ref(),
    ) {
        Ok(meta) => {
            let mut resp = Json(json!({ "ok": true, "checkpoint": meta })).into_response();
            if let Ok(hv) = HeaderValue::from_str(&meta.sha256) {
                resp.headers_mut().insert(
                    axum::http::header::HeaderName::from_static("x-oflo-sha256"),
                    hv.clone(),
                );
                resp.headers_mut().insert(
                    axum::http::header::HeaderName::from_static("x-oflo-raw-sha256"),
                    hv,
                );
            }
            resp.headers_mut().insert(
                axum::http::header::HeaderName::from_static("x-oflo-format"),
                HeaderValue::from_static("safetensors"),
            );
            resp
        }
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
    if let Some(inm) = headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()) {
        let cleaned = inm.trim().trim_matches('"');
        if !cleaned.is_empty() && cleaned.eq_ignore_ascii_case(&meta.sha256) {
            let mut resp = StatusCode::NOT_MODIFIED.into_response();
            if let Ok(hv) = HeaderValue::from_str(&meta.sha256) {
                resp.headers_mut().insert(
                    axum::http::header::HeaderName::from_static("x-oflo-sha256"),
                    hv.clone(),
                );
                resp.headers_mut().insert(
                    axum::http::header::HeaderName::from_static("x-oflo-raw-sha256"),
                    hv,
                );
            }
            if let Ok(etag) = HeaderValue::from_str(&format!("\"{}\"", meta.sha256)) {
                resp.headers_mut().insert(header::ETAG, etag);
            }
            return resp;
        }
    }

    // Negotiate explicit `X-Oflo-Accept-Formats` (NEVER set `Content-Encoding: zstd` so
    // `urllib3 >= 2.0` never auto-decompresses and breaks `X-Oflo-Sha256` verification!).
    let client_accepts_zstd = headers
        .get("x-oflo-accept-formats")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|raw| {
            raw.split(',')
                .map(str::trim)
                .any(|tok| tok.eq_ignore_ascii_case("safetensors+zstd"))
        });

    let range_hdr = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
    let (serve_path, wire_sha, wire_format) = if client_accepts_zstd {
        if let Some((sidecar_path, sidecar_sha)) =
            st.train_coordinator.get_checkpoint_zstd_sidecar(round)
        {
            (sidecar_path, sidecar_sha, "safetensors+zstd")
        } else {
            (meta.file_path, meta.sha256.clone(), "safetensors")
        }
    } else {
        (meta.file_path, meta.sha256.clone(), "safetensors")
    };

    let mut resp = stream_file_response(
        serve_path,
        Some(wire_sha.clone()),
        range_hdr,
        "application/octet-stream",
    )
    .await;
    if let Ok(hv) = HeaderValue::from_str(&wire_sha) {
        resp.headers_mut().insert(
            axum::http::header::HeaderName::from_static("x-oflo-sha256"),
            hv,
        );
    }
    if let Ok(hv) = HeaderValue::from_str(&meta.sha256) {
        resp.headers_mut().insert(
            axum::http::header::HeaderName::from_static("x-oflo-raw-sha256"),
            hv,
        );
    }
    resp.headers_mut().insert(
        axum::http::header::HeaderName::from_static("x-oflo-format"),
        HeaderValue::from_static(wire_format),
    );
    if let Ok(etag) = HeaderValue::from_str(&format!("\"{}\"", meta.sha256)) {
        resp.headers_mut().insert(header::ETAG, etag);
    }
    resp
}

async fn handle_train_workunit_enqueue(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<WorkUnitEnqueueRequest>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let count = req.workunits.len();
    st.train_coordinator.enqueue_workunits(req.round, req.workunits);
    Json(json!({ "ok": true, "round": req.round, "enqueued": count })).into_response()
}

async fn handle_train_round_workunits(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    AxumPath(round): AxumPath<u32>,
    Query(q): Query<BarrierQuery>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let wait_sec = q.wait_sec.unwrap_or(0).clamp(0, 15);
    let now = Utc::now();
    let _ = st
        .train_coordinator
        .requeue_expired_workunits(&st.lease_registry, now);
    let workunits = if wait_sec > 0 {
        st.train_coordinator.wait_round_workunits(round, wait_sec).await
    } else {
        st.train_coordinator.list_round_workunits(round)
    };
    Json(json!({ "ok": true, "round": round, "workunits": workunits })).into_response()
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
    match st.train_coordinator.complete_workunit_checked(
        &id,
        &req.node_id,
        req.checkpoint_sha256.as_deref(),
        req.result,
        Utc::now(),
    ) {
        Ok(wu) => Json(json!({ "ok": true, "workUnit": wu })).into_response(),
        Err(WorkUnitCompleteError::Conflict(e)) => (
            StatusCode::CONFLICT,
            Json(json!({ "ok": false, "error": e })),
        )
            .into_response(),
        Err(WorkUnitCompleteError::BadRequest(e)) => (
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
        "wifilan" | "wifi" | "wireless" => ClusterTransportMode::WifiLan,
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

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct NodeUpdatePersistedState {
    #[serde(default)]
    installed_version: String,
    #[serde(default)]
    installed_sha256: String,
    #[serde(default)]
    last_source: String,
    #[serde(default)]
    last_status: String,
    #[serde(default)]
    last_error: String,
    #[serde(default)]
    last_updated_utc: String,
}

fn read_node_update_state(state_dir: &Path) -> NodeUpdatePersistedState {
    let p = state_dir.join("autoupdate-node-state.json");
    std::fs::read_to_string(&p)
        .ok()
        .and_then(|raw| serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default()
}

fn resolve_node_install_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            if parent.join("OfloNode.exe").is_file() || parent.join("oflo-node.exe").is_file() {
                return parent.to_path_buf();
            }
        }
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("OfloNode")
}

fn is_standalone_node_installation(install_dir: &Path, state_dir: &Path) -> bool {
    if install_dir.join("OfloNode.exe").is_file() {
        return true;
    }
    if std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().eq_ignore_ascii_case("oflo-node.exe")))
        .unwrap_or(false)
    {
        return true;
    }
    std::fs::read_to_string(state_dir.join("oflo-config.json"))
        .ok()
        .is_some_and(|raw| raw.contains("\"role\": \"Node\"") || raw.contains("\"role\":\"Node\""))
}

async fn handle_node_update_status(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req_scoped(&st, addr.ip(), &headers, AuthScope::WorkerWake) {
        return resp;
    }
    let install_dir = resolve_node_install_dir();
    let persisted = read_node_update_state(st.config_store.state_dir());
    let app_version = if !persisted.installed_version.trim().is_empty() {
        persisted.installed_version.clone()
    } else {
        std::env::var("OFLO_NODE_APP_VERSION")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "5.0.0".to_string())
    };
    let is_node = is_standalone_node_installation(&install_dir, st.config_store.state_dir());
    Json(json!({
        "ok": true,
        "app": if is_node { "OfloNode" } else { "Oflo" },
        "standaloneNode": is_node,
        "appVersion": app_version,
        "installedSha256": persisted.installed_sha256,
        "updating": st.node_update_in_progress.load(std::sync::atomic::Ordering::SeqCst),
        "autoUpdateEnabled": true,
        "installDir": install_dir.to_string_lossy(),
        "lastSource": persisted.last_source,
        "lastStatus": persisted.last_status,
        "lastError": persisted.last_error,
        "lastUpdatedUtc": persisted.last_updated_utc,
    }))
    .into_response()
}

fn ps_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn build_node_apply_script(
    extract_dir: &Path,
    install_dir: &Path,
    state_dir: &Path,
    cleanup_dir: &Path,
    target_version: &str,
    sha256_hex: &str,
    source_label: &str,
) -> String {
    let primary_exe = install_dir.join("OfloNode.exe");
    format!(
        r#"$ErrorActionPreference = 'Continue'
$extractDir = {extract_dir}
$primaryDir = {primary_dir}
$primaryExe = {primary_exe}
$stateDir = {state_dir}
$cleanupDir = {cleanup_dir}
$newVersion = {new_version}
$newSha = {new_sha}
$sourceLabel = {source_label}
$logPath = Join-Path $stateDir 'autoupdate-node-apply.log'
$stateJsonPath = Join-Path $stateDir 'autoupdate-node-state.json'
try {{ New-Item -ItemType Directory -Path $stateDir -Force | Out-Null }} catch {{ }}

function Write-ApplyLog([string]$msg) {{
    try {{
        Add-Content -LiteralPath $logPath -Value "[$([DateTimeOffset]::UtcNow.ToString('o'))] $msg" -Encoding UTF8 -ErrorAction SilentlyContinue
    }} catch {{ }}
}}

function Stop-NodeWorkers {{
    foreach ($pn in @('OfloNode','oflo-node','oflo-verifyd','llama-server','rpc-server','ggml-rpc-server')) {{
        Get-Process -Name $pn -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    }}
}}

function Copy-WithRetry([string]$src, [string]$dst) {{
    $parent = Split-Path -Parent $dst
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {{ New-Item -ItemType Directory -Path $parent -Force | Out-Null }}
    $tmpDst = "$dst.updating.$([Guid]::NewGuid().ToString('N').Substring(0,8))"
    for ($a = 1; $a -le 24; $a++) {{
        try {{
            Copy-Item -LiteralPath $src -Destination $tmpDst -Force
            Move-Item -LiteralPath $tmpDst -Destination $dst -Force
            return $true
        }} catch {{
            try {{ if (Test-Path -LiteralPath $tmpDst) {{ Remove-Item -LiteralPath $tmpDst -Force -ErrorAction SilentlyContinue }} }} catch {{ }}
            if ($a % 4 -eq 0) {{ Stop-NodeWorkers }}
            if ($a -eq 24) {{ Write-ApplyLog "Copy failed after 24 attempts: $src -> $dst ($($_.Exception.Message))" }}
            Start-Sleep -Milliseconds 500
        }}
    }}
    return $false
}}

function Launch-NodeExe([string]$exePath, [string]$workDir) {{
    $cmdLine = '"' + $exePath + '" --minimized'
    try {{
        $cim = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $cmdLine; CurrentDirectory = $workDir }}
        if ($null -ne $cim -and $cim.ReturnValue -eq 0) {{
            Write-ApplyLog "Relaunched via Win32_Process: $cmdLine (pid=$($cim.ProcessId))"
            return $true
        }}
    }} catch {{ }}
    try {{
        Start-Process -FilePath $exePath -ArgumentList '--minimized' -WorkingDirectory $workDir
        Write-ApplyLog "Relaunched via Start-Process: $cmdLine"
        return $true
    }} catch {{
        Write-ApplyLog "Relaunch failed: $($_.Exception.Message)"
        return $false
    }}
}}

Write-ApplyLog "Starting OfloNode apply v$newVersion (sha=$newSha, source=$sourceLabel, primaryDir=$primaryDir)"
Start-Sleep -Milliseconds 1200
Stop-NodeWorkers
Start-Sleep -Milliseconds 800

$targets = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
[void]$targets.Add($primaryExe)
try {{
    $wsh = New-Object -ComObject WScript.Shell
    foreach ($lnkDir in @(
        (Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar'),
        (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs')
    )) {{
        if (-not (Test-Path -LiteralPath $lnkDir)) {{ continue }}
        Get-ChildItem -LiteralPath $lnkDir -Filter '*.lnk' -ErrorAction SilentlyContinue | ForEach-Object {{
            try {{
                $t = $wsh.CreateShortcut($_.FullName).TargetPath
                if ($t -and ([System.IO.Path]::GetFileName($t) -ieq 'OfloNode.exe')) {{ [void]$targets.Add($t) }}
            }} catch {{ }}
        }}
    }}
}} catch {{ }}

# Save rollback backups before mutating primary install
$uiBak = "$primaryExe.rollback.bak"
$daemonPrimary = Join-Path $primaryDir 'oflo-node.exe'
$daemonBak = "$daemonPrimary.rollback.bak"
if (Test-Path -LiteralPath $primaryExe) {{ Copy-Item -LiteralPath $primaryExe -Destination $uiBak -Force -ErrorAction SilentlyContinue }}
if (Test-Path -LiteralPath $daemonPrimary) {{ Copy-Item -LiteralPath $daemonPrimary -Destination $daemonBak -Force -ErrorAction SilentlyContinue }}

$stagedUi = Get-ChildItem -LiteralPath $extractDir -Filter 'OfloNode.exe' -Recurse -File | Select-Object -First 1
$stagedDaemon = Get-ChildItem -LiteralPath $extractDir -Filter 'oflo-node.exe' -Recurse -File | Select-Object -First 1
$stagedVerifyd = Get-ChildItem -LiteralPath $extractDir -Filter 'oflo-verifyd.exe' -Recurse -File | Select-Object -First 1
$stagedIcon = Get-ChildItem -LiteralPath $extractDir -Filter 'app.ico' -Recurse -File | Select-Object -First 1
$smEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'server-mode.ps1' -Recurse -File | Select-Object -First 1
$trainEntry = Get-ChildItem -LiteralPath $extractDir -Filter 'cluster_worker_runner.py' -Recurse -File | Select-Object -First 1

$allOk = $true
foreach ($targetExe in $targets) {{
    $dir = Split-Path -Parent $targetExe
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    if ($stagedUi) {{
        $okUi = Copy-WithRetry $stagedUi.FullName $targetExe
        if (-not $okUi) {{ $allOk = $false }}
        Write-ApplyLog "Replaced OfloNode.exe target $targetExe : ok=$okUi"
    }}
    if ($stagedDaemon) {{
        $okD = Copy-WithRetry $stagedDaemon.FullName (Join-Path $dir 'oflo-node.exe')
        if (-not $okD) {{ $allOk = $false }}
    }}
    if ($stagedVerifyd) {{ [void](Copy-WithRetry $stagedVerifyd.FullName (Join-Path $dir 'oflo-verifyd.exe')) }}
    if ($stagedIcon) {{ [void](Copy-WithRetry $stagedIcon.FullName (Join-Path $dir 'app.ico')) }}
    if ($smEntry) {{
        $smDst = Join-Path $dir 'server-mode'
        New-Item -ItemType Directory -Path $smDst -Force | Out-Null
        Get-ChildItem -LiteralPath $smEntry.DirectoryName | ForEach-Object {{
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $smDst $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
        }}
    }}
    if ($trainEntry) {{
        $trDst = Join-Path $dir 'local-aide\training-staging'
        New-Item -ItemType Directory -Path $trDst -Force | Out-Null
        Get-ChildItem -LiteralPath $trainEntry.DirectoryName | ForEach-Object {{
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $trDst $_.Name) -Recurse -Force -ErrorAction SilentlyContinue
        }}
    }}
}}

$uk = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\OfloNode'
if (Test-Path -LiteralPath $uk) {{
    Set-ItemProperty -Path $uk -Name 'DisplayVersion' -Value $newVersion -ErrorAction SilentlyContinue
}}

$launched = $false
if (Test-Path -LiteralPath $primaryExe) {{
    $launched = Launch-NodeExe $primaryExe $primaryDir
}}

# 12-second post-launch health guard: verify daemon :11438 comes up healthy or automatically roll back!
$healthy = $false
if ($launched -and $allOk) {{
    for ($h = 0; $h -lt 24; $h++) {{
        Start-Sleep -Milliseconds 500
        try {{
            $r = Invoke-RestMethod -Uri 'http://127.0.0.1:11438/oflo/node/status' -TimeoutSec 2 -ErrorAction Stop
            if ($null -ne $r) {{ $healthy = $true; break }}
        }} catch {{ }}
    }}
}}

if ($healthy) {{
    $stateObj = @{{
        installedVersion = $newVersion
        installedSha256 = $newSha
        lastSource = $sourceLabel
        lastStatus = "Updated to v$newVersion ($sourceLabel)"
        lastError = ''
        lastUpdatedUtc = [DateTimeOffset]::UtcNow.ToString('o')
    }}
    try {{ ($stateObj | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $stateJsonPath -Encoding UTF8 }} catch {{ }}
    Remove-Item -LiteralPath $uiBak,$daemonBak -Force -ErrorAction SilentlyContinue
    Write-ApplyLog "Health check passed! Apply complete for OfloNode v$newVersion"
}} else {{
    Write-ApplyLog "WARNING: New OfloNode v$newVersion failed post-launch health check (allOk=$allOk launched=$launched); rolling back!"
    Stop-NodeWorkers
    Start-Sleep -Milliseconds 600
    if (Test-Path -LiteralPath $uiBak) {{ [void](Copy-WithRetry $uiBak $primaryExe) }}
    if (Test-Path -LiteralPath $daemonBak) {{ [void](Copy-WithRetry $daemonBak $daemonPrimary) }}
    if (Test-Path -LiteralPath $primaryExe) {{ [void](Launch-NodeExe $primaryExe $primaryDir) }}
    $failObj = @{{
        installedVersion = ''
        installedSha256 = ''
        lastSource = $sourceLabel
        lastStatus = "Rolled back failed update v$newVersion"
        lastError = 'post_launch_health_check_failed'
        lastUpdatedUtc = [DateTimeOffset]::UtcNow.ToString('o')
    }}
    try {{ ($failObj | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $stateJsonPath -Encoding UTF8 }} catch {{ }}
}}

Start-Sleep -Seconds 2
Remove-Item -LiteralPath $cleanupDir -Recurse -Force -ErrorAction SilentlyContinue
"#,
        extract_dir = ps_single_quote(&extract_dir.to_string_lossy()),
        primary_dir = ps_single_quote(&install_dir.to_string_lossy()),
        primary_exe = ps_single_quote(&primary_exe.to_string_lossy()),
        state_dir = ps_single_quote(&state_dir.to_string_lossy()),
        cleanup_dir = ps_single_quote(&cleanup_dir.to_string_lossy()),
        new_version = ps_single_quote(target_version),
        new_sha = ps_single_quote(sha256_hex),
        source_label = ps_single_quote(source_label),
    )
}

async fn handle_node_update_push(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Body,
) -> Response {
    if let Err(resp) = guard_cluster_req_scoped(&st, addr.ip(), &headers, AuthScope::WorkerWake) {
        return resp;
    }

    let install_dir = resolve_node_install_dir();
    if !is_standalone_node_installation(&install_dir, st.config_store.state_dir()) {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "ok": false,
                "restartInitiated": false,
                "deferred": false,
                "error": "not_standalone_oflo_node",
                "message": "This peer is running full Oflo (not standalone OfloNode); push offload-win-x64.zip to :11435/oflo/update/push instead."
            })),
        )
            .into_response();
    }

    let force = headers
        .get("x-oflo-update-force")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.eq_ignore_ascii_case("1") || s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if !force {
        let phase = st
            .local_worker_phase
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0;
        if matches!(
            phase,
            WorkerPhase::Training | WorkerPhase::UploadingDelta | WorkerPhase::PullingShard
        ) {
            return Json(json!({
                "ok": true,
                "restartInitiated": false,
                "deferred": true,
                "message": "Deferred OfloNode remote update while cluster training is active."
            }))
            .into_response();
        }
    }

    if st
        .node_update_in_progress
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
        )
        .is_err()
    {
        return Json(json!({
            "ok": true,
            "restartInitiated": false,
            "deferred": false,
            "updating": true,
            "message": "OfloNode remote update already in progress."
        }))
        .into_response();
    }

    struct InProgressGuard<'a> {
        flag: &'a std::sync::atomic::AtomicBool,
        keep_set: bool,
    }
    impl<'a> Drop for InProgressGuard<'a> {
        fn drop(&mut self) {
            if !self.keep_set {
                self.flag.store(false, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }
    let mut guard = InProgressGuard {
        flag: &st.node_update_in_progress,
        keep_set: false,
    };

    let target_version = headers
        .get("x-oflo-update-version")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().trim_start_matches('v').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "5.0.0".to_string());
    let expected_sha = headers
        .get("x-oflo-update-sha256")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let nonce: u64 = rand::random();
    let work_dir = std::env::temp_dir().join(format!("oflonode-lan-push-{nonce:016x}"));
    let zip_path = work_dir.join("oflo-node-win-x64.zip");
    let extract_dir = work_dir.join("extracted");
    if let Err(e) = tokio::fs::create_dir_all(&extract_dir).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": "temp_dir_failed", "message": e.to_string() })),
        )
            .into_response();
    }

    use futures_util::StreamExt;
    use tokio::io::AsyncWriteExt;

    let mut total_bytes: usize = 0;
    let mut hasher = Sha256::new();
    let write_res: Result<(), (StatusCode, &'static str, String)> = async {
        let raw_file = tokio::fs::File::create(&zip_path)
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, "disk_create_failed", e.to_string()))?;
        let mut writer = tokio::io::BufWriter::with_capacity(
            crate::cluster::model_relay::STREAM_CHUNK_BYTES,
            raw_file,
        );
        let mut stream = body.into_data_stream();
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res
                .map_err(|e| (StatusCode::BAD_REQUEST, "stream_read_error", e.to_string()))?;
            total_bytes = total_bytes.saturating_add(chunk.len());
            if total_bytes > MAX_NODE_UPDATE_PUSH_BYTES {
                return Err((
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "update_archive_too_large",
                    "OfloNode update archive exceeds 350 MB limit.".to_string(),
                ));
            }
            hasher.update(&chunk);
            writer
                .write_all(&chunk)
                .await
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, "disk_write_failed", e.to_string()))?;
        }
        writer
            .flush()
            .await
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, "disk_flush_failed", e.to_string()))?;
        Ok(())
    }
    .await;

    if let Err((status, code, msg)) = write_res {
        let _ = std::fs::remove_dir_all(&work_dir);
        return (status, Json(json!({ "ok": false, "error": code, "message": msg }))).into_response();
    }

    if total_bytes == 0 {
        let _ = std::fs::remove_dir_all(&work_dir);
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "empty_update_archive", "message": "Empty update archive payload." })),
        )
            .into_response();
    }

    let actual_sha = hex::encode(hasher.finalize());
    if !expected_sha.is_empty() && !actual_sha.eq_ignore_ascii_case(&expected_sha) {
        let _ = std::fs::remove_dir_all(&work_dir);
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "ok": false,
                "error": "sha256_mismatch",
                "message": format!("SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
            })),
        )
            .into_response();
    }

    let state_dir = st.config_store.state_dir().to_path_buf();
    let zip_clone = zip_path.clone();
    let extract_clone = extract_dir.clone();
    let work_clone = work_dir.clone();
    let install_clone = install_dir.clone();
    let ver_clone = target_version.clone();
    let sha_clone = actual_sha.clone();

    let verify_and_launch = tokio::task::spawn_blocking(move || -> Result<(), String> {
        let mut expand = Command::new("powershell.exe");
        expand
            .args([
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                "Expand-Archive -LiteralPath $env:OFLO_NODE_ZIP -DestinationPath $env:OFLO_NODE_EXT -Force",
            ])
            .env("OFLO_NODE_ZIP", &zip_clone)
            .env("OFLO_NODE_EXT", &extract_clone);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            expand.creation_flags(0x0800_0000);
        }
        let ex_out = expand
            .output()
            .map_err(|e| format!("Expand-Archive spawn failed: {e}"))?;
        if !ex_out.status.success() {
            return Err(format!(
                "Expand-Archive failed: {}",
                String::from_utf8_lossy(&ex_out.stderr).trim()
            ));
        }

        // Locate OfloNode.exe and oflo-node.exe recursively
        fn find_file_named(root: &Path, target_lower: &str) -> Option<PathBuf> {
            let mut stack = vec![root.to_path_buf()];
            while let Some(dir) = stack.pop() {
                if let Ok(entries) = std::fs::read_dir(&dir) {
                    for ent in entries.flatten() {
                        let p = ent.path();
                        if p.is_dir() {
                            stack.push(p);
                        } else if p
                            .file_name()
                            .map(|n| n.to_string_lossy().eq_ignore_ascii_case(target_lower))
                            .unwrap_or(false)
                        {
                            return Some(p);
                        }
                    }
                }
            }
            None
        }

        let staged_ui = find_file_named(&extract_clone, "oflonode.exe")
            .ok_or_else(|| "Archive missing OfloNode.exe".to_string())?;
        let staged_daemon = find_file_named(&extract_clone, "oflo-node.exe")
            .ok_or_else(|| "Archive missing oflo-node.exe".to_string())?;

        if std::fs::metadata(&staged_ui).map(|m| m.len()).unwrap_or(0) < 512 * 1024 {
            return Err("Staged OfloNode.exe is unexpectedly small/corrupt".to_string());
        }
        if std::fs::metadata(&staged_daemon).map(|m| m.len()).unwrap_or(0) < 256 * 1024 {
            return Err("Staged oflo-node.exe is unexpectedly small/corrupt".to_string());
        }

        // Pre-flight dual self-test BEFORE touching live binaries!
        for (label, bin) in [("oflo-node.exe", &staged_daemon), ("OfloNode.exe", &staged_ui)] {
            let mut st_cmd = Command::new(bin);
            st_cmd.arg("--self-test").env("LOCAL_AIDE_STATE_DIR", &state_dir);
            if let Some(p) = bin.parent() {
                st_cmd.current_dir(p);
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                st_cmd.creation_flags(0x0800_0000);
            }
            let out = st_cmd
                .output()
                .map_err(|e| format!("Failed running {label} --self-test: {e}"))?;
            if !out.status.success() {
                let err_txt = String::from_utf8_lossy(&out.stderr);
                return Err(format!(
                    "Staged {label} --self-test failed (exit {:?}): {}",
                    out.status.code(),
                    err_txt.trim()
                ));
            }
        }

        let script_path = work_clone.join("apply-oflonode-update.ps1");
        let script = build_node_apply_script(
            &extract_clone,
            &install_clone,
            &state_dir,
            &work_clone,
            &ver_clone,
            &sha_clone,
            "lan-push",
        );
        std::fs::write(&script_path, script.as_bytes())
            .map_err(|e| format!("Failed writing applier script: {e}"))?;

        let mut apply_cmd = Command::new("powershell.exe");
        apply_cmd.args([
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            &script_path.to_string_lossy(),
        ]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW (0x08000000) | DETACHED_PROCESS (0x00000008)
            apply_cmd.creation_flags(0x0800_0008);
        }
        apply_cmd
            .spawn()
            .map_err(|e| format!("Failed launching OfloNode applier: {e}"))?;
        Ok(())
    })
    .await;

    match verify_and_launch {
        Ok(Ok(())) => {
            guard.keep_set = true;
            Json(json!({
                "ok": true,
                "restartInitiated": true,
                "deferred": false,
                "targetVersion": target_version,
                "sha256": actual_sha,
                "message": format!("Verified OfloNode v{target_version} ({:.1} MB) — applying with rollback protection and restarting...", total_bytes as f64 / (1024.0 * 1024.0))
            }))
            .into_response()
        }
        Ok(Err(err)) => {
            let _ = std::fs::remove_dir_all(&work_dir);
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({
                    "ok": false,
                    "restartInitiated": false,
                    "deferred": false,
                    "error": "verification_failed",
                    "message": err
                })),
            )
                .into_response()
        }
        Err(join_err) => {
            let _ = std::fs::remove_dir_all(&work_dir);
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "ok": false,
                    "restartInitiated": false,
                    "deferred": false,
                    "error": "internal_apply_error",
                    "message": join_err.to_string()
                })),
            )
                .into_response()
        }
    }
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
    // Persist primary `clean_ip` + ALL alternate Server PC LAN/Ethernet/Wi-Fi IPs returned by
    // `/pair/claim`, then immediately retarget or spawn the local WorkerAgent with full multi-NIC pool!
    let mut backup_ips: Vec<String> = Vec::new();
    {
        let mut post_cfg = st.config_store.load();
        post_cfg
            .cluster
            .manual_peer_ips
            .retain(|ip| !ip.eq_ignore_ascii_case(&clean_ip));
        post_cfg.cluster.manual_peer_ips.insert(0, clean_ip.clone());
        for extra_ip in &claimed.lan_ips {
            if let Ok(clean_extra) = lan_policy::validate_cluster_peer_ip(extra_ip, allow_ll) {
                if !clean_extra.eq_ignore_ascii_case(&clean_ip) {
                    if !backup_ips
                        .iter()
                        .any(|b| b.eq_ignore_ascii_case(&clean_extra))
                    {
                        backup_ips.push(clean_extra.clone());
                    }
                    if !post_cfg
                        .cluster
                        .manual_peer_ips
                        .iter()
                        .any(|ip| ip.eq_ignore_ascii_case(&clean_extra))
                    {
                        post_cfg.cluster.manual_peer_ips.push(clean_extra);
                    }
                }
            }
        }
        post_cfg.cluster.enabled = true;
        post_cfg.lan_host = Some(crate::models::LanHostBinding {
            host_name: if claimed.host_name.trim().is_empty() {
                clean_ip.clone()
            } else {
                claimed.host_name.clone()
            },
            ip: clean_ip.clone(),
            router_port: 11434,
            monitor_port,
            paired_at_utc: Utc::now(),
        });
        let _ = st.config_store.save(post_cfg, false);
    }
    let paired_token = st
        .pairing
        .get_paired_host_token()
        .unwrap_or_else(|| claimed.token.clone());
    let _ = st.retarget_or_spawn_worker_endpoints(&clean_ip, &backup_ips, &paired_token, Some(mode));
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
    if let Some(wc) = st
        .worker_control
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
    {
        wc.set_transport_mode(mode);
    }
    st.refresh_local_network_profile();
    st.network_refresh_notify.notify_waiters();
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

// ============================================================================
// Native Rust Backend Control & Supervision Endpoints (/oflo/backend/*)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BackendGpuTelemetryEntry {
    index: u32,
    name: String,
    utilization_pct: f64,
    vram_used_mb: u64,
    vram_total_mb: u64,
    temp_c: f64,
    power_draw_w: Option<f64>,
    power_limit_w: Option<f64>,
}

fn shared_router_push_client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .tcp_nodelay(true)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .no_proxy()
            .pool_max_idle_per_host(4)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

fn query_nvidia_smi_telemetry() -> Vec<BackendGpuTelemetryEntry> {
    type GpuTelemCache = (std::time::Instant, Vec<BackendGpuTelemetryEntry>);
    static TELEM_CACHE: std::sync::OnceLock<std::sync::Mutex<Option<GpuTelemCache>>> =
        std::sync::OnceLock::new();
    let lock = TELEM_CACHE.get_or_init(|| std::sync::Mutex::new(None));
    if let Ok(guard) = lock.lock() {
        if let Some((ts, ref cached)) = *guard {
            if ts.elapsed() < Duration::from_secs(2) {
                return cached.clone();
            }
        }
    }

    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let Ok(output) = cmd.output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

    // Hoist `nvidia-smi pmon -c 1 -s u` once outside the per-GPU loop so multi-GPU rigs
    // never spawn N child processes per telemetry poll.
    let mut pmon_sm_by_gpu: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
    let mut pmon_cmd = Command::new("nvidia-smi");
    pmon_cmd.args(["pmon", "-c", "1", "-s", "u"]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        pmon_cmd.creation_flags(0x0800_0000);
    }
    if let Ok(po) = pmon_cmd.output() {
        if po.status.success() {
            for pl in String::from_utf8_lossy(&po.stdout).lines() {
                let t = pl.trim();
                if t.is_empty() || t.starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = t.split_whitespace().collect();
                if cols.len() >= 4 {
                    if let (Ok(gidx), Ok(sm)) = (cols[0].parse::<u32>(), cols[3].parse::<f64>()) {
                        if sm.is_finite() && sm > 0.0 {
                            *pmon_sm_by_gpu.entry(gidx).or_insert(0.0) += sm;
                        }
                    }
                }
            }
        }
    }

    let text = String::from_utf8_lossy(&output.stdout);
    let mut gpus = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() < 6 {
            continue;
        }
        let index = parts[0].trim().parse::<u32>().unwrap_or(gpus.len() as u32);
        let name = parts[1].trim().to_string();
        let mut utilization_pct = parts[2].trim().parse::<f64>().unwrap_or(0.0);
        let vram_used_mb = parts[3].trim().parse::<f64>().unwrap_or(0.0).round() as u64;
        let vram_total_mb = parts[4].trim().parse::<f64>().unwrap_or(0.0).round() as u64;
        let temp_c = parts[5].trim().parse::<f64>().unwrap_or(0.0);
        let power_draw_w = parts.get(6).and_then(|s| s.trim().parse::<f64>().ok());
        let power_limit_w = parts.get(7).and_then(|s| s.trim().parse::<f64>().ok());
        // On Windows WDDM Blackwell/RTX GPUs, nvidia-smi utilization.gpu can stall on the 3D ring (e.g. 6%)
        // while CUDA compute engines run at 99-100%; merge hoisted pmon SM% when available.
        if let Some(&sm_sum) = pmon_sm_by_gpu.get(&index) {
            if sm_sum > utilization_pct {
                utilization_pct = sm_sum.min(100.0);
            }
        }
        gpus.push(BackendGpuTelemetryEntry {
            index,
            name,
            utilization_pct,
            vram_used_mb,
            vram_total_mb,
            temp_c,
            power_draw_w,
            power_limit_w,
        });
    }
    if let Ok(mut guard) = lock.lock() {
        *guard = Some((std::time::Instant::now(), gpus.clone()));
    }
    gpus
}

async fn handle_backend_telemetry(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let cfg = st.config_store.load();
    let training_dir = st.config_store.resolve_training_dir(Some(&cfg));
    let (gpus, ram_total_mb, ram_free_mb) = tokio::task::spawn_blocking(|| {
        let gpus = query_nvidia_smi_telemetry();
        let (ram_total, ram_free, _, _) = probe_ram_profile(false);
        (gpus, ram_total, ram_free)
    })
    .await
    .unwrap_or_default();

    let ram_used_mb = ram_total_mb.saturating_sub(ram_free_mb);
    let training_lock = st.evaluate_training_lock();
    let cluster_training_active = st.is_cluster_training_active();
    let cluster_training = st.cluster_training_status_snapshot();
    let mut training_status_json: Option<Value> = fs::read_to_string(
        training_dir.join("state").join("training-status.json"),
    )
    .ok()
    .and_then(|raw| serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')).ok());
    if !cluster_training_active && !training_lock.active_locked {
        if let Some(Value::Object(ref mut obj)) = training_status_json {
            obj.insert("active".to_string(), json!(false));
            obj.insert("clusterTrainingActive".to_string(), json!(false));
            obj.insert("state".to_string(), json!("idle"));
        }
    }

    Json(json!({
        "ok": true,
        "timestampUtc": Utc::now().to_rfc3339(),
        "gpus": gpus,
        "ramTotalMb": ram_total_mb,
        "ramUsedMb": ram_used_mb,
        "ramFreeMb": ram_free_mb,
        "clusterTrainingActive": cluster_training_active,
        "trainingLock": {
            "activeLocked": training_lock.active_locked,
            "pidAlive": training_lock.pid_alive,
            "livePid": training_lock.live_pid,
            "pausedForQuery": training_lock.paused_for_query,
            "reason": training_lock.reason,
        },
        "clusterTraining": cluster_training,
        "trainingStatus": training_status_json,
    }))
    .into_response()
}

#[derive(Deserialize, Default)]
struct BackendLogsQuery {
    #[serde(default)]
    tail: Option<usize>,
}

fn find_latest_training_log(training_dir: &Path) -> Option<PathBuf> {
    let candidate_dirs = [
        training_dir.join("logs"),
        training_dir.join("state"),
        training_dir.to_path_buf(),
    ];
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for dir in &candidate_dirs {
        let Ok(rd) = fs::read_dir(dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let is_log = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("log"));
            if !is_log {
                continue;
            }
            let mtime = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .unwrap_or(std::time::UNIX_EPOCH);
            if best.as_ref().is_none_or(|(bt, _)| mtime > *bt) {
                best = Some((mtime, path));
            }
        }
    }
    best.map(|(_, p)| p)
}

async fn handle_backend_training_logs(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<BackendLogsQuery>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let tail = q.tail.unwrap_or(80).clamp(1, 2000);
    let cfg = st.config_store.load();
    let training_dir = st.config_store.resolve_training_dir(Some(&cfg));
    let Some(log_path) = find_latest_training_log(&training_dir) else {
        return Json(json!({
            "ok": true,
            "logPath": Value::Null,
            "totalLines": 0,
            "tail": tail,
            "lines": [],
            "text": "",
        }))
        .into_response();
    };
    let raw = match fs::read(&log_path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": format!("Failed reading log file: {e}") })),
            )
                .into_response();
        }
    };
    let all_lines: Vec<String> = raw.lines().map(String::from).collect();
    let total_lines = all_lines.len();
    let start_idx = total_lines.saturating_sub(tail);
    let slice: Vec<String> = all_lines[start_idx..].to_vec();
    let text = slice.join("\n");
    Json(json!({
        "ok": true,
        "logPath": log_path.to_string_lossy(),
        "totalLines": total_lines,
        "tail": tail,
        "lines": slice,
        "text": text,
    }))
    .into_response()
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct BackendTrainingSupervisorStartRequest {
    #[serde(default)]
    training_dir: Option<String>,
    #[serde(default)]
    config_path: Option<String>,
    #[serde(default)]
    max_rounds: Option<u32>,
    #[serde(default)]
    profile_index: Option<u32>,
    #[serde(default)]
    window_end_epoch: Option<f64>,
    #[serde(default)]
    stage_on_exit: Option<bool>,
}

fn read_lockfile_pid(path: &Path) -> u32 {
    let Ok(raw) = fs::read_to_string(path) else {
        return 0;
    };
    let trimmed = raw.trim_start_matches('\u{feff}').trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(pid) = val.get("pid").and_then(Value::as_u64) {
            return pid as u32;
        }
    }
    trimmed.parse::<u32>().unwrap_or(0)
}

/// Inspects training lockfiles under `{training_dir}/state/`.
/// Returns `Ok(cleaned_lock_names)` if no live PID owns a lock, or `Err(live_pid)` if alive.
fn clean_stale_training_lockfiles(state_dir: &Path) -> Result<Vec<String>, u32> {
    let lock_names = ["run-lock.json", "trainer.lock", "training.lock"];
    let mut cleaned = Vec::new();
    for name in lock_names {
        let p = state_dir.join(name);
        if !p.is_file() {
            continue;
        }
        let pid = read_lockfile_pid(&p);
        if pid > 0 && is_process_alive(pid) {
            return Err(pid);
        }
        if fs::remove_file(&p).is_ok() {
            cleaned.push(name.to_string());
        }
    }
    Ok(cleaned)
}

fn resolve_training_python_exe(training_dir: &Path) -> PathBuf {
    #[cfg(windows)]
    let venv_py = training_dir.join(".venv").join("Scripts").join("python.exe");
    #[cfg(not(windows))]
    let venv_py = training_dir.join(".venv").join("bin").join("python");

    if venv_py.is_file() {
        venv_py
    } else {
        PathBuf::from("python")
    }
}

async fn handle_backend_training_supervisor_start(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
    body: Option<Json<BackendTrainingSupervisorStartRequest>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let cfg = st.config_store.load();
    let training_dir = req
        .training_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| st.config_store.resolve_training_dir(Some(&cfg)));

    let script_path = training_dir.join("continuous_trainer.py");
    if !script_path.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "ok": false,
                "error": "continuous_trainer_not_found",
                "path": script_path.to_string_lossy(),
            })),
        )
            .into_response();
    }

    // Check existing owned child first
    {
        let mut guard = st
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut child) = guard.worker_child {
            if child.is_alive() {
                return (
                    StatusCode::CONFLICT,
                    Json(json!({
                        "ok": false,
                        "error": "training_supervisor_already_running",
                        "pid": child.pid(),
                    })),
                )
                    .into_response();
            } else {
                guard.worker_child = None;
            }
        }
    }

    let state_dir = training_dir.join("state");
    let logs_dir = training_dir.join("logs");
    let _ = fs::create_dir_all(&state_dir);
    let _ = fs::create_dir_all(&logs_dir);

    let cleaned_locks = match clean_stale_training_lockfiles(&state_dir) {
        Ok(c) => c,
        Err(live_pid) => {
            return (
                StatusCode::CONFLICT,
                Json(json!({
                    "ok": false,
                    "error": "training_already_running",
                    "pid": live_pid,
                })),
            )
                .into_response();
        }
    };
    let _ = fs::remove_file(state_dir.join("stop-requested.flag"));
    let _ = fs::remove_file(state_dir.join("pause-for-query.json"));

    let bound_port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());
    let port = if bound_port > 0 {
        bound_port
    } else {
        DEFAULT_CLUSTER_DAEMON_PORT
    };
    let coordinator_url = format!("http://127.0.0.1:{port}");
    let token = st.pairing.get_expected_host_token().unwrap_or_default();
    let config_path = req
        .config_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| training_dir.join("config.json"));

    let python_exe = resolve_training_python_exe(&training_dir);
    let log_name = format!(
        "continuous-trainer-{}.log",
        Utc::now().format("%Y%m%d-%H%M%S")
    );
    let log_path = logs_dir.join(log_name);

    let mut cmd = Command::new(&python_exe);
    cmd.arg(&script_path)
        .arg("--config")
        .arg(&config_path)
        .arg("--coordinator-url")
        .arg(&coordinator_url)
        .arg("--node-id")
        .arg(&st.node_id)
        .current_dir(&training_dir)
        .env("OFLO_TRAINING_DIR", &training_dir)
        .env("OFLO_CLUSTER_COORDINATOR_URL", &coordinator_url)
        .env("PYTHONUNBUFFERED", "1");
    if !token.trim().is_empty() {
        cmd.env("OFLO_CLUSTER_TOKEN", token.trim());
    }
    if let Some(max_rounds) = req.max_rounds {
        cmd.arg("--max-rounds").arg(max_rounds.to_string());
    }
    if let Some(profile_index) = req.profile_index {
        cmd.arg("--profile-index").arg(profile_index.to_string());
    }
    if let Some(window_end) = req.window_end_epoch {
        if window_end > 0.0 {
            cmd.arg("--window-end-epoch").arg(format!("{window_end}"));
        }
    }
    if req.stage_on_exit.unwrap_or(false) {
        cmd.arg("--stage-on-exit");
    }
    if let Ok(log_file) = fs::File::create(&log_path) {
        if let Ok(err_file) = log_file.try_clone() {
            cmd.stdout(std::process::Stdio::from(log_file));
            cmd.stderr(std::process::Stdio::from(err_file));
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }

    let child = match ZeroZombieChildGuard::spawn(cmd) {
        Ok(c) => c,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "ok": false,
                    "error": format!("Failed spawning continuous_trainer.py: {e}"),
                })),
            )
                .into_response();
        }
    };
    let pid = child.pid();
    let now_iso = Utc::now().to_rfc3339();
    let lock_payload = json!({
        "pid": pid,
        "startedUtc": now_iso,
        "launcher": "oflo-rust-supervisor",
        "coordinatorUrl": coordinator_url,
        "logPath": log_path.to_string_lossy(),
    });
    let _ = fs::write(
        state_dir.join("run-lock.json"),
        serde_json::to_string_pretty(&lock_payload).unwrap_or_default(),
    );

    {
        let mut guard = st
            .cluster_training
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.status.active = true;
        guard.status.updated_utc = Some(now_iso);
        if guard.status.base_model.is_empty() && !cfg.active_model.tag.trim().is_empty() {
            guard.status.base_model = cfg.active_model.tag.clone();
        }
        guard.worker_child = Some(child);
    }

    Json(json!({
        "ok": true,
        "pid": pid,
        "coordinatorUrl": coordinator_url,
        "logPath": log_path.to_string_lossy(),
        "cleanedStaleLocks": cleaned_locks,
    }))
    .into_response()
}

async fn handle_backend_training_supervisor_stop(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    if let Err(resp) = guard_cluster_req(&st, addr.ip(), &headers) {
        return resp;
    }
    let cfg = st.config_store.load();
    let state_dir = st.config_store.resolve_training_dir(Some(&cfg)).join("state");
    let _ = fs::create_dir_all(&state_dir);
    let _ = fs::write(
        state_dir.join("stop-requested.flag"),
        Utc::now().to_rfc3339(),
    );
    let (was_active, snap) = st
        .stop_container_training("backend_supervisor_stop", None)
        .await;
    st.notify_orchestrator_training_ended();
    let cleaned_locks = clean_stale_training_lockfiles(&state_dir).unwrap_or_default();
    Json(json!({
        "ok": true,
        "wasActive": was_active,
        "cleanedStaleLocks": cleaned_locks,
        "status": snap,
    }))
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
        let mut coord_cfg = OfloConfig {
            role: OfloRole::Cluster,
            machine_name: "MAIN-CLUSTER-SERVER".into(),
            ..OfloConfig::default()
        };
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
                    ..ClusterTrainingPlanRequest::default()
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
                    ..ClusterTrainingPlanRequest::default()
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
                    ..ClusterTrainingPlanRequest::default()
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

        // 3. Migrate legacy v2.4 upload-delta/checkpoint test to canonical v2.5 round endpoints
        let req_client = reqwest::Client::new();
        let begin_resp = req_client
            .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/begin", lan_addr.port()))
            .json(&json!({
                "sessionId": "sess-v25-test",
                "round": 1,
                "baseModelTag": "qwen3-coder:30b",
                "baseModelDigest": "d30b",
                "totalSamples": 400
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(begin_resp.status(), StatusCode::OK);

        // Legacy v2.4 routes MUST be deleted (404 Not Found)!
        let legacy_up = req_client
            .post(format!("http://127.0.0.1:{}/oflo/cluster/train/upload-delta", lan_addr.port()))
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(legacy_up.status(), StatusCode::NOT_FOUND);
        let legacy_cp = req_client
            .get(format!("http://127.0.0.1:{}/oflo/cluster/train/checkpoint/1", lan_addr.port()))
            .send()
            .await
            .unwrap();
        assert_eq!(legacy_cp.status(), StatusCode::NOT_FOUND);

        // Tampered SHA-256 on v2.5 delta route MUST be rejected with HTTP 400!
        let d1_bytes = br#"{"tensors":{"lora_A":[1.0,2.0],"lora_B":[3.0,4.0]}}"#;
        let d1_sha = hex::encode(Sha256::digest(d1_bytes));
        let tamper_resp = req_client
            .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/delta", lan_addr.port()))
            .header("X-Oflo-Node-Id", "server-main")
            .header("X-Oflo-Sample-Count", "100")
            .header("X-Oflo-Sha256", "0".repeat(64))
            .body(d1_bytes.to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(tamper_resp.status(), StatusCode::BAD_REQUEST);

        // Valid binary delta upload #1 and #2
        let up1 = req_client
            .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/delta", lan_addr.port()))
            .header("X-Oflo-Node-Id", "server-main")
            .header("X-Oflo-Sample-Count", "300")
            .header("X-Oflo-Actual-Trained-Samples", "300")
            .header("X-Oflo-Steps-Completed", "10")
            .header("X-Oflo-Samples-Per-Sec", "3.0")
            .header("X-Oflo-Sha256", &d1_sha)
            .body(d1_bytes.to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(up1.status(), StatusCode::OK);

        let d2_bytes = br#"{"tensors":{"lora_A":[5.0,6.0],"lora_B":[7.0,8.0]}}"#;
        let d2_sha = hex::encode(Sha256::digest(d2_bytes));
        let up2 = req_client
            .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/delta", lan_addr.port()))
            .header("X-Oflo-Node-Id", "oflo-node-rig")
            .header("X-Oflo-Sample-Count", "100")
            .header("X-Oflo-Sha256", &d2_sha)
            .body(d2_bytes.to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(up2.status(), StatusCode::OK);

        // 4. Upload & fetch merged checkpoint with X-Oflo-Sha256 + If-None-Match 304 Not Modified!
        let cp_payload = br#"{"tensors":{"lora_A":[2.0,3.0]}}"#;
        let cp_up = req_client
            .post(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/checkpoint", lan_addr.port()))
            .body(cp_payload.to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(cp_up.status(), StatusCode::OK);
        let cp_sha = cp_up.headers().get("x-oflo-sha256").unwrap().to_str().unwrap().to_string();

        let cp_get = req_client
            .get(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/checkpoint", lan_addr.port()))
            .send()
            .await
            .unwrap();
        assert_eq!(cp_get.status(), StatusCode::OK);
        assert_eq!(cp_get.headers().get("x-oflo-sha256").unwrap().to_str().unwrap(), cp_sha);
        assert_eq!(cp_get.bytes().await.unwrap().as_ref(), cp_payload);

        let cp_304 = req_client
            .get(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/1/checkpoint", lan_addr.port()))
            .header("If-None-Match", format!("\"{cp_sha}\""))
            .send()
            .await
            .unwrap();
        assert_eq!(cp_304.status(), StatusCode::NOT_MODIFIED);

        let cp_missing = req_client
            .get(format!("http://127.0.0.1:{}/oflo/cluster/train/rounds/99/checkpoint", lan_addr.port()))
            .send()
            .await
            .unwrap();
        assert_eq!(cp_missing.status(), StatusCode::NOT_FOUND);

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
                None,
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

        let mut server_cfg = OfloConfig {
            role: OfloRole::Cluster,
            machine_name: "MAIN-SERVER".into(),
            ..OfloConfig::default()
        };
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
        // Register active lease for oflo-node-1 (Shared Contract B: contributingNodes strictly reflects active leases).
        sup_inner.lease_registry.upsert_heartbeat(
            Utc::now(),
            ClusterNodeCapability {
                node_id: "oflo-node-1".into(),
                host_name: "NODE-PC".into(),
                role: "node".into(),
                contribute_hardware: true,
                online: true,
                gpu_name: "RTX 4070".into(),
                vram_total_mb: 12_288,
                vram_free_mb: 10_240,
                ram_total_mb: 32_768,
                preferred_ip: "192.168.1.30".into(),
                ..ClusterNodeCapability::default()
            },
            None,
            Some(12),
        ).unwrap();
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

    #[tokio::test]
    async fn train_round_begin_prevents_heartbeat_overwrite_and_session_end_resets_state() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.machine_name = "ServerPC".to_string();
        cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".to_string();
        cfg.active_model.digest = "sha256:abc123".to_string();
        cfg.active_model.size_bytes = 32_034_705_728;
        let train_dir = tmp.path().join("training");
        fs::create_dir_all(train_dir.join("logs")).unwrap();
        fs::create_dir_all(train_dir.join("state")).unwrap();
        fs::write(
            train_dir.join("logs").join("continuous-trainer-test.log"),
            "line-1\nline-2\nline-3\n",
        )
        .unwrap();
        fs::write(
            train_dir.join("state").join("run-lock.json"),
            r#"{"pid": 99999999}"#,
        )
        .unwrap();
        cfg.training_dir = train_dir.to_string_lossy().to_string();
        store.save(cfg, false).unwrap();

        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
        sup.router_push_url.lock().unwrap().clear();

        // Give local coordinator 24 GB VRAM / 64 GB RAM profile for deterministic test
        {
            let mut lp = sup.local_profile.lock().unwrap();
            lp.ram_total_mb = 65_536;
            lp.ram_free_mb = 50_000;
            lp.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "Test-24GB".into(),
                vram_total_mb: 24_576,
                vram_free_mb: 23_800,
                ..GpuDeviceSpec::default()
            }];
        }
        *sup.local_capability_override.lock().unwrap() = Some(ClusterNodeCapability {
            node_id: sup.node_id.clone(),
            host_name: "TestServerPC".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            gpu_name: "Test-24GB".into(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            gpu_bw_gbps: Some(1008.0),
            link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.1".into(),
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        });

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Register remote DESKTOP-UG77E1I worker via heartbeat
        let host_cap = json!({
            "nodeId": "node-desktop-ug77e1i",
            "hostName": "DESKTOP-UG77E1I",
            "role": "host",
            "contributeHardware": true,
            "online": true,
            "gpuName": "NVIDIA GeForce RTX 5080",
            "vramTotalMb": 16303,
            "vramFreeMb": 15600,
            "ramTotalMb": 31860,
            "ramFreeMb": 17200,
            "gpuBwGbps": 960.0,
            "linkClass": "ethernetSwitch",
            "preferredIp": "192.168.1.99",
            "trainingVenvReady": true,
            "unslothAvailable": true,
            "llamaCppReady": true,
            "workerPhase": "ready"
        });
        let hb1 = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
            .send()
            .await
            .unwrap();
        assert_eq!(hb1.status(), StatusCode::OK);
        assert!(!sup.is_cluster_training_active());

        // Begin training round 4 WITHOUT passing explicit model (tests tag+inflated bytes inference!)
        let begin_resp: Value = client
            .post(format!("{base}/oflo/cluster/train/rounds/begin"))
            .json(&json!({
                "sessionId": "sess-r4",
                "round": 4,
                "baseModelTag": "qwen4-35b-a3b:iq4xs",
                "baseModelDigest": "sha256:abc123",
                "parallelismMode": "data_parallel",
                "totalSamples": 100
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(begin_resp["ok"], true);
        assert!(
            sup.is_cluster_training_active(),
            "handle_train_round_begin MUST set is_cluster_training_active() == true"
        );
        assert!(sup.train_coordinator.has_active_round());

        // Verify remote worker lease has TrainShard assigned
        let lease_after_begin = sup
            .lease_registry
            .get_lease("node-desktop-ug77e1i")
            .expect("remote lease exists");
        assert!(
            matches!(lease_after_begin.assigned_work_unit, WorkUnitSpec::TrainShard { .. }),
            "Expected TrainShard after begin_round, got {:?}",
            lease_after_begin.assigned_work_unit
        );
        assert_eq!(lease_after_begin.assigned_training_tier, TrainingTier::CpuOffload);

        // Now trigger recompute_inference_pool_payload AND another heartbeat (3s later in live bug!)
        let _ = sup.recompute_inference_pool_payload(Utc::now());
        let hb2_json: Value = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(hb2_json["workUnit"]["kind"], "trainShard");
        assert_eq!(hb2_json["assignedTrainingTier"], "cpu_offload");
        let lease_after_hb = sup
            .lease_registry
            .get_lease("node-desktop-ug77e1i")
            .unwrap();
        assert!(
            matches!(lease_after_hb.assigned_work_unit, WorkUnitSpec::TrainShard { .. }),
            "recompute_inference_pool_payload MUST NEVER overwrite TrainShard with RpcBackbone!"
        );

        // Verify GET /oflo/cluster/train/status enriches participants with live lease telemetry
        let train_status: Value = client
            .get(format!("{base}/oflo/cluster/train/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(train_status["active"], true);
        assert_eq!(train_status["currentRound"], 4);
        let p_host = train_status["participants"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["nodeId"] == "node-desktop-ug77e1i")
            .expect("host participant present");
        assert_eq!(p_host["workerPhase"], "ready");
        assert_eq!(p_host["assignedTrainingTier"], "cpu_offload");

        // Verify shared worker snapshot contract + /oflo/cluster/worker/status + /oflo/cluster/status
        sup.set_local_worker_snapshot(
            WorkerPhase::Training,
            None,
            Some(42.5),
            Some(1.85),
            Some(WorkUnitSpec::Standby),
        );
        let worker_st: Value = client
            .get(format!("{base}/oflo/cluster/worker/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(worker_st["ok"], true);
        assert_eq!(worker_st["phase"], "training");
        assert_eq!(worker_st["throughputMetric"], 1.85);

        let cluster_st: Value = client
            .get(format!("{base}/oflo/cluster/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cluster_st["localWorkerPhase"], "training");
        assert_eq!(cluster_st["localWorkerThroughput"], 1.85);
        assert!(cluster_st.get("localWorkerWorkUnit").is_some());

        // Verify empty-body POST /oflo/cluster/worker/wake succeeds with 200 OK
        let wake_empty = client
            .post(format!("{base}/oflo/cluster/worker/wake"))
            .send()
            .await
            .unwrap();
        assert_eq!(wake_empty.status(), StatusCode::OK);

        // Verify native Rust backend endpoints (/oflo/backend/telemetry & /oflo/backend/training/logs)
        let logs_json: Value = client
            .get(format!("{base}/oflo/backend/training/logs?tail=2"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(logs_json["ok"], true);
        assert_eq!(logs_json["totalLines"], 3);
        assert_eq!(logs_json["lines"], json!(["line-2", "line-3"]));

        let telem_json: Value = client
            .get(format!("{base}/oflo/backend/telemetry"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(telem_json["ok"], true);
        assert_eq!(telem_json["clusterTrainingActive"], true);
        assert!(telem_json.get("gpus").and_then(Value::as_array).is_some());

        // Verify stale dead-PID lockfile cleanup helper
        let cleaned = clean_stale_training_lockfiles(&train_dir.join("state")).unwrap();
        assert_eq!(cleaned, vec!["run-lock.json".to_string()]);

        // Verify POST /oflo/cluster/train/session/end restores is_cluster_training_active() == false
        let end_resp: Value = client
            .post(format!("{base}/oflo/cluster/train/session/end"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(end_resp["ok"], true);
        assert_eq!(end_resp["wasActive"], true);
        assert_eq!(end_resp["active"], false);
        assert!(!sup.is_cluster_training_active());
        assert!(!sup.train_coordinator.has_active_round());

        let lease_after_end = sup
            .lease_registry
            .get_lease("node-desktop-ug77e1i")
            .unwrap();
        assert!(
            !matches!(lease_after_end.assigned_work_unit, WorkUnitSpec::TrainShard { .. }),
            "Session end must clear TrainShard from remote worker lease"
        );

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn engine_bundle_endpoints_heartbeat_version_and_local_capability() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let engine_dir = tmp.path().join("engine");
        let engine_bin = engine_dir.join("bin");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&engine_bin).unwrap();

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.machine_name = "ServerPC".to_string();
        store.save(cfg, false).unwrap();

        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
        sup.router_push_url.lock().unwrap().clear();

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // 1) Before engine bundle is built -> 404 on manifest and archive, heartbeat omits engineBundleVersion
        let pre_manifest = client
            .get(format!("{base}/oflo/cluster/engine-bundle/manifest"))
            .send()
            .await
            .unwrap();
        assert_eq!(pre_manifest.status(), StatusCode::NOT_FOUND);

        let pre_archive = client
            .get(format!("{base}/oflo/cluster/engine-bundle/archive"))
            .send()
            .await
            .unwrap();
        assert_eq!(pre_archive.status(), StatusCode::NOT_FOUND);

        let pre_hb: Value = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({
                "leaseTtlSec": 12,
                "capability": {
                    "nodeId": "node-worker-a",
                    "hostName": "WORKER-A",
                    "role": "host",
                    "contributeHardware": true,
                    "online": true,
                    "preferredIp": "192.168.1.55"
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(pre_hb.get("engineBundleVersion").is_none());

        // 2) Populate engine binaries and build bundle
        fs::write(engine_bin.join("ggml-rpc-server.exe"), b"MZ-FAKE-RPC-SERVER-BINARY").unwrap();
        fs::write(engine_bin.join("llama-server.exe"), b"MZ-FAKE-LLAMA-SERVER-BINARY").unwrap();
        fs::write(engine_bin.join("ggml-cuda.dll"), b"MZ-FAKE-CUDA-DLL-PAYLOAD-0123456789").unwrap();

        let built = sup
            .model_relay
            .build_or_refresh_engine_bundle(std::slice::from_ref(&engine_dir))
            .expect("engine bundle should build");
        assert!(built.has_rpc_server);
        assert!(built.has_llama_server);

        let local_cap = sup.local_coordinator_capability();
        assert!(local_cap.rpc_server_ready);
        assert!(local_cap.llama_cpp_ready);

        // 3) Manifest endpoint returns built EngineBundleManifest
        let manifest_resp = client
            .get(format!("{base}/oflo/cluster/engine-bundle/manifest"))
            .send()
            .await
            .unwrap();
        assert_eq!(manifest_resp.status(), StatusCode::OK);
        let manifest_json: Value = manifest_resp.json().await.unwrap();
        assert_eq!(manifest_json["versionSha256"], built.version_sha256);
        assert_eq!(manifest_json["hasRpcServer"], true);
        assert_eq!(manifest_json["hasLlamaServer"], true);

        // 4) Archive endpoint streams full tar + SHA-256 ETag, 206 Range, and 304 If-None-Match
        let expected_etag = format!("\"{}\"", built.version_sha256);
        let full_resp = client
            .get(format!("{base}/oflo/cluster/engine-bundle/archive"))
            .send()
            .await
            .unwrap();
        assert_eq!(full_resp.status(), StatusCode::OK);
        assert_eq!(
            full_resp.headers().get(header::ETAG).and_then(|v| v.to_str().ok()),
            Some(expected_etag.as_str())
        );
        assert_eq!(
            full_resp.headers().get("X-Oflo-Sha256").and_then(|v| v.to_str().ok()),
            Some(built.version_sha256.as_str())
        );
        let full_bytes = full_resp.bytes().await.unwrap();
        assert_eq!(full_bytes.len() as u64, built.byte_length);

        let range_resp = client
            .get(format!("{base}/oflo/cluster/engine-bundle/archive"))
            .header(header::RANGE, "bytes=0-63")
            .send()
            .await
            .unwrap();
        assert_eq!(range_resp.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(
            range_resp.headers().get(header::ETAG).and_then(|v| v.to_str().ok()),
            Some(expected_etag.as_str())
        );
        let slice = range_resp.bytes().await.unwrap();
        assert_eq!(slice.as_ref(), &full_bytes[0..64]);

        let not_mod = client
            .get(format!("{base}/oflo/cluster/engine-bundle/archive"))
            .header(header::IF_NONE_MATCH, &expected_etag)
            .send()
            .await
            .unwrap();
        assert_eq!(not_mod.status(), StatusCode::NOT_MODIFIED);

        // 5) Heartbeat directive carries engineBundleVersion matching built manifest SHA-256
        let post_hb: Value = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({
                "leaseTtlSec": 12,
                "capability": {
                    "nodeId": "node-worker-a",
                    "hostName": "WORKER-A",
                    "role": "host",
                    "contributeHardware": true,
                    "online": true,
                    "preferredIp": "192.168.1.55"
                }
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(post_hb["engineBundleVersion"], built.version_sha256);

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn cluster_status_deduplicates_host_entries_and_watchdog_clears_stale_training() {
        let tmp = TempDir::new().unwrap();
        let sup = make_test_supervisor(&tmp, Some(true), false);
        sup.router_push_url.lock().unwrap().clear();

        {
            let mut cfg = sup.config_store.load();
            cfg.machine_name = "MAIN-SERVER".to_string();
            cfg.cluster.set_node_mode(ClusterMachineRole::Server);
            sup.config_store.save(cfg, false).unwrap();

            let mut local = sup.local_profile.lock().unwrap();
            local.node_id = "node-main-server".to_string();
            local.host_name = "MAIN-SERVER".to_string();
            local.lan_ip = "192.168.1.10".to_string();
            local.is_coordinator = true;
            local.node_mode = ClusterMachineRole::Server;
            local.contribute_host_hardware = true;
            local.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 5090".into(),
                vram_total_mb: 24_576,
                vram_free_mb: 23_000,
                ..GpuDeviceSpec::default()
            }];
        }

        // Inject duplicate Host PC entries directly into `peers` (simulating stale + reconnected IDs)
        {
            let mut peers = sup.peers.lock().unwrap();
            peers.insert(
                "DESKTOP-UG77E1I".to_string(),
                NodeHardwareProfile {
                    node_id: "DESKTOP-UG77E1I".into(),
                    host_name: "DESKTOP-UG77E1I".into(),
                    lan_ip: "192.168.1.99".into(),
                    is_coordinator: false,
                    node_mode: ClusterMachineRole::Host,
                    contribute_host_hardware: true,
                    online: false,
                    ..NodeHardwareProfile::default()
                },
            );
            peers.insert(
                "node-desktop-ug77e1i".to_string(),
                NodeHardwareProfile {
                    node_id: "node-desktop-ug77e1i".into(),
                    host_name: "DESKTOP-UG77E1I".into(),
                    lan_ip: "192.168.1.99".into(),
                    is_coordinator: false,
                    node_mode: ClusterMachineRole::Host,
                    contribute_host_hardware: true,
                    online: true,
                    gpus: vec![GpuDeviceSpec {
                        index: 0,
                        name: "RTX 5080".into(),
                        vram_total_mb: 16_384,
                        vram_free_mb: 15_000,
                        ..GpuDeviceSpec::default()
                    }],
                    ..NodeHardwareProfile::default()
                },
            );
        }

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Send heartbeats from both IDs for the same Host PC + a host contribution report under a 3rd ID
        for nid in ["DESKTOP-UG77E1I", "node-desktop-ug77e1i"] {
            let resp = client
                .post(format!("{base}/oflo/cluster/heartbeat"))
                .json(&json!({
                    "leaseTtlSec": 15,
                    "capability": {
                        "nodeId": nid,
                        "hostName": "DESKTOP-UG77E1I",
                        "role": "host",
                        "contributeHardware": true,
                        "online": true,
                        "preferredIp": "192.168.1.99",
                        "vramTotalMb": 16384,
                        "vramFreeMb": 15000
                    }
                }))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        }

        let _ = sup.record_host_contribution_at(
            &HostContributionReport {
                node_id: "host-desktop-ug77e1i".into(),
                machine_name: "DESKTOP-UG77E1I".into(),
                lan_ip: "192.168.1.99".into(),
                contribute_host_hardware: true,
                gpu_name: "RTX 5080".into(),
                vram_total_mb: 16_384,
                vram_used_mb: 1_384,
                ram_total_mb: 32_768,
                util_pct: 12.0,
            },
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 99)),
            Utc::now(),
        );

        let status: Value = client
            .get(format!("{base}/oflo/cluster/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();

        let leases = status["leases"].as_array().unwrap();
        assert_eq!(leases.len(), 1, "expected 1 deduped lease, got {leases:?}");
        assert_eq!(leases[0]["nodeId"], "node-desktop-ug77e1i");

        let peers = status["peers"].as_array().unwrap();
        assert_eq!(peers.len(), 2, "expected server + 1 deduped host peer, got {peers:?}");

        let contrib = status["contributingNodes"].as_array().unwrap();
        assert_eq!(
            contrib.len(),
            2,
            "expected server + 1 deduped contributing host, got {contrib:?}"
        );

        // Staleness watchdog: active=true with updated_utc older than 20 min and no active round auto-clears!
        {
            let mut guard = sup.cluster_training.lock().unwrap();
            guard.status.active = true;
            guard.status.updated_utc = Some((Utc::now() - ChronoDuration::minutes(25)).to_rfc3339());
        }
        assert!(
            !sup.is_cluster_training_active(),
            "stale training flag (>20m without active round) must auto-clear"
        );
        assert!(!sup.cluster_training_status_snapshot().active);

        // Fresh active=true (<20 min) remains active
        {
            let mut guard = sup.cluster_training.lock().unwrap();
            guard.status.active = true;
            guard.status.updated_utc = Some((Utc::now() - ChronoDuration::minutes(5)).to_rfc3339());
        }
        assert!(sup.is_cluster_training_active());

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn cluster_router_accepts_3mib_round_delta_without_http_413() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.machine_name = "TestServerPC".into();
        cfg.cluster.set_node_mode(ClusterMachineRole::Server);
        cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".into();
        cfg.active_model.digest = "sha256:delta413test".into();
        store.save(cfg, false).unwrap();

        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
        sup.router_push_url.lock().unwrap().clear();

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Initialize round 4 first
        let begin_resp = client
            .post(format!("{base}/oflo/cluster/train/rounds/begin"))
            .json(&json!({
                "sessionId": "sess-delta-3mib",
                "round": 4,
                "baseModelTag": "qwen4-35b-a3b:iq4xs",
                "baseModelDigest": "sha256:delta413test",
                "totalSamples": 100
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(begin_resp.status(), StatusCode::OK);

        // Upload a 3 MiB raw safetensors delta (> Axum's 2 MiB default limit!)
        let payload = vec![0x5Au8; 3 * 1024 * 1024];
        let payload_sha = hex::encode(Sha256::digest(&payload));
        let delta_resp = client
            .post(format!("{base}/oflo/cluster/train/rounds/4/delta"))
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .header("X-Oflo-Node-Id", sup.node_id.clone())
            .header("X-Oflo-Sample-Count", "64")
            .header("X-Oflo-Sha256", &payload_sha)
            .header("X-Oflo-Format", "safetensors")
            .body(payload.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(
            delta_resp.status(),
            StatusCode::OK,
            "3 MiB POST /oflo/cluster/train/rounds/4/delta MUST return HTTP 200 (NEVER 413!)"
        );
        let delta_json: Value = delta_resp.json().await.unwrap();
        assert_eq!(delta_json["ok"], true);
        assert_eq!(delta_json["bytesStored"], 3 * 1024 * 1024);
        assert_eq!(delta_json["sha256"], payload_sha);

        // Also verify 3 MiB merged checkpoint upload succeeds without 413
        let cp_resp = client
            .post(format!("{base}/oflo/cluster/train/rounds/4/checkpoint"))
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .body(payload)
            .send()
            .await
            .unwrap();
        assert_eq!(cp_resp.status(), StatusCode::OK);

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn train_prewarm_activates_training_assigns_train_shard_and_survives_heartbeats() {
        use crate::cluster::worker_agent::is_same_warm_training_session;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.machine_name = "TestServerPC".into();
        cfg.cluster.set_node_mode(ClusterMachineRole::Server);
        cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".into();
        cfg.active_model.digest = "sha256:prewarm35b".into();
        cfg.active_model.size_bytes = 19_400 * 1024 * 1024;
        store.save(cfg, false).unwrap();

        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
        sup.router_push_url.lock().unwrap().clear();

        {
            let mut lp = sup.local_profile.lock().unwrap();
            lp.ram_total_mb = 65_536;
            lp.ram_free_mb = 50_000;
            lp.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "Test-24GB".into(),
                vram_total_mb: 24_576,
                vram_free_mb: 23_800,
                ..GpuDeviceSpec::default()
            }];
        }
        *sup.local_capability_override.lock().unwrap() = Some(ClusterNodeCapability {
            node_id: sup.node_id.clone(),
            host_name: "TestServerPC".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            gpu_name: "Test-24GB".into(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            gpu_bw_gbps: Some(1008.0),
            link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.1".into(),
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        });

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Register remote RTX 5080 Host PC via heartbeat
        let host_cap = json!({
            "nodeId": "node-desktop-ug77e1i",
            "hostName": "DESKTOP-UG77E1I",
            "role": "host",
            "contributeHardware": true,
            "online": true,
            "gpuName": "NVIDIA GeForce RTX 5080",
            "vramTotalMb": 16303,
            "vramFreeMb": 15600,
            "ramTotalMb": 31860,
            "ramFreeMb": 17200,
            "gpuBwGbps": 960.0,
            "linkClass": "ethernetSwitch",
            "preferredIp": "192.168.1.99",
            "trainingVenvReady": true,
            "unslothAvailable": true,
            "llamaCppReady": true,
            "workerPhase": "ready"
        });
        let hb1 = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
            .send()
            .await
            .unwrap();
        assert_eq!(hb1.status(), StatusCode::OK);
        assert!(!sup.is_cluster_training_active());

        // Fire POST /oflo/cluster/train/prewarm at t=0s
        let prewarm_resp = client
            .post(format!("{base}/oflo/cluster/train/prewarm"))
            .json(&json!({
                "sessionId": "sess-parallel-prewarm",
                "baseModelTag": "qwen4-35b-a3b:iq4xs",
                "baseModelDigest": "sha256:prewarm35b",
                "loraR": 32,
                "loraAlpha": 64,
                "maxSeqLen": 2048,
                "syncEverySteps": 20,
                "parallelismMode": "data_parallel",
                "startRound": 0
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(prewarm_resp.status(), StatusCode::OK);
        let prewarm_json: Value = prewarm_resp.json().await.unwrap();
        assert_eq!(prewarm_json["ok"], true);
        assert_eq!(prewarm_json["sessionId"], "sess-parallel-prewarm");
        let expected_combined: u64 = prewarm_json["participants"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|p| p["included"] == true)
            .map(|p| p["vramTotalMb"].as_u64().unwrap_or(0))
            .sum();
        assert!(expected_combined >= 16_303, "included participants must include RTX 5080: {prewarm_json}");
        assert_eq!(
            prewarm_json["combinedVramMb"].as_u64().unwrap_or(0),
            expected_combined
        );
        let prewarmed_nodes = prewarm_json["prewarmedRemoteNodes"].as_array().unwrap();
        assert!(
            prewarmed_nodes.iter().any(|v| v == "node-desktop-ug77e1i"),
            "RTX 5080 host must be in prewarmedRemoteNodes: {prewarmed_nodes:?}"
        );
        assert!(
            sup.is_cluster_training_active(),
            "POST /oflo/cluster/train/prewarm MUST set is_cluster_training_active() == true"
        );

        let lease_after_prewarm = sup
            .lease_registry
            .get_lease("node-desktop-ug77e1i")
            .expect("remote lease exists");
        assert!(
            matches!(
                lease_after_prewarm.assigned_work_unit,
                WorkUnitSpec::TrainShard { round: 0, .. }
                    | WorkUnitSpec::TrainPipelineStage { round: 0, .. }
            ),
            "Expected TrainShard or TrainPipelineStage(round=0) after prewarm, got {:?}",
            lease_after_prewarm.assigned_work_unit
        );
        let prewarm_unit = lease_after_prewarm.assigned_work_unit.clone();

        // Subsequent inference recompute + heartbeats MUST NOT revert active training work unit to RpcBackbone!
        let _ = sup.recompute_inference_pool_payload(Utc::now());
        let hb2_json: Value = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            hb2_json["workUnit"]["kind"] == "trainShard"
                || hb2_json["workUnit"]["kind"] == "trainPipelineStage",
            "got {:?}",
            hb2_json["workUnit"]
        );
        assert_eq!(hb2_json["workUnit"]["round"], 0);
        let lease_after_hb = sup.lease_registry.get_lease("node-desktop-ug77e1i").unwrap();
        assert!(
            matches!(
                lease_after_hb.assigned_work_unit,
                WorkUnitSpec::TrainShard { .. } | WorkUnitSpec::TrainPipelineStage { .. }
            ),
            "Heartbeats after prewarm MUST NEVER revert training work unit to RpcBackbone!"
        );

        // Transition seamlessly from prewarm round 0 into real round 4
        let begin_resp = client
            .post(format!("{base}/oflo/cluster/train/rounds/begin"))
            .json(&json!({
                "sessionId": "sess-parallel-prewarm",
                "round": 4,
                "baseModelTag": "qwen4-35b-a3b:iq4xs",
                "baseModelDigest": "sha256:prewarm35b",
                "parallelismMode": "data_parallel",
                "loraR": 32,
                "loraAlpha": 64,
                "maxSeqLen": 2048,
                "syncEverySteps": 20,
                "totalSamples": 100
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(begin_resp.status(), StatusCode::OK);
        let round4_unit = sup
            .lease_registry
            .get_lease("node-desktop-ug77e1i")
            .unwrap()
            .assigned_work_unit;
        assert!(
            matches!(round4_unit, WorkUnitSpec::TrainShard { round: 4, .. }),
            "Expected TrainShard(round=4) after begin_round, got {:?}",
            round4_unit
        );
        assert!(
            is_same_warm_training_session(&prewarm_unit, &round4_unit),
            "is_same_warm_training_session MUST preserve warm worker from prewarm round 0 -> round 4!"
        );

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn train_prewarm_pipeline_stage0_supported_returns_two_stages_and_preserves_master_addr() {
        use crate::cluster::worker_agent::is_same_warm_training_session;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.machine_name = "TestServerPC".into();
        cfg.cluster.set_node_mode(ClusterMachineRole::Server);
        cfg.active_model.tag = "qwen4-35b-a3b:iq4xs".into();
        cfg.active_model.digest = "sha256:prewarmpp35b".into();
        cfg.active_model.size_bytes = 19_400 * 1024 * 1024;
        store.save(cfg, false).unwrap();

        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let server_mode = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, server_mode));
        sup.router_push_url.lock().unwrap().clear();

        {
            let mut lp = sup.local_profile.lock().unwrap();
            lp.ram_total_mb = 65_536;
            lp.ram_free_mb = 50_000;
            lp.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "Test-24GB".into(),
                vram_total_mb: 24_576,
                vram_free_mb: 23_800,
                ..GpuDeviceSpec::default()
            }];
        }
        *sup.local_capability_override.lock().unwrap() = Some(ClusterNodeCapability {
            node_id: sup.node_id.clone(),
            host_name: "TestServerPC".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            gpu_name: "Test-24GB".into(),
            vram_total_mb: 24_576,
            vram_free_mb: 23_800,
            ram_total_mb: 65_536,
            ram_free_mb: 50_000,
            gpu_bw_gbps: Some(1008.0),
            link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.137.1".into(),
            training_venv_ready: true,
            unsloth_available: true,
            llama_cpp_ready: true,
            ..ClusterNodeCapability::default()
        });

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Register remote 16GB RTX 5080 Host PC over Direct Ethernet
        let host_cap = json!({
            "nodeId": "node-desktop-ug77e1i",
            "hostName": "DESKTOP-UG77E1I",
            "role": "host",
            "contributeHardware": true,
            "online": true,
            "gpuName": "NVIDIA GeForce RTX 5080",
            "vramTotalMb": 16303,
            "vramFreeMb": 15600,
            "ramTotalMb": 31860,
            "ramFreeMb": 17200,
            "gpuBwGbps": 960.0,
            "linkClass": "ethernetDirect",
            "preferredIp": "192.168.137.2",
            "trainingVenvReady": true,
            "unslothAvailable": true,
            "llamaCppReady": true,
            "workerPhase": "ready"
        });
        let hb1 = client
            .post(format!("{base}/oflo/cluster/heartbeat"))
            .json(&json!({ "leaseTtlSec": 15, "capability": host_cap }))
            .send()
            .await
            .unwrap();
        assert_eq!(hb1.status(), StatusCode::OK);

        // Prewarm with pipelineStage0Supported=true + masterAddr + masterPort
        let prewarm_resp = client
            .post(format!("{base}/oflo/cluster/train/prewarm"))
            .json(&json!({
                "sessionId": "sess-pp-prewarm",
                "baseModelTag": "qwen4-35b-a3b:iq4xs",
                "baseModelDigest": "sha256:prewarmpp35b",
                "loraR": 32,
                "loraAlpha": 64,
                "maxSeqLen": 2048,
                "syncEverySteps": 20,
                "parallelismMode": "auto",
                "pipelineStage0Supported": true,
                "masterAddr": "192.168.137.1",
                "masterPort": 29512,
                "startRound": 0
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(prewarm_resp.status(), StatusCode::OK);
        let prewarm_json: Value = prewarm_resp.json().await.unwrap();
        assert_eq!(prewarm_json["ok"], true);
        assert_eq!(
            prewarm_json["plan"]["parallelismMode"],
            "pipeline_model_parallel",
            "Expected auto pipeline selection in plan: {prewarm_json}"
        );
        let stages = prewarm_json["plan"]["pipelineStages"]
            .as_array()
            .expect("plan.pipelineStages must be present");
        assert_eq!(stages.len(), 2, "Expected 2 pipeline stages: {stages:?}");
        let s0_start = stages[0]["layerStart"].as_u64().unwrap();
        let s0_end = stages[0]["layerEnd"].as_u64().unwrap();
        let s1_start = stages[1]["layerStart"].as_u64().unwrap();
        let s1_end = stages[1]["layerEnd"].as_u64().unwrap();
        assert_eq!(s0_start, 0);
        assert_eq!(s0_end, s1_start);
        assert_eq!(s1_end, 40, "Stages must sum to num_layers (40): {stages:?}");
        assert_eq!((s0_end - s0_start) + (s1_end - s1_start), 40);
        assert_eq!(stages[0]["masterAddr"], "192.168.137.1");
        assert_eq!(stages[1]["masterAddr"], "192.168.137.1");
        assert_eq!(stages[0]["masterPort"], 29512);
        assert_eq!(stages[1]["masterPort"], 29512);

        let prewarm_unit = sup
            .lease_registry
            .get_lease("node-desktop-ug77e1i")
            .expect("remote lease exists")
            .assigned_work_unit;
        match &prewarm_unit {
            WorkUnitSpec::TrainPipelineStage {
                round: 0,
                stage_plan,
                ..
            } => {
                assert_eq!(stage_plan.stage_index, 1);
                assert_eq!(stage_plan.master_addr, "192.168.137.1");
                assert_eq!(stage_plan.master_port, 29512);
            }
            other => panic!("Expected TrainPipelineStage(round=0) on remote lease, got {other:?}"),
        }

        // Transition into Round 1 with pipelineStage0Supported=true preserves warm pipeline session
        let begin_resp = client
            .post(format!("{base}/oflo/cluster/train/rounds/begin"))
            .json(&json!({
                "sessionId": "sess-pp-prewarm",
                "round": 1,
                "baseModelTag": "qwen4-35b-a3b:iq4xs",
                "baseModelDigest": "sha256:prewarmpp35b",
                "parallelismMode": "auto",
                "pipelineStage0Supported": true,
                "masterAddr": "192.168.137.1",
                "masterPort": 29512,
                "loraR": 32,
                "loraAlpha": 64,
                "maxSeqLen": 2048,
                "syncEverySteps": 20,
                "totalSamples": 100
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(begin_resp.status(), StatusCode::OK);
        let begin_json: Value = begin_resp.json().await.unwrap();
        assert_eq!(begin_json["plan"]["parallelismMode"], "pipeline_model_parallel");
        let round1_unit = sup
            .lease_registry
            .get_lease("node-desktop-ug77e1i")
            .unwrap()
            .assigned_work_unit;
        assert!(matches!(
            round1_unit,
            WorkUnitSpec::TrainPipelineStage { round: 1, .. }
        ));
        assert!(is_same_warm_training_session(&prewarm_unit, &round1_unit));

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn worker_wake_accepts_paired_token_and_new_contract_a_routes_work() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Arc::new(OfloConfigStore::new(tmp.path(), None));
        let mut sec = store.load_secrets();
        sec.host_auth_token = "local-node-token-11111111111111111111111111111111".into();
        sec.paired_host_token = "coord-paired-tok-22222222222222222222222222222222".into();
        store.save_secrets(&sec).unwrap();

        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, None));
        let sup = Arc::new(ClusterSupervisorState::new(Arc::clone(&store), pairing, sm));

        let rfc_addr: SocketAddr = "192.168.1.55:50000".parse().unwrap();
        let mut paired_hdrs = HeaderMap::new();
        paired_hdrs.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer coord-paired-tok-22222222222222222222222222222222"),
        );
        // CoordinatorIngress MUST reject paired_host_token (only local host_auth_token allowed)
        assert!(guard_cluster_req_scoped(&sup, rfc_addr.ip(), &paired_hdrs, AuthScope::CoordinatorIngress).is_err());
        // WorkerWake MUST accept paired_host_token (NET-6 fix!)
        assert!(guard_cluster_req_scoped(&sup, rfc_addr.ip(), &paired_hdrs, AuthScope::WorkerWake).is_ok());

        let (addr, tx, handle) = start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
            .await
            .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Workunit enqueue -> list -> claim -> complete roundtrip + 409 stale SHA
        let enq = client
            .post(format!("{base}/oflo/cluster/train/workunits/enqueue"))
            .json(&json!({
                "round": 7,
                "workunits": [{
                    "id": "wu-r7-1",
                    "taskKind": "fresh_eval",
                    "checkpointRound": 6,
                    "checkpointSha256": "abc123",
                    "baseModelDigest": "d35b",
                    "payload": { "items": 10 }
                }]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(enq.status(), StatusCode::OK);

        let list: Value = client
            .get(format!("{base}/oflo/cluster/train/rounds/7/workunits?waitSec=0"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(list["workunits"].as_array().unwrap().len(), 1);

        let stale = client
            .post(format!("{base}/oflo/cluster/train/workunits/wu-r7-1/complete"))
            .json(&json!({
                "nodeId": "eval-1",
                "checkpointSha256": "wrong-sha",
                "result": { "loss": 0.5 }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(stale.status(), StatusCode::CONFLICT);

        let ok_done = client
            .post(format!("{base}/oflo/cluster/train/workunits/wu-r7-1/complete"))
            .json(&json!({
                "nodeId": "eval-1",
                "checkpointSha256": "abc123",
                "result": { "loss": 0.5 }
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(ok_done.status(), StatusCode::OK);

        // Demote endpoint records model-scoped demotion
        let dem = client
            .post(format!("{base}/oflo/cluster/train/rounds/7/demote"))
            .json(&json!({
                "nodeId": "host-1",
                "modelDigest": "d35b",
                "fromTier": "cpu_offload",
                "toTier": "eval_offload",
                "maxSeqLenCap": 768,
                "reason": "cuda_oom"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(dem.status(), StatusCode::OK);
        assert!(sup.train_coordinator.demotions_snapshot().contains_key("host-1"));

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn train_plan_includes_active_contributing_host_lease() {
        let tmp = tempfile::tempdir().unwrap();
        let sup = make_test_supervisor(&tmp, Some(true), false);
        {
            let mut local = sup.local_profile.lock().unwrap();
            local.node_id = "node-serverpc".into();
            local.host_name = "SERVERPC".into();
            local.lan_ip = "192.168.137.1".into();
            local.is_coordinator = true;
            local.node_mode = ClusterMachineRole::Server;
            local.contribute_host_hardware = true;
            local.link_class = LinkClass::WiredEthernet;
            local.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "RTX PRO 4000".into(),
                vram_total_mb: 24_467,
                vram_free_mb: 23_800,
                mem_bw_gbps: 1008.0,
                compute_tflops_fp16: 120.0,
                ..GpuDeviceSpec::default()
            }];
            local.ram_total_mb = 65_536;
            local.ram_free_mb = 50_000;
        }
        // Only registered via active lease heartbeat (NOT in `sup.peers`).
        sup.lease_registry
            .upsert_heartbeat_with_route(
                Utc::now(),
                ClusterNodeCapability {
                    node_id: "node-desktop-ug77e1i".into(),
                    host_name: "DESKTOP-UG77E1I".into(),
                    role: "host".into(),
                    contribute_hardware: true,
                    online: true,
                    gpu_name: "RTX 5080".into(),
                    vram_total_mb: 16_303,
                    vram_free_mb: 15_600,
                    ram_total_mb: 31_860,
                    ram_free_mb: 17_200,
                    gpu_bw_gbps: Some(960.0),
                    preferred_ip: "192.168.137.2".into(),
                    link_class: crate::cluster::models::WireLinkClass::EthernetDirect,
                    ..ClusterNodeCapability::default()
                },
                None,
                Some(60),
                Some("192.168.137.2".into()),
                Some("192.168.137.1".into()),
                Some(12.0),
            )
            .unwrap();

        let (addr, tx, handle) =
            start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();
        let client = reqwest::Client::new();
        let plan: ClusterTrainingPlan = client
            .post(format!("http://{addr}/oflo/cluster/train/plan"))
            .json(&json!({}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();

        assert!(
            plan.active_gpu_count >= 2,
            "expected >=2 active GPUs, got {}",
            plan.active_gpu_count
        );
        assert_eq!(plan.combined_vram_mb, 40_770);
        assert!(plan
            .participants
            .iter()
            .any(|p| p.node_id == "node-desktop-ug77e1i" && p.included));

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn multi_nic_bound_listener_meta_routes_per_peer_url_and_conservatively_downgrades_link_class() {
        let tmp = tempfile::tempdir().unwrap();
        let sup = make_test_supervisor(&tmp, Some(true), false);

        // Listener 1: Wired Direct Ethernet (192.168.137.1)
        let wired_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let wired_port = wired_listener.local_addr().unwrap().port();
        let wired_meta = BoundListenerMeta {
            local_ip: IpAddr::V4(Ipv4Addr::new(192, 168, 137, 1)),
            port: wired_port,
            link_class: LinkClass::WiredEthernet,
            wire_link_class: WireLinkClass::EthernetDirect,
            adapter_name: "Ethernet".into(),
            is_link_local: false,
        };
        let wired_app = build_cluster_router(Arc::clone(&sup)).layer(Extension(wired_meta.clone()));
        let wired_srv = tokio::spawn(async move {
            let _ = axum::serve(
                wired_listener,
                wired_app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        // Listener 2: Home Wi-Fi LAN (192.168.1.10)
        let wifi_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let wifi_port = wifi_listener.local_addr().unwrap().port();
        let wifi_meta = BoundListenerMeta {
            local_ip: IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10)),
            port: wifi_port,
            link_class: LinkClass::Wifi,
            wire_link_class: WireLinkClass::LanWifi,
            adapter_name: "Wi-Fi".into(),
            is_link_local: false,
        };
        let wifi_app = build_cluster_router(Arc::clone(&sup)).layer(Extension(wifi_meta.clone()));
        let wifi_srv = tokio::spawn(async move {
            let _ = axum::serve(
                wifi_listener,
                wifi_app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await;
        });

        *sup.bound_endpoints.lock().unwrap() = vec![wired_meta, wifi_meta];

        let client = reqwest::Client::new();

        // Case 1: Wired-claiming peer hitting Wi-Fi listener -> downgraded to LanWifi, 25s TTL, Wi-Fi URL!
        let mut peer_claims_wired = ClusterNodeCapability {
            node_id: "peer-over-wifi".into(),
            host_name: "LAPTOP-WIFI".into(),
            role: "host".into(),
            contribute_hardware: true,
            online: true,
            link_class: WireLinkClass::EthernetDirect,
            preferred_ip: "192.168.1.44".into(),
            supported_delta_formats: vec!["safetensors+zstd".into(), "safetensors".into()],
            ..ClusterNodeCapability::default()
        };
        let dir_wifi: crate::cluster::HeartbeatDirective = client
            .post(format!("http://127.0.0.1:{wifi_port}/oflo/cluster/heartbeat"))
            .json(&json!({ "capability": peer_claims_wired, "leaseTtlSec": 12 }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(dir_wifi.effective_link_class, Some(WireLinkClass::LanWifi));
        assert_eq!(dir_wifi.lease_ttl_sec, 25);
        assert_eq!(
            dir_wifi.coordinator_base_url.as_deref(),
            Some(format!("http://192.168.1.10:{wifi_port}").as_str())
        );
        assert_eq!(dir_wifi.preferred_delta_format.as_deref(), Some("safetensors+zstd"));

        // Case 2: Wired peer hitting wired listener -> keeps EthernetDirect, 12s TTL, Wired URL!
        peer_claims_wired.node_id = "peer-over-eth".into();
        peer_claims_wired.host_name = "RIG-ETH".into();
        peer_claims_wired.preferred_ip = "192.168.137.2".into();
        let dir_eth: crate::cluster::HeartbeatDirective = client
            .post(format!("http://127.0.0.1:{wired_port}/oflo/cluster/heartbeat"))
            .json(&json!({ "capability": peer_claims_wired, "leaseTtlSec": 12 }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(dir_eth.effective_link_class, Some(WireLinkClass::EthernetDirect));
        assert_eq!(dir_eth.lease_ttl_sec, 12);
        assert_eq!(
            dir_eth.coordinator_base_url.as_deref(),
            Some(format!("http://192.168.137.1:{wired_port}").as_str())
        );

        // Case 3: Wi-Fi peer hitting wired listener -> conservative min(EthernetDirect, LanWifi) == LanWifi (25s)!
        let mut wifi_peer_on_eth = peer_claims_wired;
        wifi_peer_on_eth.node_id = "peer-wifi-on-eth".into();
        wifi_peer_on_eth.host_name = "WIFI-ON-ETH".into();
        wifi_peer_on_eth.preferred_ip = "192.168.137.9".into();
        wifi_peer_on_eth.link_class = WireLinkClass::LanWifi;
        let dir_mixed: crate::cluster::HeartbeatDirective = client
            .post(format!("http://127.0.0.1:{wired_port}/oflo/cluster/heartbeat"))
            .json(&json!({ "capability": wifi_peer_on_eth, "leaseTtlSec": 12 }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(dir_mixed.effective_link_class, Some(WireLinkClass::LanWifi));
        assert_eq!(dir_mixed.lease_ttl_sec, 25);

        wired_srv.abort();
        wifi_srv.abort();
    }

    #[tokio::test]
    async fn http_v28_zstd_delta_409_hint_sidecar_negotiation_and_status_telemetry() {
        let tmp = tempfile::tempdir().unwrap();
        let sup = make_test_supervisor(&tmp, Some(true), false);
        let (addr, tx, handle) =
            start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Register a Wi-Fi worker lease
        let wifi_cap = ClusterNodeCapability {
            node_id: "wifi-http".into(),
            host_name: "WIFI-HTTP".into(),
            role: "host".into(),
            contribute_hardware: true,
            online: true,
            training_venv_ready: true,
            unsloth_available: true,
            vram_total_mb: 16_384,
            vram_free_mb: 15_000,
            ram_total_mb: 32_768,
            ram_free_mb: 24_000,
            link_class: WireLinkClass::LanWifi,
            preferred_ip: "192.168.1.60".into(),
            estimated_bandwidth_mbps: 200.0,
            supported_delta_formats: vec!["safetensors+zstd".into(), "safetensors".into()],
            ..ClusterNodeCapability::default()
        };
        sup.lease_registry
            .upsert_heartbeat(Utc::now(), wifi_cap, None, Some(25))
            .unwrap();

        // Seed checkpoints for rounds 0..=3 and begin round 4
        let cp0 = sup.train_coordinator.store_checkpoint(0, vec![sup.node_id.clone()], 8, b"c0").unwrap();
        let cp2 = sup.train_coordinator.store_checkpoint(2, vec![sup.node_id.clone()], 8, b"c2").unwrap();
        let cp3 = sup.train_coordinator.store_checkpoint(3, vec![sup.node_id.clone()], 8, b"c3").unwrap();

        let begin_resp = client
            .post(format!("{base}/oflo/cluster/train/rounds/begin"))
            .json(&json!({
                "sessionId": "sess-http-v28",
                "round": 4,
                "totalSamples": 32,
                "parallelismMode": "data_parallel"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(begin_resp.status(), StatusCode::OK);

        let mut zstd_delta = crate::cluster::train_coordinator::ZSTD_FRAME_MAGIC.to_vec();
        zstd_delta.extend_from_slice(b"fake-zstd-lora-delta-payload");
        let zstd_sha = hex::encode(Sha256::digest(&zstd_delta));
        let raw_sha = hex::encode(Sha256::digest(b"raw-uncompressed-lora-delta"));

        // 1. tau = 3 -> HTTP 409 JSON with resyncRequired + latestCheckpointRound/Sha256
        let r_stale = client
            .post(format!("{base}/oflo/cluster/train/rounds/1/delta"))
            .header("Content-Type", "application/octet-stream")
            .header("X-Oflo-Node-Id", "wifi-http")
            .header("X-Oflo-Sample-Count", "8")
            .header("X-Oflo-Sha256", &zstd_sha)
            .header("X-Oflo-Raw-Sha256", &raw_sha)
            .header("X-Oflo-Raw-Bytes", "256")
            .header("X-Oflo-Delta-Format", "safetensors+zstd")
            .header("X-Oflo-Payload-Kind", "delta")
            .header("X-Oflo-Wire-Dtype", "bf16")
            .header("X-Oflo-Base-Checkpoint-Round", "0")
            .header("X-Oflo-Base-Checkpoint-Sha256", &cp0.sha256)
            .header("X-Oflo-Sync-Mode", "async_bounded")
            .body(zstd_delta.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(r_stale.status(), StatusCode::CONFLICT);
        let stale_body: serde_json::Value = r_stale.json().await.unwrap();
        assert_eq!(stale_body["resyncRequired"], true);
        assert_eq!(stale_body["stalenessTau"], 3);
        assert_eq!(stale_body["latestCheckpointRound"], 3);
        assert_eq!(stale_body["latestCheckpointSha256"], cp3.sha256);

        // 2. tau = 1 (cp2 vs cp3) -> HTTP 200 OK accepted into async queue
        let r_ok = client
            .post(format!("{base}/oflo/cluster/train/rounds/3/delta"))
            .header("Content-Type", "application/octet-stream")
            .header("X-Oflo-Node-Id", "wifi-http")
            .header("X-Oflo-Sample-Count", "8")
            .header("X-Oflo-Sha256", &zstd_sha)
            .header("X-Oflo-Raw-Sha256", &raw_sha)
            .header("X-Oflo-Raw-Bytes", "256")
            .header("X-Oflo-Delta-Format", "safetensors+zstd")
            .header("X-Oflo-Payload-Kind", "delta")
            .header("X-Oflo-Wire-Dtype", "bf16")
            .header("X-Oflo-Base-Checkpoint-Round", "2")
            .header("X-Oflo-Base-Checkpoint-Sha256", &cp2.sha256)
            .header("X-Oflo-Sync-Mode", "async_bounded")
            .body(zstd_delta)
            .send()
            .await
            .unwrap();
        assert_eq!(r_ok.status(), StatusCode::OK);
        let ok_body: serde_json::Value = r_ok.json().await.unwrap();
        assert_eq!(ok_body["isAsync"], true);
        assert_eq!(ok_body["stalenessTau"], 1);

        // 3. Commit round 4 canonical checkpoint with X-Oflo-Consumed-Async-Keys & X-Oflo-Async-Telemetry
        let canonical_bytes = b"canonical-uncompressed-checkpoint-round-4".to_vec();
        let canonical_sha = hex::encode(Sha256::digest(&canonical_bytes));
        let telem_hdr = json!({
            "asyncAcceptedCount": 1,
            "asyncRejectedStaleCount": 1,
            "asyncRejectedCosineCount": 0,
            "lastStalenessTau": 1,
            "deltaCompressionRatio": 1.9,
            "baselineStackSps": 10.0,
            "currentStackSps": 14.5
        })
        .to_string();
        let cp_up = client
            .post(format!("{base}/oflo/cluster/train/rounds/4/checkpoint"))
            .header("Content-Type", "application/octet-stream")
            .header("X-Oflo-Consumed-Async-Keys", "wifi-http:3")
            .header("X-Oflo-Async-Telemetry", telem_hdr)
            .body(canonical_bytes.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(cp_up.status(), StatusCode::OK);

        // 4. Upload optional .bin.zst sidecar (`?sidecar=zstd`)
        let mut sc_bytes = crate::cluster::train_coordinator::ZSTD_FRAME_MAGIC.to_vec();
        sc_bytes.extend_from_slice(b"compressed-r4-sidecar");
        let sc_sha = hex::encode(Sha256::digest(&sc_bytes));
        let sc_up = client
            .post(format!("{base}/oflo/cluster/train/rounds/4/checkpoint?sidecar=zstd"))
            .header("Content-Type", "application/octet-stream")
            .header("X-Oflo-Sha256", &sc_sha)
            .header("X-Oflo-Raw-Sha256", &canonical_sha)
            .body(sc_bytes.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(sc_up.status(), StatusCode::OK);

        // 5. GET /checkpoint with X-Oflo-Accept-Formats: safetensors+zstd,safetensors -> serves sidecar WITHOUT Content-Encoding: zstd!
        let dl_zstd = client
            .get(format!("{base}/oflo/cluster/train/rounds/4/checkpoint"))
            .header("X-Oflo-Accept-Formats", "safetensors+zstd,safetensors")
            .send()
            .await
            .unwrap();
        assert_eq!(dl_zstd.status(), StatusCode::OK);
        assert!(
            dl_zstd.headers().get(header::CONTENT_ENCODING).is_none(),
            "MUST NEVER set Content-Encoding: zstd"
        );
        assert_eq!(
            dl_zstd.headers().get("x-oflo-format").and_then(|v| v.to_str().ok()),
            Some("safetensors+zstd")
        );
        assert_eq!(
            dl_zstd.headers().get("x-oflo-sha256").and_then(|v| v.to_str().ok()),
            Some(sc_sha.as_str())
        );
        assert_eq!(
            dl_zstd.headers().get("x-oflo-raw-sha256").and_then(|v| v.to_str().ok()),
            Some(canonical_sha.as_str())
        );
        assert_eq!(dl_zstd.bytes().await.unwrap().as_ref(), sc_bytes.as_slice());

        // 6. GET /checkpoint with X-Oflo-Accept-Formats: safetensors -> serves canonical .bin!
        let dl_raw = client
            .get(format!("{base}/oflo/cluster/train/rounds/4/checkpoint"))
            .header("X-Oflo-Accept-Formats", "safetensors")
            .send()
            .await
            .unwrap();
        assert_eq!(dl_raw.status(), StatusCode::OK);
        assert_eq!(
            dl_raw.headers().get("x-oflo-format").and_then(|v| v.to_str().ok()),
            Some("safetensors")
        );
        assert_eq!(
            dl_raw.headers().get("x-oflo-sha256").and_then(|v| v.to_str().ok()),
            Some(canonical_sha.as_str())
        );
        assert_eq!(
            dl_raw.headers().get("x-oflo-raw-sha256").and_then(|v| v.to_str().ok()),
            Some(canonical_sha.as_str())
        );
        assert_eq!(dl_raw.bytes().await.unwrap().as_ref(), canonical_bytes.as_slice());

        // 7. GET /oflo/cluster/status exposes boundCoordinatorEndpoints & async/monotonic telemetry
        let status_json: serde_json::Value = client
            .get(format!("{base}/oflo/cluster/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(status_json["boundCoordinatorEndpoints"].as_array().is_some_and(|a| !a.is_empty()));
        assert_eq!(status_json["training"]["asyncAcceptedCount"], 1);
        assert_eq!(status_json["training"]["asyncRejectedStaleCount"], 1);
        assert_eq!(status_json["training"]["lastStalenessTau"], 1);
        let ratio = status_json["training"]["deltaCompressionRatio"]
            .as_f64()
            .expect("deltaCompressionRatio");
        assert!(ratio > 1.5, "expected sidecar/delta compression ratio > 1.5, got {ratio}");

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn node_remote_update_status_and_push_validate_sha_and_empty_payload() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_store = Arc::new(OfloConfigStore::new(dir.path(), None));
        std::fs::write(
            dir.path().join("oflo-config.json"),
            r#"{"schemaVersion":2,"role":"Node"}"#,
        )
        .unwrap();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&cfg_store)));
        let sm = Arc::new(ServerModeController::new(None, Some(dir.path().to_path_buf())));
        let sup = Arc::new(ClusterSupervisorState::new(cfg_store, pairing, sm));

        let (addr, tx, handle) =
            start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // 1. GET /oflo/node/update/status returns standaloneNode=true & autoUpdateEnabled=true
        let st_resp: serde_json::Value = client
            .get(format!("{base}/oflo/node/update/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(st_resp["ok"], true);
        assert_eq!(st_resp["app"], "OfloNode");
        assert_eq!(st_resp["standaloneNode"], true);
        assert_eq!(st_resp["autoUpdateEnabled"], true);

        // 2. POST /oflo/node/update/push with empty body -> 400 Bad Request
        let empty_resp = client
            .post(format!("{base}/oflo/node/update/push"))
            .header("X-Oflo-Update-Version", "5.0.0")
            .body(Vec::<u8>::new())
            .send()
            .await
            .unwrap();
        assert_eq!(empty_resp.status(), StatusCode::BAD_REQUEST);

        // 3. POST /oflo/node/update/push with SHA-256 mismatch -> 422 Unprocessable Entity
        let bad_sha_resp = client
            .post(format!("{base}/oflo/node/update/push"))
            .header("X-Oflo-Update-Version", "5.0.0")
            .header("X-Oflo-Update-Sha256", "0".repeat(64))
            .body(b"not-a-valid-zip-payload".to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(bad_sha_resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert!(!sup.node_update_in_progress.load(std::sync::atomic::Ordering::SeqCst));

        // 4. Training active without force defers cleanly with 200 OK { deferred: true }
        *sup.local_worker_phase.lock().unwrap() = (WorkerPhase::Training, None, None);
        let def_resp: serde_json::Value = client
            .post(format!("{base}/oflo/node/update/push"))
            .header("X-Oflo-Update-Version", "3.0.1")
            .body(b"payload".to_vec())
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(def_resp["ok"], true);
        assert_eq!(def_resp["deferred"], true);
        assert_eq!(def_resp["restartInitiated"], false);

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn supervisor_container_train_start_dispatches_worker_directive_drains_and_stops_cleanly() {
        use crate::cluster::container_train::{
            BoxFuture, ContainerLaunchSpec, ContainerProcessLauncher, InferenceDrainHooks,
            InferenceDrainResult, WorkerDrainTarget,
        };
        use tempfile::TempDir;

        let drain_log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        struct TestDrain {
            log: Arc<Mutex<Vec<String>>>,
        }
        impl InferenceDrainHooks for TestDrain {
            fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
                let l = Arc::clone(&self.log);
                Box::pin(async move {
                    l.lock().unwrap().push("drain:local".into());
                    InferenceDrainResult {
                        node_id: "coord".into(),
                        target_ip: Some("127.0.0.1".into()),
                        ok: true,
                        stopped_processes: vec!["ollama.exe".into()],
                        vram_free_mb_after: Some(15_000),
                        error: None,
                    }
                })
            }
            fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
                let l = Arc::clone(&self.log);
                Box::pin(async move {
                    l.lock().unwrap().push(format!("drain:{}", t.node_id));
                    InferenceDrainResult {
                        node_id: t.node_id,
                        target_ip: Some(t.peer_ip),
                        ok: true,
                        stopped_processes: vec!["rpc-server.exe".into()],
                        vram_free_mb_after: Some(12_000),
                        error: None,
                    }
                })
            }
            fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
                let l = Arc::clone(&self.log);
                Box::pin(async move {
                    l.lock().unwrap().push("restore:local".into());
                    Ok(())
                })
            }
            fn restore_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
                let l = Arc::clone(&self.log);
                Box::pin(async move {
                    l.lock().unwrap().push(format!("restore:{}", t.node_id));
                    Ok(())
                })
            }
        }
        struct TestLauncher {
            log: Arc<Mutex<Vec<String>>>,
        }
        impl ContainerProcessLauncher for TestLauncher {
            fn launch(
                &self,
                _spec: &ContainerLaunchSpec,
                _log_file: &Path,
            ) -> Result<Option<ZeroZombieChildGuard>, String> {
                self.log.lock().unwrap().push("launch:coord".into());
                Ok(None)
            }
            fn cleanup_container(&self, _name: &str) {}
        }

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.training_dir = tmp.path().join("training").to_string_lossy().into_owned();
        store.save(cfg, false).unwrap();
        let _ = store.ensure_host_auth_token();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let sup = Arc::new(ClusterSupervisorState::new(store, pairing, sm));
        {
            let mut local = sup.local_profile.lock().unwrap();
            local.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 5080".into(),
                vram_total_mb: 16_384,
                vram_free_mb: 15_500,
                mem_bw_gbps: 960.0,
                compute_tflops_fp16: 120.0,
                pcie_gen: 5,
                pcie_lanes: 16,
                bw_provenance: "measured".into(),
            }];
        }
        sup.container_orchestrator.set_drain_hooks(Arc::new(TestDrain {
            log: Arc::clone(&drain_log),
        }));
        sup.container_orchestrator.set_launcher(Arc::new(TestLauncher {
            log: Arc::clone(&drain_log),
        }));

        // Register a paired worker peer + active lease
        sup.register_peer(NodeHardwareProfile {
            node_id: "node-worker-1".into(),
            host_name: "DESKTOP-WORKER".into(),
            lan_ip: "169.254.42.11".into(),
            node_mode: ClusterMachineRole::Host,
            contribute_host_hardware: true,
            link_class: LinkClass::WiredEthernet,
            gpus: vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 4070".into(),
                vram_total_mb: 12_288,
                vram_free_mb: 11_800,
                mem_bw_gbps: 504.0,
                compute_tflops_fp16: 65.0,
                pcie_gen: 4,
                pcie_lanes: 16,
                bw_provenance: "measured".into(),
            }],
            online: true,
            ..NodeHardwareProfile::default()
        });
        let _ = sup.lease_registry.upsert_heartbeat_with_route(
            Utc::now(),
            ClusterNodeCapability {
                node_id: "node-worker-1".into(),
                host_name: "DESKTOP-WORKER".into(),
                role: "node".into(),
                contribute_hardware: true,
                online: true,
                preferred_ip: "169.254.42.11".into(),
                vram_total_mb: 12_288,
                vram_free_mb: 11_800,
                ..ClusterNodeCapability::default()
            },
            None,
            Some(12),
            Some("169.254.42.11".into()),
            Some("169.254.42.10".into()),
            Some(0.3),
        );

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        let start_resp: ClusterTrainingActionResponse = client
            .post(format!("{base}/oflo/cluster/train/start"))
            .json(&serde_json::json!({
                "baseModel": "Qwen/Qwen2.5-7B-Instruct",
                "method": "dpo",
                "containerEngine": true,
                "trainerBackend": "trl",
                "parallelismMode": "pipeline_1f1b",
                "requireCluster": true
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(start_resp.ok, "start failed: {}", start_resp.message);
        let st = start_resp.status.unwrap();
        assert!(st.active);
        assert!(st.container_engine);
        assert_eq!(st.trainer_backend.as_deref(), Some("trl"));
        assert_eq!(st.parallelism_mode.as_deref(), Some("pipeline_1f1b"));

        // Verify worker received WorkUnitSpec::ContainerTrainWorker directive with image_tag: None (cross-vendor auto-match)!
        let worker_lease = sup.lease_registry.get_lease("node-worker-1").unwrap();
        assert!(matches!(
            worker_lease.assigned_work_unit,
            WorkUnitSpec::ContainerTrainWorker {
                drain_inference_before_launch: true,
                image_tag: None,
                continuous: true,
                ..
            }
        ));

        // Verify continuous loop telemetry projects 1-to-1 into GET /oflo/cluster/train/status
        let cur_epoch = sup.container_orchestrator.snapshot().run_epoch;
        sup.container_orchestrator
            .record_telemetry(
                cur_epoch,
                ContainerTelemetrySnapshot {
                    state: "running".into(),
                    continuous_enabled: true,
                    round: 3,
                    completed_rounds: 2,
                    loop_health: "healthy".into(),
                    pause_reason: None,
                    best_eval_loss: Some(0.92),
                    best_adapter_version: Some("round_2".into()),
                    rollback_count: 1,
                    consecutive_failures: 0,
                    consecutive_rejections: 1,
                    ..ContainerTelemetrySnapshot::default()
                },
            )
            .unwrap();
        let mid_run_json: serde_json::Value = client
            .get(format!("{base}/oflo/cluster/train/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(mid_run_json["continuousEnabled"], true);
        assert_eq!(mid_run_json["round"], 3);
        assert_eq!(mid_run_json["completedRounds"], 2);
        assert_eq!(mid_run_json["loopHealth"], "healthy");
        assert_eq!(mid_run_json["bestEvalLoss"], 0.92);
        assert_eq!(mid_run_json["bestAdapterVersion"], "round_2");
        assert_eq!(mid_run_json["rollbackCount"], 1);
        assert_eq!(mid_run_json["consecutiveFailures"], 0);
        assert_eq!(mid_run_json["consecutiveRejections"], 1);

        // Verify terminal SSE state flips GET /oflo/cluster/train/status active -> false immediately
        sup.container_orchestrator
            .record_telemetry(
                cur_epoch,
                ContainerTelemetrySnapshot {
                    state: "completed".into(),
                    ..ContainerTelemetrySnapshot::default()
                },
            )
            .unwrap();
        let after_done: ClusterTrainingStatusSnapshot = client
            .get(format!("{base}/oflo/cluster/train/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            !after_done.active,
            "GET /oflo/cluster/train/status must report active=false once orchestrator completes!"
        );

        // Verify POST /oflo/cluster/config preserves & updates allowDegradedSolo, containerEngine, trainerBackend, requireCluster, parallelismMode!
        let cfg_resp: serde_json::Value = client
            .post(format!("{base}/oflo/cluster/config"))
            .json(&serde_json::json!({
                "containerEngine": true,
                "trainerBackend": "unsloth",
                "requireCluster": false,
                "allowDegradedSolo": true,
                "parallelismMode": "pipeline_1f1b"
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cfg_resp["ok"], true);
        assert_eq!(cfg_resp["allowDegradedSolo"], true);
        assert_eq!(cfg_resp["trainerBackend"], "unsloth");
        let reloaded_cfg = sup.config_store.load();
        assert_eq!(reloaded_cfg.cluster.training.allow_degraded_solo, Some(true));
        assert_eq!(reloaded_cfg.cluster.training.trainer_backend, "unsloth");
        assert_eq!(
            reloaded_cfg.cluster.training.parallelism_mode,
            crate::cluster::models::ParallelismMode::PipelineModelParallel
        );

        // Verify drain executed BEFORE launch for BOTH coordinator and worker!
        {
            let ev = drain_log.lock().unwrap();
            let launch_idx = ev.iter().position(|e| e == "launch:coord").unwrap();
            assert!(ev.iter().position(|e| e == "drain:local").unwrap() < launch_idx);
            assert!(ev.iter().position(|e| e == "drain:node-worker-1").unwrap() < launch_idx);
        }

        // Stop restores drained inference & resets worker back to Standby
        let stop_resp: ClusterTrainingActionResponse = client
            .post(format!("{base}/oflo/cluster/train/stop"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(stop_resp.ok);
        assert!(!sup.is_cluster_training_active());
        assert_eq!(
            sup.lease_registry.get_lease("node-worker-1").unwrap().assigned_work_unit,
            WorkUnitSpec::Standby
        );
        {
            let ev = drain_log.lock().unwrap();
            assert!(ev.iter().any(|e| e == "restore:local"));
            assert!(ev.iter().any(|e| e == "restore:node-worker-1"));
        }

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn p0_cluster_training_stop_exited_child_telemetry_and_config_patch() {
        let tmp = TempDir::new().unwrap();
        let sup = make_test_supervisor(&tmp, None, false);

        // 1. Session-scoped stop MUST stop prewarm/manual training when train_coordinator has no rounds.
        {
            let mut guard = sup.cluster_training.lock().unwrap();
            guard.status.active = true;
            guard.status.updated_utc = Some(Utc::now().to_rfc3339());
        }
        assert!(sup.is_cluster_training_active());
        let (was_active, snap) = sup.stop_cluster_training_scoped(Some("session-no-round"));
        assert!(was_active, "session-scoped stop must stop active non-round training");
        assert!(!snap.active);
        assert!(!sup.is_cluster_training_active());

        // 2. Exited worker_child MUST immediately clear is_cluster_training_active() without waiting 20 min.
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.args(["/C", "exit", "0"]);
            c
        };
        #[cfg(not(windows))]
        let mut cmd = Command::new("true");
        cmd.stdout(Stdio::null()).stderr(Stdio::null());
        let child = ZeroZombieChildGuard::spawn(cmd).unwrap();
        {
            let mut guard = sup.cluster_training.lock().unwrap();
            guard.status.active = true;
            guard.status.updated_utc = Some(Utc::now().to_rfc3339());
            guard.worker_child = Some(child);
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            !sup.is_cluster_training_active(),
            "is_cluster_training_active() must return false once worker_child has exited"
        );
        assert!(!sup.cluster_training_status_snapshot().active);

        // 3. Stale training-status.json on disk must be reported idle when training is inactive,
        //    and /oflo/cluster/config must patch trainingEnabled & syncEverySteps.
        let cfg = sup.config_store.load();
        let state_dir = sup.config_store.resolve_training_dir(Some(&cfg)).join("state");
        fs::create_dir_all(&state_dir).unwrap();
        fs::write(
            state_dir.join("training-status.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "active": true,
                "clusterTrainingActive": true,
                "state": "running",
                "globalStep": 32,
                "completedRounds": 4,
                "loopHealth": "healthy"
            }))
            .unwrap(),
        )
        .unwrap();

        let (addr, tx, handle) = start_cluster_daemon(
            Arc::clone(&sup),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            0,
        )
        .await
        .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        let telem: serde_json::Value = client
            .get(format!("{base}/oflo/backend/telemetry"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(telem["clusterTrainingActive"], false);
        assert_eq!(telem["trainingStatus"]["active"], false);
        assert_eq!(telem["trainingStatus"]["clusterTrainingActive"], false);
        assert_eq!(telem["trainingStatus"]["state"], "idle");

        let cfg_resp: serde_json::Value = client
            .post(format!("{base}/oflo/cluster/config"))
            .json(&serde_json::json!({
                "trainingEnabled": false,
                "syncEverySteps": 4
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(cfg_resp["ok"], true);
        assert_eq!(cfg_resp["trainingEnabled"], false);
        assert_eq!(cfg_resp["syncEverySteps"], 4);
        let reloaded = sup.config_store.load();
        assert!(!reloaded.cluster.training.enabled);
        assert_eq!(reloaded.cluster.training.sync_every_steps, 4);

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[tokio::test]
    async fn config_patch_retargets_and_lazy_spawns_worker_and_network_refresh_succeeds() {
        let tmp = TempDir::new().unwrap();
        let sup = make_test_supervisor(&tmp, None, false);
        {
            let mut cfg = sup.config_store.load();
            cfg.role = crate::models::OfloRole::Cluster;
            cfg.cluster.enabled = true;
            cfg.cluster.set_node_mode(ClusterMachineRole::Host);
            sup.config_store.save(cfg, false).unwrap();
        }
        let spawned_urls: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let spawned_urls_cb = Arc::clone(&spawned_urls);
        let state_dir_cb = tmp.path().to_path_buf();
        let wake_cb = Arc::clone(&sup.worker_wake_notify);
        sup.set_worker_spawn_factory(Arc::new(move |url, tok| {
            spawned_urls_cb.lock().unwrap().push(url.clone());
            let wcfg = crate::cluster::worker_agent::WorkerAgentConfig::default_for_node(
                url,
                tok,
                "w-lazy".into(),
                "HOST".into(),
                "host".into(),
                state_dir_cb.clone(),
                state_dir_cb.join("engine"),
            );
            let agent = Arc::new(crate::cluster::worker_agent::WorkerAgent::new_with_workspace(
                wcfg,
                state_dir_cb.join("ws"),
                200 * 1024 * 1024 * 1024,
                Arc::clone(&wake_cb),
            ));
            Some(agent.control_handle())
        }));

        let (addr, tx, handle) =
            start_cluster_daemon(Arc::clone(&sup), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();
        let base = format!("http://{addr}");
        let client = reqwest::Client::new();

        // 1. Config patch with coordinatorIp + coordinatorIps lazily spawns WorkerAgent with multi-NIC pool!
        assert!(!sup.has_worker_control());
        let resp: serde_json::Value = client
            .post(format!("{base}/oflo/cluster/config"))
            .json(&serde_json::json!({
                "coordinatorIp": "192.168.1.50",
                "coordinatorIps": ["192.168.1.50", "192.168.137.1"]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resp["ok"], true);
        assert!(sup.has_worker_control(), "config patch must lazy-spawn WorkerAgent");
        assert_eq!(spawned_urls.lock().unwrap().len(), 1);

        // 2. Network refresh endpoint responds with live endpoints & connectionHealth
        let net_resp: serde_json::Value = client
            .post(format!("{base}/oflo/cluster/network/refresh"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(net_resp["ok"], true);
        let eps = net_resp["connectionHealth"]["knownCoordinatorEndpoints"]
            .as_array()
            .expect("knownCoordinatorEndpoints present");
        assert_eq!(eps.len(), 2, "both primary and backup coordinator endpoints must be tracked: {eps:?}");

        let _ = tx.send(());
        let _ = handle.await;
    }
}
