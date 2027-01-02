use crate::cluster::container_train::{
    build_container_launch_spec, detect_local_hardware, discover_ranked_physical_nics,
    probe_docker_runtime, resolve_effective_hf_cache_dir, resolve_native_python_exe,
    resolve_training_cluster_dir, write_private_token_env_file, ContainerLaunchRequest, ContainerLaunchRole,
    ContainerProcessLauncher, ContainerRuntimeMode, ContainerTrainLaunchConfig,
    InferenceDrainHooks, InferenceDrainResult, LiveContainerProcessLauncher,
    LiveInferenceDrainHooks, DEFAULT_TELEMETRY_PORT,
};
use crate::strata::rank_drives_fastest_first;
use crate::cluster::lease::resolve_lease_ttl_for_link;
use crate::cluster::model_relay::{
    download_file_resumable, extract_ustar_archive, streaming_file_sha256, EngineBundleManifest,
    ModelCacheManager, ModelManifest, TrainingBundleManifest,
};
use crate::cluster::models::{
    ClusterNodeCapability, ClusterTransportMode, ConnectionErrorKind, HeartbeatDirective,
    LinkClass, PeerConnectionState, StorageDriveProfile, TrainingTier, WireLinkClass,
    WorkUnitSpec, WorkerErrorDomain, WorkerPhase, DEFAULT_CLUSTER_DAEMON_PORT,
    DEFAULT_HEARTBEAT_INTERVAL_SEC,
    DEFAULT_LEASE_TTL_SEC, DEFAULT_MODEL_CACHE_CAP_GB, DEFAULT_RPC_BACKEND_PORT,
    DEFAULT_RPC_GUARD_PORT, DEFAULT_SLOT_GUARD_PORT,
};
use crate::cluster::profiler;
use crate::cluster::rpc_guard::{start_rpc_guard, RpcGuardConfig, RpcGuardHandle};
use crate::cluster::slot_guard::{start_slot_guard, SlotGuardConfig, SlotGuardHandle};
use crate::cluster::supervisor::ZeroZombieChildGuard;
use crate::config::OfloConfigStore;
use crate::lan_discovery::{LanDiscoveryService, DISCOVERY_PORT};
use crate::lan_policy;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::{watch, Notify};

#[derive(Debug, Clone)]
pub struct WorkerAgentConfig {
    pub coordinator_url: String,
    pub backup_coordinator_urls: Vec<String>,
    pub auth_token: String,
    pub node_id: String,
    pub host_name: String,
    pub role: String,
    pub state_dir: PathBuf,
    pub engine_dir: PathBuf,
    pub bundle_source_dir: Option<PathBuf>,
    pub transport_mode: ClusterTransportMode,
    pub preferred_nic_name: Option<String>,
    pub gpu_device_index: Option<u32>,
    pub slot_guard_port: u16,
    pub local_llama_port: u16,
    pub local_daemon_port: u16,
    pub rpc_guard_port: u16,
    pub rpc_backend_port: u16,
    pub heartbeat_interval_sec: u64,
    pub lease_ttl_sec: u64,
    pub model_cache_cap_gb: u64,
    pub contribute_hardware: bool,
    pub wifi_heartbeat_retry_delays_ms: Vec<u64>,
    pub ollama_blob_dirs_override: Option<Vec<PathBuf>>,
}

impl WorkerAgentConfig {
    pub fn default_for_node(
        coordinator_url: String,
        auth_token: String,
        node_id: String,
        host_name: String,
        role: String,
        state_dir: PathBuf,
        engine_dir: PathBuf,
    ) -> Self {
        Self {
            coordinator_url,
            backup_coordinator_urls: Vec::new(),
            auth_token,
            node_id,
            host_name,
            role,
            state_dir,
            engine_dir,
            bundle_source_dir: None,
            transport_mode: ClusterTransportMode::Auto,
            preferred_nic_name: None,
            gpu_device_index: None,
            slot_guard_port: DEFAULT_SLOT_GUARD_PORT,
            local_llama_port: 11436,
            local_daemon_port: DEFAULT_CLUSTER_DAEMON_PORT,
            rpc_guard_port: DEFAULT_RPC_GUARD_PORT,
            rpc_backend_port: DEFAULT_RPC_BACKEND_PORT,
            heartbeat_interval_sec: DEFAULT_HEARTBEAT_INTERVAL_SEC,
            lease_ttl_sec: DEFAULT_LEASE_TTL_SEC,
            model_cache_cap_gb: DEFAULT_MODEL_CACHE_CAP_GB,
            contribute_hardware: true,
            wifi_heartbeat_retry_delays_ms: vec![250, 750, 1500],
            ollama_blob_dirs_override: None,
        }
    }
}

/// Computes Wi-Fi heartbeat retry backoff in milliseconds (`250 / 750 / 1500 ms` base schedule)
/// with deterministic ±15% jitter (`jitter_unit` in `[0.0, 1.0]`).
pub fn compute_wifi_heartbeat_backoff_ms(base_ms: u64, jitter_unit: f64) -> u64 {
    let clamped_u = jitter_unit.clamp(0.0, 1.0);
    let factor = 0.85 + 0.30 * clamped_u;
    ((base_ms as f64) * factor).round().max(1.0) as u64
}

/// Extracts an IPv4/IPv6 host address from a coordinator URL like `http://192.168.1.10:11438`.
pub fn parse_endpoint_ip(endpoint_url: &str) -> Option<IpAddr> {
    let trimmed = endpoint_url.trim();
    let without_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let authority = without_scheme.split('/').next()?;
    let host = if authority.starts_with('[') {
        authority.split(']').next()?.trim_start_matches('[')
    } else {
        authority.split(':').next()?
    };
    host.trim().parse::<IpAddr>().ok().map(lan_policy::normalize_ip)
}

/// Resolves the exact local NIC matching `endpoint_url` so dual-homed workers report the link
/// class and IP of the NIC actually talking to the coordinator (never blindly `mode_ifaces.first()`).
pub fn resolve_capability_nic_for_endpoint(
    ifaces: &[lan_policy::ClusterLanInterface],
    endpoint_url: &str,
    mode: ClusterTransportMode,
) -> Option<(WireLinkClass, String, f64)> {
    let remote_ip = parse_endpoint_ip(endpoint_url)?;
    if lan_policy::is_loopback(remote_ip) {
        return None;
    }
    let matched = lan_policy::select_matching_local_cluster_iface_from(ifaces, Some(remote_ip), mode)?;
    let ip = IpAddr::V4(matched.iface.address);
    let wlc = lan_policy::classify_wire_link_class(ip, matched.iface.link_class);
    let speed = if matched.iface.link_speed_mbps > 0 {
        matched.iface.link_speed_mbps as f64
    } else if wlc == WireLinkClass::LanWifi {
        250.0
    } else {
        1000.0
    };
    Some((wlc, matched.iface.address.to_string(), speed))
}

/// Collects local configured GGUF model cache directories (default `%LOCALAPPDATA%\Offload\models`).
/// Zero hardcoded Ollama blob paths (`C:\ProgramData\Ollama\models\blobs` removed).
pub fn default_local_ollama_blob_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let default_dir = crate::gguf_catalog::default_models_dir();
    if default_dir.is_dir() {
        dirs.push(default_dir);
    }
    dirs
}

/// Zero-copy local Ollama blob staging before HTTP Range transfer:
/// checks `OLLAMA_MODELS/blobs`, `~/.ollama/models/blobs`, and `find_primary_gguf_in_dir` for a
/// matching verified GGUF blob and stages it via `fs::hard_link` (falling back to `fs::copy`).
pub fn try_stage_from_local_ollama_blobs(
    ollama_blob_dirs: &[PathBuf],
    expected_sha256: &str,
    expected_bytes: u64,
    dest_path: &Path,
) -> Option<PathBuf> {
    let clean_sha = expected_sha256
        .trim()
        .trim_start_matches("sha256:")
        .trim_start_matches("sha256-")
        .to_ascii_lowercase();
    if clean_sha.is_empty() && expected_bytes == 0 {
        return None;
    }
    for dir in ollama_blob_dirs {
        if !dir.is_dir() {
            continue;
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        if !clean_sha.is_empty() {
            let direct_dash = dir.join(format!("sha256-{clean_sha}"));
            if direct_dash.is_file() {
                candidates.push(direct_dash);
            }
            let direct_raw = dir.join(&clean_sha);
            if direct_raw.is_file() && !candidates.contains(&direct_raw) {
                candidates.push(direct_raw);
            }
        }
        if let Some(primary) = find_primary_gguf_in_dir(dir) {
            if !candidates.contains(&primary) {
                candidates.push(primary);
            }
        }
        for cand in candidates {
            let Ok(meta) = fs::metadata(&cand) else {
                continue;
            };
            if expected_bytes > 0 && meta.len() != expected_bytes {
                continue;
            }
            if !clean_sha.is_empty() {
                let Ok((actual_sha, _)) = streaming_file_sha256(&cand) else {
                    continue;
                };
                if !actual_sha.eq_ignore_ascii_case(&clean_sha) {
                    continue;
                }
            } else if !is_gguf_magic_file(&cand) {
                continue;
            }
            if let Some(parent) = dest_path.parent() {
                if fs::create_dir_all(parent).is_err() {
                    continue;
                }
            }
            if dest_path.exists() {
                let _ = fs::remove_file(dest_path);
            }
            if fs::hard_link(&cand, dest_path).is_ok() {
                return Some(cand);
            }
            if fs::copy(&cand, dest_path).is_ok() {
                return Some(cand);
            }
        }
    }
    None
}

/// Sweeps orphaned `%TEMP%\oflo_worker_*` directories older than `max_age` to prevent multi-hour disk leaks.
pub fn sweep_orphaned_worker_temp_dirs(max_age: Duration) -> usize {
    let temp_dir = std::env::temp_dir();
    sweep_orphaned_worker_temp_dirs_in(&temp_dir, max_age)
}

pub fn sweep_orphaned_worker_temp_dirs_in(base_dir: &Path, max_age: Duration) -> usize {
    let Ok(entries) = fs::read_dir(base_dir) else {
        return 0;
    };
    let mut removed = 0usize;
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.starts_with("oflo_worker_") {
            continue;
        }
        let age = fs::metadata(&path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|mtime| now.duration_since(mtime).ok())
            .unwrap_or_default();
        if age >= max_age && fs::remove_dir_all(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

/// Sets Windows `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` while training
/// is active so unattended multi-hour sessions never sleep mid-round.
#[cfg(windows)]
pub fn set_training_keep_awake(active: bool) {
    const ES_CONTINUOUS: u32 = 0x8000_0000;
    const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
    #[link(name = "kernel32")]
    extern "system" {
        fn SetThreadExecutionState(es_flags: u32) -> u32;
    }
    let flags = if active {
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    } else {
        ES_CONTINUOUS
    };
    unsafe {
        let _ = SetThreadExecutionState(flags);
    }
}

#[cfg(not(windows))]
pub fn set_training_keep_awake(_active: bool) {}

/// Ranks a Coordinator HTTP endpoint URL so faster physical connectivity always comes first:
/// Direct Ethernet (`192.168.137.0/24` / `169.254.0.0/16`) > Wired Switch Ethernet subnet >
/// generic private LAN / Wi-Fi > loopback.
fn rank_coordinator_endpoint_url(url: &str, local_ifaces: &[lan_policy::ClusterLanInterface]) -> (u8, u64) {
    let Some(ip) = parse_endpoint_ip(url) else {
        return (0, 0);
    };
    if lan_policy::is_loopback(ip) {
        return (0, 0);
    }
    if let IpAddr::V4(v4) = lan_policy::normalize_ip(ip) {
        let tb = v4.octets();
        let mut best_match: Option<(u8, u64)> = None;
        for cand in local_ifaces {
            let ab = cand.iface.address.octets();
            let same_24 = ab[0] == tb[0] && ab[1] == tb[1] && ab[2] == tb[2];
            let same_16 = ab[0] == tb[0] && ab[1] == tb[1];
            if same_24 || (cand.is_link_local && same_16) {
                let tier = if lan_policy::is_physical_wired_direct_ethernet_ip(
                    IpAddr::V4(cand.iface.address),
                    cand.iface.link_class,
                ) {
                    4
                } else if cand.iface.link_class == LinkClass::WiredEthernet {
                    3
                } else {
                    1
                };
                let score = (tier, cand.iface.link_speed_mbps);
                if best_match.is_none_or(|b| score > b) {
                    best_match = Some(score);
                }
            }
        }
        if let Some(m) = best_match {
            return m;
        }
    }
    if lan_policy::is_rfc3927_link_local(ip) || lan_policy::is_ics_direct_ethernet(ip) {
        return (4, 0);
    }
    (1, 0)
}

fn sort_coordinator_endpoints_fastest_first(list: &mut Vec<String>) {
    if list.len() <= 1 {
        return;
    }
    let local_ifaces = lan_policy::get_local_cluster_interfaces(ClusterTransportMode::Auto, None);
    let indexed: Vec<(usize, (u8, u64), String)> = list
        .drain(..)
        .enumerate()
        .map(|(i, u)| {
            let rank = rank_coordinator_endpoint_url(&u, &local_ifaces);
            (i, rank, u)
        })
        .collect();
    let mut sorted = indexed;
    sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    list.extend(sorted.into_iter().map(|(_, _, u)| u));
}

/// Structured per-worker connection health snapshot exposed on `/oflo/node/status` and
/// `/oflo/cluster/status` so both PCs share synchronized Connected / Reconnecting / Disconnected
/// / AuthRejected visibility plus self-healing telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct WorkerConnectionHealth {
    #[serde(default)]
    pub connection_state: PeerConnectionState,
    #[serde(default)]
    pub error_kind: ConnectionErrorKind,
    #[serde(default)]
    pub active_coordinator_url: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub known_coordinator_endpoints: Vec<String>,
    #[serde(default)]
    pub consecutive_failures: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_ack_utc: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_lease_expires_utc: Option<DateTime<Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_rtt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_self_heal_action: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct EndpointHealthEntry {
    consecutive_failures: u32,
    cooldown_until: Option<Instant>,
    last_success: Option<Instant>,
    last_rtt_ms: Option<f64>,
    last_error: Option<String>,
}

/// Multi-NIC Coordinator endpoint pool providing fastest-first ordering (Direct Ethernet >
/// Wired Switch Ethernet > Wi-Fi), per-endpoint failure cooldowns, same-tick failover across
/// healthy links, dynamic NIC re-ranking, and authenticated automatic failback/upgrade.
#[derive(Debug)]
pub struct CoordinatorEndpointPool {
    endpoints: Mutex<Vec<String>>,
    active_idx: AtomicUsize,
    last_upgrade_probe: Mutex<Option<Instant>>,
    health: Mutex<HashMap<String, EndpointHealthEntry>>,
}

const FASTER_LINK_UPGRADE_PROBE_INTERVAL_SEC: u64 = 15;
const ENDPOINT_COOLDOWN_BASE_SEC: u64 = 2;
const ENDPOINT_COOLDOWN_MAX_SEC: u64 = 15;
const SELF_HEAL_REDISCOVERY_INTERVAL_SEC: u64 = 10;

pub fn classify_reqwest_error(err: &reqwest::Error) -> (ConnectionErrorKind, String) {
    let raw = err.to_string();
    let lower = raw.to_ascii_lowercase();
    if err.is_timeout() || lower.contains("timed out") || lower.contains("timeout") {
        (
            ConnectionErrorKind::Timeout,
            format!("Coordinator connection timed out ({raw})"),
        )
    } else if lower.contains("connection refused") || lower.contains("actively refused") {
        (
            ConnectionErrorKind::ConnectionRefused,
            format!("Coordinator refused connection — ensure Oflo cluster daemon (:11438) is running ({raw})"),
        )
    } else if err.is_connect()
        || lower.contains("unreachable")
        || lower.contains("no route")
        || lower.contains("network is down")
        || lower.contains("reset by peer")
    {
        (
            ConnectionErrorKind::NetworkUnreachable,
            format!("Coordinator network unreachable ({raw})"),
        )
    } else {
        (
            ConnectionErrorKind::Unknown,
            format!("Coordinator transport error ({raw})"),
        )
    }
}

pub fn classify_http_status(status: reqwest::StatusCode) -> (ConnectionErrorKind, String) {
    match status {
        reqwest::StatusCode::UNAUTHORIZED => (
            ConnectionErrorKind::AuthRejected,
            "Pairing token rejected by Main Server PC (HTTP 401) — re-pair with a 6-digit PIN".to_string(),
        ),
        reqwest::StatusCode::FORBIDDEN => (
            ConnectionErrorKind::ForbiddenPolicy,
            "Main Server PC rejected link policy (HTTP 403) — verify Ethernet/LAN mode allows this subnet".to_string(),
        ),
        reqwest::StatusCode::CONFLICT => (
            ConnectionErrorKind::EpochConflict,
            "Cluster epoch changed on Main Server PC (HTTP 409) — resynchronizing".to_string(),
        ),
        s if s.is_server_error() => (
            ConnectionErrorKind::ServerError,
            format!("Main Server PC daemon error (HTTP {})", s.as_u16()),
        ),
        s => (
            ConnectionErrorKind::Unknown,
            format!("Coordinator HTTP {}", s.as_u16()),
        ),
    }
}

impl CoordinatorEndpointPool {
    pub fn new(primary: String, backups: Vec<String>) -> Self {
        let mut list = Vec::new();
        let p = primary.trim().trim_end_matches('/').to_string();
        if !p.is_empty() {
            list.push(p);
        }
        for b in backups {
            let norm = b.trim().trim_end_matches('/').to_string();
            if !norm.is_empty() && !list.iter().any(|e| e.eq_ignore_ascii_case(&norm)) {
                list.push(norm);
            }
        }
        sort_coordinator_endpoints_fastest_first(&mut list);
        Self {
            endpoints: Mutex::new(list),
            active_idx: AtomicUsize::new(0),
            last_upgrade_probe: Mutex::new(None),
            health: Mutex::new(HashMap::new()),
        }
    }

    pub fn current(&self) -> String {
        let list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        if list.is_empty() {
            return String::new();
        }
        let idx = self.active_idx.load(Ordering::Relaxed) % list.len();
        list[idx].clone()
    }

    pub fn all_endpoints(&self) -> Vec<String> {
        self.endpoints
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn active_index(&self) -> usize {
        let list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        if list.is_empty() {
            0
        } else {
            self.active_idx.load(Ordering::Relaxed) % list.len()
        }
    }

    pub fn rotate_next(&self) -> String {
        let list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        if list.is_empty() {
            return String::new();
        }
        let next = (self.active_idx.fetch_add(1, Ordering::Relaxed) + 1) % list.len();
        list[next].clone()
    }

    /// Returns candidate `(index, url)` pairs ordered for same-tick failover:
    /// 1. Currently active endpoint if not in cooldown.
    /// 2. Other non-cooled-down endpoints in fastest-first priority order.
    /// 3. Cooled-down endpoints sorted by earliest cooldown expiry (never starves/deadlocks).
    pub fn ordered_failover_candidates(&self) -> Vec<(usize, String)> {
        let list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        if list.is_empty() {
            return Vec::new();
        }
        let active = self.active_idx.load(Ordering::Relaxed) % list.len();
        let now = Instant::now();
        let health = self.health.lock().unwrap_or_else(|e| e.into_inner());

        let mut ready = Vec::with_capacity(list.len());
        let mut cooled: Vec<(Instant, usize, String)> = Vec::new();

        let is_cooled = |url: &str| -> Option<Instant> {
            health
                .get(url)
                .and_then(|h| h.cooldown_until)
                .filter(|&until| until > now)
        };

        if let Some(until) = is_cooled(&list[active]) {
            cooled.push((until, active, list[active].clone()));
        } else {
            ready.push((active, list[active].clone()));
        }

        for (idx, url) in list.iter().enumerate() {
            if idx == active {
                continue;
            }
            if let Some(until) = is_cooled(url) {
                cooled.push((until, idx, url.clone()));
            } else {
                ready.push((idx, url.clone()));
            }
        }

        cooled.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, idx, url) in cooled {
            ready.push((idx, url));
        }
        ready
    }

    pub fn record_success(&self, url: &str, rtt_ms: f64) {
        let norm = url.trim().trim_end_matches('/').to_string();
        {
            let mut health = self.health.lock().unwrap_or_else(|e| e.into_inner());
            let entry = health.entry(norm.clone()).or_default();
            entry.consecutive_failures = 0;
            entry.cooldown_until = None;
            entry.last_success = Some(Instant::now());
            entry.last_rtt_ms = Some(rtt_ms);
            entry.last_error = None;
        }
        let list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = list.iter().position(|u| u.eq_ignore_ascii_case(&norm)) {
            self.active_idx.store(pos, Ordering::SeqCst);
        }
    }

    pub fn record_failure(&self, url: &str, err: &str) {
        let norm = url.trim().trim_end_matches('/').to_string();
        let multi = self.endpoints.lock().unwrap_or_else(|e| e.into_inner()).len() > 1;
        let mut health = self.health.lock().unwrap_or_else(|e| e.into_inner());
        let entry = health.entry(norm).or_default();
        entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
        entry.last_error = Some(err.to_string());
        if multi {
            let shift = entry.consecutive_failures.saturating_sub(1).min(4);
            let secs = (ENDPOINT_COOLDOWN_BASE_SEC << shift).min(ENDPOINT_COOLDOWN_MAX_SEC);
            entry.cooldown_until = Some(Instant::now() + Duration::from_secs(secs));
        } else {
            entry.cooldown_until = None;
        }
    }

    pub fn reset_cooldowns(&self) {
        let mut health = self.health.lock().unwrap_or_else(|e| e.into_inner());
        for entry in health.values_mut() {
            entry.cooldown_until = None;
        }
        *self
            .last_upgrade_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn refresh_rankings(&self) {
        let mut list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        if list.is_empty() {
            return;
        }
        let cur_idx = self.active_idx.load(Ordering::Relaxed) % list.len();
        let cur_url = list[cur_idx].clone();
        sort_coordinator_endpoints_fastest_first(&mut list);
        if let Some(pos) = list.iter().position(|u| u.eq_ignore_ascii_case(&cur_url)) {
            self.active_idx.store(pos, Ordering::SeqCst);
        } else {
            self.active_idx.store(0, Ordering::SeqCst);
        }
        drop(list);
        self.reset_cooldowns();
    }

    /// Returns higher-priority (faster) endpoints ahead of the currently active backup link
    /// when the periodic upgrade probe interval has elapsed.
    pub fn take_faster_upgrade_candidates(&self) -> Vec<(usize, String)> {
        let list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        if list.len() <= 1 {
            return Vec::new();
        }
        let active = self.active_idx.load(Ordering::Relaxed) % list.len();
        if active == 0 {
            return Vec::new();
        }
        let mut last = self.last_upgrade_probe.lock().unwrap_or_else(|e| e.into_inner());
        let due = last.is_none_or(|t| t.elapsed() >= Duration::from_secs(FASTER_LINK_UPGRADE_PROBE_INTERVAL_SEC));
        if !due {
            return Vec::new();
        }
        *last = Some(Instant::now());
        list.iter()
            .enumerate()
            .take(active)
            .map(|(i, u)| (i, u.clone()))
            .collect()
    }

    pub fn promote_to(&self, idx: usize) -> String {
        let list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        if list.is_empty() {
            return String::new();
        }
        let clamped = idx.min(list.len() - 1);
        self.active_idx.store(clamped, Ordering::SeqCst);
        let url = list[clamped].clone();
        let mut health = self.health.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = health.get_mut(&url) {
            entry.cooldown_until = None;
        }
        url
    }

    pub fn merge_endpoints(&self, extra_urls: &[String]) {
        let mut list = self.endpoints.lock().unwrap_or_else(|e| e.into_inner());
        let current_url = if list.is_empty() {
            None
        } else {
            let idx = self.active_idx.load(Ordering::Relaxed) % list.len();
            Some(list[idx].clone())
        };
        let mut changed = false;
        for raw in extra_urls {
            let norm = raw.trim().trim_end_matches('/').to_string();
            if !norm.is_empty() && !list.iter().any(|u| u.eq_ignore_ascii_case(&norm)) {
                list.push(norm);
                changed = true;
            }
        }
        if changed {
            sort_coordinator_endpoints_fastest_first(&mut list);
            if let Some(cur) = current_url {
                if let Some(pos) = list.iter().position(|u| u.eq_ignore_ascii_case(&cur)) {
                    self.active_idx.store(pos, Ordering::SeqCst);
                }
            }
        }
    }

    pub fn retarget(&self, primary: String, backups: Vec<String>) {
        let mut list = Vec::new();
        let p = primary.trim().trim_end_matches('/').to_string();
        if !p.is_empty() {
            list.push(p);
        }
        for b in backups {
            let norm = b.trim().trim_end_matches('/').to_string();
            if !norm.is_empty() && !list.iter().any(|u| u.eq_ignore_ascii_case(&norm)) {
                list.push(norm);
            }
        }
        sort_coordinator_endpoints_fastest_first(&mut list);
        *self.endpoints.lock().unwrap_or_else(|e| e.into_inner()) = list;
        self.active_idx.store(0, Ordering::SeqCst);
        self.health.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *self.last_upgrade_probe.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn len(&self) -> usize {
        self.endpoints.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone, Default)]
struct AsyncVenvProbeState {
    python_exe: Option<PathBuf>,
    training_venv_ready: bool,
    unsloth_available: bool,
    last_probed: Option<Instant>,
}

/// Non-blocking venv probe running `import torch; import unsloth` on `spawn_blocking`
/// so `send_heartbeat_once()` NEVER stalls past the `12s` lease TTL.
pub struct AsyncVenvProbe {
    state: Arc<Mutex<AsyncVenvProbeState>>,
    in_flight: Arc<AtomicBool>,
}

impl Default for AsyncVenvProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncVenvProbe {
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(AsyncVenvProbeState::default())),
            in_flight: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn get_cached(&self) -> (Option<PathBuf>, bool, bool) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (st.python_exe.clone(), st.training_venv_ready, st.unsloth_available)
    }

    pub fn invalidate(&self) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .last_probed = None;
    }

    /// Returns cached `(training_venv_ready, unsloth_available)` immediately and triggers a
    /// background `spawn_blocking` refresh if stale (`300s` TTL when ready, `30s` retry when
    /// not yet ready / timed out) or never probed.
    pub fn get_or_trigger_refresh(
        &self,
        workspace_root: PathBuf,
        bundle_source_dir: Option<PathBuf>,
    ) -> (bool, bool) {
        let (stale, cached_res) = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let ttl_sec = if st.training_venv_ready {
                VENV_PROBE_CACHE_TTL_SEC
            } else {
                VENV_PROBE_RETRY_TTL_SEC
            };
            let is_stale = st
                .last_probed
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(ttl_sec));
            (is_stale, (st.training_venv_ready, st.unsloth_available))
        };
        if stale
            && self
                .in_flight
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
        {
            let st_arc = Arc::clone(&self.state);
            let flag = Arc::clone(&self.in_flight);
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(move || {
                    let (py_opt, unsloth_ok) =
                        probe_worker_venv_with_extras(&workspace_root, bundle_source_dir.as_deref());
                    let ready = py_opt.is_some();
                    let mut st = st_arc.lock().unwrap_or_else(|e| e.into_inner());
                    st.python_exe = py_opt;
                    st.training_venv_ready = ready;
                    st.unsloth_available = unsloth_ok;
                    st.last_probed = Some(Instant::now());
                    flag.store(false, Ordering::SeqCst);
                });
            } else {
                // Unit test context without Tokio runtime: mark not in flight without blocking.
                self.in_flight.store(false, Ordering::SeqCst);
            }
        }
        cached_res
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct ArtifactSyncRequest {
    training_bundle_version: Option<String>,
    engine_bundle_version: Option<String>,
    desired_model_digest: Option<String>,
}

/// Cloneable live control handle attached to `ClusterSupervisorState` so config toggles
/// and `OfloNode` GUI pairing immediately retarget the running `WorkerAgent` without restarts.
#[derive(Clone)]
pub struct WorkerControlHandle {
    agent: Arc<WorkerAgent>,
}

impl WorkerControlHandle {
    pub fn set_contribute_hardware(&self, contribute: bool) {
        self.agent.set_contribute_hardware(contribute);
    }

    pub fn retarget_coordinator(&self, coordinator_url: String, auth_token: String) {
        self.agent.retarget_coordinator(coordinator_url, auth_token);
    }

    pub fn retarget_coordinator_endpoints(
        &self,
        primary_url: String,
        backup_urls: Vec<String>,
        auth_token: String,
        transport_mode: Option<ClusterTransportMode>,
    ) {
        self.agent.retarget_coordinator_endpoints(
            primary_url,
            backup_urls,
            auth_token,
            transport_mode,
        );
    }

    pub fn set_transport_mode(&self, mode: ClusterTransportMode) {
        self.agent.set_transport_mode(mode);
    }

    pub fn refresh_network(&self) {
        self.agent.refresh_network();
    }

    pub fn connection_health_snapshot(&self) -> WorkerConnectionHealth {
        self.agent.connection_health_snapshot()
    }

    pub fn live_appliance_snapshot(
        &self,
    ) -> (WorkerPhase, Option<String>, Option<f64>, WorkUnitSpec, String) {
        let phase = *self.agent.phase.lock().unwrap_or_else(|e| e.into_inner());
        let err = self
            .agent
            .worker_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let pct = *self
            .agent
            .sync_progress_pct
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let wu = self
            .agent
            .active_work_unit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let coord = self.agent.endpoint_pool.current();
        (phase, err, pct, wu, coord)
    }

    pub fn coordinator_url(&self) -> String {
        self.agent.endpoint_pool.current()
    }

    pub async fn drain_inference_now(&self) -> InferenceDrainResult {
        self.agent.drain_inference_now().await
    }

    pub async fn restore_inference_now(&self) {
        self.agent.restore_inference_now().await;
    }
}

pub fn select_worker_workspace_root(
    drives: &[StorageDriveProfile],
    min_free_gb: u64,
    fallback_dir: &Path,
) -> PathBuf {
    let ranked = rank_drives_fastest_first(drives);
    let min_bytes = min_free_gb.saturating_mul(1024 * 1024 * 1024);
    for d in ranked {
        let root = d.drive_root.trim();
        if d.free_bytes >= min_bytes && !root.is_empty() {
            let normalized = if root.len() == 2 && root.as_bytes()[1] == b':' {
                format!("{root}\\")
            } else {
                root.to_string()
            };
            return PathBuf::from(normalized).join("OffloadWorker");
        }
    }
    fallback_dir.join("cluster-worker")
}

fn bundle_sha_short(sha: &str) -> String {
    let trimmed = sha.trim();
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    let prefix: String = hex_part
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if prefix.is_empty() {
        "latest".to_string()
    } else {
        prefix
    }
}

fn cleanup_old_bundle_archives(workspace_root: &Path, prefix: &str, keep_path: &Path) {
    let Ok(entries) = fs::read_dir(workspace_root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == keep_path || !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with(prefix) && (name.ends_with(".tar") || name.ends_with(".part")) {
            let _ = fs::remove_file(&path);
        }
    }
}

const VENV_PROBE_CACHE_TTL_SEC: u64 = 300;
const VENV_PROBE_RETRY_TTL_SEC: u64 = 30;
// Runs strictly off-heartbeat on spawn_blocking, so allow full cold Windows torch+unsloth import.
const PYTHON_PROBE_TIMEOUT_SEC: u64 = 90;
const PYTHON_QUICK_CRASH_SEC: u64 = 30;
const WORKLOAD_BACKOFF_BASE_SEC: u64 = 2;
const WORKLOAD_BACKOFF_CAP_SEC: u64 = 30;
const WORKLOAD_CIRCUIT_CRASH_THRESHOLD: u32 = 5;
const WORKLOAD_CIRCUIT_PAUSE_SEC: u64 = 120;
const WORKER_TRAIN_LOG_FILE: &str = "worker-train.log";
const WORKER_CONTAINER_TRAIN_LOG_FILE: &str = "worker-container-train.log";
const WORKER_RPC_LOG_FILE: &str = "worker-rpc.log";
const WORKER_SLOT_LOG_FILE: &str = "worker-slot.log";
const RPC_MISSING_WAIT_MSG: &str =
    "Waiting for Oflo RPC engine runtime (training remains ready)";
const LLAMA_MISSING_WAIT_MSG: &str =
    "Waiting for Oflo native engine runtime (training remains ready)";

#[derive(Debug, Clone)]
struct CachedVenvProbe {
    probed_at: Instant,
    watched_mtimes: Vec<(PathBuf, Option<SystemTime>)>,
    result: (Option<PathBuf>, bool),
}

type VenvProbeCacheKey = (PathBuf, Option<PathBuf>, Option<String>);

fn venv_probe_cache() -> &'static Mutex<HashMap<VenvProbeCacheKey, CachedVenvProbe>> {
    static CACHE: OnceLock<Mutex<HashMap<VenvProbeCacheKey, CachedVenvProbe>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn collect_venv_candidates(
    workspace_root: &Path,
    bundle_source_dir: Option<&Path>,
) -> Vec<(PathBuf, bool)> {
    let mut candidates: Vec<(PathBuf, bool)> = Vec::new();
    if let Ok(env_py) = std::env::var("OFLO_TRAINING_PYTHON") {
        let trimmed = env_py.trim();
        if !trimmed.is_empty() {
            candidates.push((PathBuf::from(trimmed), true));
        }
    }
    candidates.push((workspace_root.join(".venv").join("Scripts").join("python.exe"), false));
    candidates.push((workspace_root.join("training").join(".venv").join("Scripts").join("python.exe"), false));
    candidates.push((workspace_root.join(".venv").join("bin").join("python"), false));
    candidates.push((workspace_root.join("training").join(".venv").join("bin").join("python"), false));
    if let Some(bdir) = bundle_source_dir {
        candidates.push((bdir.join(".venv").join("Scripts").join("python.exe"), false));
        candidates.push((bdir.join(".venv").join("bin").join("python"), false));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            candidates.push((
                root.join("local-aide")
                    .join("training-staging")
                    .join(".venv")
                    .join("Scripts")
                    .join("python.exe"),
                false,
            ));
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE") {
        let home_path = PathBuf::from(home);
        candidates.push((
            home_path
                .join("local-aide")
                .join("training")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
            false,
        ));
        candidates.push((
            home_path
                .join("local-aide")
                .join("training")
                .join(".venv")
                .join("bin")
                .join("python"),
            false,
        ));
        candidates.push((
            home_path
                .join("local-aide")
                .join("training-staging")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
            false,
        ));
        candidates.push((
            home_path
                .join("oflo")
                .join("training")
                .join(".venv")
                .join("Scripts")
                .join("python.exe"),
            false,
        ));
    }
    candidates
}

fn find_site_packages_dir(python_exe: &Path) -> Option<PathBuf> {
    let venv_root = python_exe.parent()?.parent()?;
    let win_sp = venv_root.join("Lib").join("site-packages");
    if win_sp.is_dir() {
        return Some(win_sp);
    }
    let unix_lib = venv_root.join("lib");
    if let Ok(entries) = fs::read_dir(&unix_lib) {
        for entry in entries.flatten() {
            let p = entry.path().join("site-packages");
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    None
}

fn snapshot_candidate_mtimes(candidates: &[(PathBuf, bool)]) -> Vec<(PathBuf, Option<SystemTime>)> {
    let mut watched = Vec::new();
    for (py, _) in candidates {
        let py_mtime = fs::metadata(py).ok().and_then(|m| m.modified().ok());
        watched.push((py.clone(), py_mtime));
        if let Some(venv_root) = py.parent().and_then(|p| p.parent()) {
            let root_mtime = fs::metadata(venv_root).ok().and_then(|m| m.modified().ok());
            watched.push((venv_root.to_path_buf(), root_mtime));
            let sp = find_site_packages_dir(py).unwrap_or_else(|| venv_root.join("Lib").join("site-packages"));
            let sp_mtime = fs::metadata(&sp).ok().and_then(|m| m.modified().ok());
            watched.push((sp.clone(), sp_mtime));
            let uns_dir = sp.join("unsloth");
            let uns_mtime = fs::metadata(&uns_dir).ok().and_then(|m| m.modified().ok());
            watched.push((uns_dir, uns_mtime));
        }
    }
    watched
}

fn run_python_cuda_unsloth_probe(python_exe: &Path) -> Option<(bool, bool)> {
    const PROBE_SCRIPT: &str = "import json\ntry:\n import torch\n cuda = bool(torch.cuda.is_available())\nexcept Exception:\n cuda = False\ntry:\n import unsloth\n uns = True\nexcept Exception:\n uns = False\nprint('OFLO_PROBE_JSON:' + json.dumps({'cuda': cuda, 'unsloth': uns}))\n";

    let mut cmd = Command::new(python_exe);
    cmd.args(["-c", PROBE_SCRIPT])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let mut child = cmd.spawn().ok()?;
    let deadline = Instant::now() + Duration::from_secs(PYTHON_PROBE_TIMEOUT_SEC);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(40));
            }
            Err(_) => return None,
        }
    }
    let out = child.wait_with_output().ok()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    for line in stdout.lines().rev() {
        if let Some(json_str) = line.trim().strip_prefix("OFLO_PROBE_JSON:") {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
                let cuda = v.get("cuda").and_then(|b| b.as_bool()).unwrap_or(false);
                let unsloth = v.get("unsloth").and_then(|b| b.as_bool()).unwrap_or(false);
                return Some((cuda, unsloth));
            }
        }
    }
    None
}

pub fn probe_worker_venv(workspace_root: &Path) -> (Option<PathBuf>, bool) {
    probe_worker_venv_with_extras(workspace_root, None)
}

pub fn probe_worker_venv_with_extras(
    workspace_root: &Path,
    bundle_source_dir: Option<&Path>,
) -> (Option<PathBuf>, bool) {
    let env_override = std::env::var("OFLO_TRAINING_PYTHON")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let cache_key: VenvProbeCacheKey = (
        workspace_root.to_path_buf(),
        bundle_source_dir.map(Path::to_path_buf),
        env_override,
    );
    let candidates = collect_venv_candidates(workspace_root, bundle_source_dir);
    let current_mtimes = snapshot_candidate_mtimes(&candidates);

    {
        let cache = venv_probe_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = cache.get(&cache_key) {
            if entry.probed_at.elapsed() < Duration::from_secs(VENV_PROBE_CACHE_TTL_SEC)
                && entry.watched_mtimes == current_mtimes
            {
                return entry.result.clone();
            }
        }
    }

    let mut result: (Option<PathBuf>, bool) = (None, false);
    for (py, is_env_override) in &candidates {
        if !py.is_file() {
            continue;
        }
        let site_pkgs = find_site_packages_dir(py);
        let has_torch_dir = site_pkgs
            .as_ref()
            .map(|sp| sp.join("torch").exists())
            .unwrap_or(*is_env_override);
        if !has_torch_dir && !is_env_override {
            continue;
        }
        if let Some((cuda_ok, unsloth_ok)) = run_python_cuda_unsloth_probe(py) {
            if cuda_ok {
                result = (Some(py.clone()), unsloth_ok);
                break;
            }
        }
    }

    // Only cache negative probe results briefly so transient post-boot slow imports recover quickly.
    if result.0.is_some() {
        let mut cache = venv_probe_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.insert(
            cache_key,
            CachedVenvProbe {
                probed_at: Instant::now(),
                watched_mtimes: current_mtimes,
                result: result.clone(),
            },
        );
    }
    result
}

fn find_exe_in_path_env(exe_names: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if dir.as_os_str().is_empty() {
            continue;
        }
        for name in exe_names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn collect_engine_search_dirs(workspace_root: &Path, engine_dir: &Path) -> Vec<PathBuf> {
    let mut dirs_to_search = Vec::with_capacity(14);
    // 0) Prefer staged Strata drop-ins (<engine_dir>/strata and <workspace>/engine/strata) first.
    if !workspace_root.as_os_str().is_empty() {
        let ws_strata = workspace_root.join("engine").join("strata");
        dirs_to_search.push(ws_strata.clone());
        dirs_to_search.push(ws_strata.join("bin"));
    }
    if !engine_dir.as_os_str().is_empty() {
        let ed_strata = engine_dir.join("strata");
        dirs_to_search.push(ed_strata.clone());
        dirs_to_search.push(ed_strata.join("bin"));
    }
    // 1) <workspace_root>/engine and <workspace_root>/engine/bin
    if !workspace_root.as_os_str().is_empty() {
        let ws_engine = workspace_root.join("engine");
        dirs_to_search.push(ws_engine.clone());
        dirs_to_search.push(ws_engine.join("bin"));
    }
    // 2) <cfg.engine_dir> and <cfg.engine_dir>/bin
    if !engine_dir.as_os_str().is_empty() {
        dirs_to_search.push(engine_dir.to_path_buf());
        dirs_to_search.push(engine_dir.join("bin"));
    }
    // 2.5) Sibling dir of running binary (where unified Oflo.exe extracts oflo-rpc/oflo-engine)
    // and <RepoRoot>/rust/bin + <RepoRoot>/local-aide/llama-cpp
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            dirs_to_search.push(exe_dir.to_path_buf());
        }
        if let Some(repo_root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            dirs_to_search.push(repo_root.join("rust").join("bin"));
            let repo_llama = repo_root.join("local-aide").join("llama-cpp");
            dirs_to_search.push(repo_llama.clone());
            dirs_to_search.push(repo_llama.join("bin"));
        }
    }
    // 3) %USERPROFILE%/local-aide/bin (unified Oflo.exe extraction dir), engine/strata, engine, and llama-cpp
    let user_profile = std::env::var_os("USERPROFILE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(dirs::home_dir);
    if let Some(home) = user_profile {
        dirs_to_search.push(home.join("local-aide").join("bin"));
        let local_aide_engine = home.join("local-aide").join("engine");
        dirs_to_search.push(local_aide_engine.join("strata"));
        dirs_to_search.push(local_aide_engine.join("strata").join("bin"));
        dirs_to_search.push(local_aide_engine.clone());
        dirs_to_search.push(local_aide_engine.join("bin"));
        let local_aide_llama = home.join("local-aide").join("llama-cpp");
        dirs_to_search.push(local_aide_llama.clone());
        dirs_to_search.push(local_aide_llama.join("bin"));
    }
    // 4) %LOCALAPPDATA%/Oflo/bin and legacy llama.cpp dirs
    let local_app_data = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(dirs::data_local_dir);
    if let Some(local_app) = local_app_data {
        dirs_to_search.push(local_app.join("Oflo").join("bin"));
        dirs_to_search.push(local_app.join("llama.cpp"));
        dirs_to_search.push(local_app.join("Programs").join("llama.cpp"));
    }
    dirs_to_search
}

/// Resolves ONLY native OFRP v2 `oflo-rpc[.exe]` (never legacy ggml RPC binaries)
/// across workspace engine cache, configured engine dir, local-aide bin, and PATH.
pub fn resolve_rpc_server_exe(workspace_root: &Path, engine_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_exe) = std::env::var("OFLO_RPC_SERVER_EXE") {
        let trimmed = env_exe.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let names: &[&str] = if cfg!(windows) {
        &["oflo-rpc.exe"]
    } else {
        &["oflo-rpc"]
    };
    for dir in collect_engine_search_dirs(workspace_root, engine_dir) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    find_exe_in_path_env(names)
}

/// Resolves native Oflo v8 `oflo-engine.exe` across env override, engine search dirs, and PATH.
pub fn resolve_oflo_engine_exe(workspace_root: &Path, engine_dir: &Path) -> Option<PathBuf> {
    if let Ok(env_exe) = std::env::var("OFLO_V8_ENGINE_EXE") {
        let trimmed = env_exe.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let names: &[&str] = if cfg!(windows) {
        &["oflo-engine.exe"]
    } else {
        &["oflo-engine"]
    };
    for dir in collect_engine_search_dirs(workspace_root, engine_dir) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    find_exe_in_path_env(names)
}

/// Resolves native `oflo-engine[.exe]` (compat alias).
pub fn resolve_llama_server_exe(workspace_root: &Path, engine_dir: &Path) -> Option<PathBuf> {
    resolve_oflo_engine_exe(workspace_root, engine_dir)
}

/// Probes live worker runtime readiness:
/// `(training_venv_ready, unsloth_available, llama_cpp_ready, rpc_server_ready)`.
pub fn probe_worker_capabilities(
    workspace_root: &Path,
    engine_dir: &Path,
    bundle_source_dir: Option<&Path>,
) -> (bool, bool, bool, bool) {
    let (py, unsloth) = probe_worker_venv_with_extras(workspace_root, bundle_source_dir);
    let llama_ready = resolve_llama_server_exe(workspace_root, engine_dir).is_some()
        || resolve_oflo_engine_exe(workspace_root, engine_dir).is_some();
    let rpc_ready = resolve_rpc_server_exe(workspace_root, engine_dir).is_some();
    (py.is_some(), unsloth, llama_ready, rpc_ready)
}

pub fn is_gguf_magic_file(path: &Path) -> bool {
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

/// Resolves the primary GGUF file in `dir`, supporting both `.gguf` files
/// (preferring `*-00001-of-*.gguf`, else largest `.gguf`) and headerless/extensionless
/// Ollama GGUF blobs whose first 4 bytes are `b"GGUF"` (selecting the largest).
pub fn find_primary_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut first_shards: Vec<(PathBuf, u64)> = Vec::new();
    let mut gguf_files: Vec<(PathBuf, u64)> = Vec::new();
    let mut magic_files: Vec<(PathBuf, u64)> = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "part" | "tmp" | "json" | "txt" | "log" | "md")
            || file_name.ends_with(".part")
            || file_name.ends_with(".tmp")
        {
            continue;
        }
        let len = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if ext == "gguf" {
            if file_name.contains("-00001-of-") {
                first_shards.push((path, len));
            } else {
                gguf_files.push((path, len));
            }
        } else if is_gguf_magic_file(&path) {
            magic_files.push((path, len));
        }
    }

    if !first_shards.is_empty() {
        first_shards.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        return first_shards.into_iter().next().map(|(p, _)| p);
    }
    if !gguf_files.is_empty() {
        gguf_files.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        return gguf_files.into_iter().next().map(|(p, _)| p);
    }
    if !magic_files.is_empty() {
        magic_files.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        return magic_files.into_iter().next().map(|(p, _)| p);
    }
    None
}

/// Validates that a named split GGUF shard (`*-00001-of-NNNNN.gguf`) has ALL `1..=N` sibling
/// shard files present and non-empty in the same directory so `oflo-engine` is never launched
/// against a partial/aborted download.
fn is_complete_named_split_set(first_shard: &Path) -> bool {
    let Some(dir) = first_shard.parent() else {
        return false;
    };
    let Some(fname) = first_shard.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = fname.to_ascii_lowercase();
    let Some(marker_pos) = lower.rfind("-00001-of-") else {
        return true;
    };
    let after = &fname[marker_pos + "-00001-of-".len()..];
    let Some(dot_pos) = after.rfind('.') else {
        return false;
    };
    let total_str = &after[..dot_pos];
    let ext_with_dot = &after[dot_pos..];
    let Ok(total) = total_str.parse::<usize>() else {
        return false;
    };
    if total <= 1 {
        return true;
    }
    let width = total_str.len().max(5);
    let prefix = &fname[..marker_pos];
    for idx in 1..=total {
        let sibling_name = format!("{prefix}-{idx:0width$}-of-{total:0width$}{ext_with_dot}");
        let sibling_path = dir.join(&sibling_name);
        match fs::metadata(&sibling_path) {
            Ok(m) if m.is_file() && m.len() > 0 => {}
            _ => return false,
        }
    }
    true
}

/// Resolves a launchable GGUF path in `dir` for `oflo-engine`.
/// Verifies split-shard completeness before returning any shard so incomplete/aborted downloads
/// never launch `oflo-engine` into `OFLO_CLI_ERR_INCOMPLETE_SHARDS`.
/// When multi-shard blobs without `-00001-of-NNNNN.gguf` suffixes are present, reads each shard's
/// `split.no` / `split.count` GGUF header metadata and stages zero-copy NTFS hardlinks in
/// `dir/staged-shards/model-00001-of-NNNNN.gguf` .. `model-NNNNN-of-NNNNN.gguf`.
pub fn stage_gguf_shards_for_worker(dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    type RawShard = (PathBuf, u64, Option<(u16, u16)>);
    let mut named_first: Vec<(PathBuf, u64)> = Vec::new();
    let mut raw_shards: Vec<RawShard> = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "part" | "tmp" | "json" | "txt" | "log" | "md")
            || file_name.ends_with(".part")
            || file_name.ends_with(".tmp")
        {
            continue;
        }
        let len = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        if ext == "gguf" && file_name.contains("-00001-of-") {
            if is_complete_named_split_set(&path) {
                named_first.push((path, len));
            }
        } else if ext == "gguf" || is_gguf_magic_file(&path) {
            let split = crate::gguf::read_gguf_split_info(&path);
            raw_shards.push((path, len, split));
        }
    }

    if !named_first.is_empty() {
        named_first.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        return named_first.into_iter().next().map(|(p, _)| p);
    }

    if raw_shards.is_empty() {
        return None;
    }

    // Separate true split-GGUF shards (split.count > 1) from standalone files (single-file models
    // or auxiliary multimodal mmproj blobs) so multimodal MoE models NEVER link mmproj as a shard!
    let mut split_shards: Vec<RawShard> = raw_shards
        .iter()
        .filter(|(_, _, sp)| sp.is_some_and(|(_, cnt)| cnt > 1))
        .cloned()
        .collect();

    if split_shards.is_empty() {
        // Standalone GGUF(s): ignore auxiliary mmproj blobs and incomplete named non-first shards.
        let mut candidates: Vec<RawShard> = raw_shards
            .into_iter()
            .filter(|(p, _, _)| {
                let n = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                !n.contains("mmproj") && !n.contains("-of-00")
            })
            .collect();
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        return Some(candidates[0].0.clone());
    }

    let expected_split_count = split_shards
        .iter()
        .filter_map(|(_, _, sp)| sp.map(|(_, cnt)| cnt as usize))
        .max()
        .unwrap_or(0);
    if expected_split_count > 1 && split_shards.len() < expected_split_count {
        return None;
    }

    // Multi-shard GGUF blobs without -00001-of-NNNNN.gguf names: stage zero-copy hardlinks
    // ordered strictly by GGUF `split.no`.
    split_shards.sort_by(|a, b| match (a.2, b.2) {
        (Some((no_a, _)), Some((no_b, _))) => no_a.cmp(&no_b),
        _ => b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    });

    let staged_dir = dir.join("staged-shards");
    if fs::create_dir_all(&staged_dir).is_err() {
        return Some(split_shards[0].0.clone());
    }
    let total = split_shards.len();
    let expected_names: HashSet<String> = (1..=total)
        .map(|i| format!("model-{i:05}-of-{total:05}.gguf"))
        .collect();
    if let Ok(rd) = fs::read_dir(&staged_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if p.is_file() && !expected_names.contains(&name) {
                let _ = fs::remove_file(&p);
            }
        }
    }
    let mut first_path: Option<PathBuf> = None;
    for (idx, (src, _, _)) in split_shards.iter().enumerate() {
        let dst = staged_dir.join(format!("model-{:05}-of-{:05}.gguf", idx + 1, total));
        let needs_link = fs::metadata(&dst)
            .ok()
            .zip(fs::metadata(src).ok())
            .is_none_or(|(d, s)| d.len() != s.len());
        if needs_link {
            let _ = fs::remove_file(&dst);
            if fs::hard_link(src, &dst).is_err() && fs::copy(src, &dst).is_err() {
                return Some(split_shards[0].0.clone());
            }
        }
        if idx == 0 {
            first_path = Some(dst);
        }
    }
    first_path
}

/// Returns `true` when `a` and `b` belong to the same persistent warm training session so
/// prewarm (`round = 0` / `start_round`) -> round `R` and round advances (`round 1 -> round 2`)
/// keep the live Python worker warm instead of restarting it.
pub fn is_same_warm_training_session(a: &WorkUnitSpec, b: &WorkUnitSpec) -> bool {
    match (a, b) {
        (
            WorkUnitSpec::TrainShard {
                session_id: sa,
                tier: ta,
                base_model_tag: tag_a,
                base_model_digest: da,
                ..
            },
            WorkUnitSpec::TrainShard {
                session_id: sb,
                tier: tb,
                base_model_tag: tag_b,
                base_model_digest: db,
                ..
            },
        ) => {
            let same_digest = da == db
                || ((da.is_empty() || db.is_empty())
                    && (tag_a.is_empty()
                        || tag_b.is_empty()
                        || tag_a.eq_ignore_ascii_case(tag_b)));
            !sa.is_empty() && sa == sb && ta == tb && same_digest
        }
        (
            WorkUnitSpec::TrainPipelineStage {
                session_id: sa,
                base_model_tag: tag_a,
                base_model_digest: da,
                ..
            },
            WorkUnitSpec::TrainPipelineStage {
                session_id: sb,
                base_model_tag: tag_b,
                base_model_digest: db,
                ..
            },
        ) => {
            let same_digest = da == db
                || ((da.is_empty() || db.is_empty())
                    && (tag_a.is_empty()
                        || tag_b.is_empty()
                        || tag_a.eq_ignore_ascii_case(tag_b)));
            !sa.is_empty() && sa == sb && same_digest
        }
        (
            WorkUnitSpec::TrainEvalOffload { session_id: sa, .. },
            WorkUnitSpec::TrainEvalOffload { session_id: sb, .. },
        ) => !sa.is_empty() && sa == sb,
        _ => false,
    }
}

fn training_tier_to_cli_str(tier: TrainingTier) -> &'static str {
    match tier {
        TrainingTier::FullGpu => "full_gpu",
        TrainingTier::CpuOffload => "cpu_offload",
        TrainingTier::EvalOffload => "eval_offload",
        TrainingTier::SoloExcluded => "solo_excluded",
    }
}

fn normalize_recovered_digest(dir_name: &str) -> String {
    if dir_name.starts_with("sha256")
        && dir_name.len() == 70
        && dir_name[6..].chars().all(|c| c.is_ascii_hexdigit())
    {
        format!("sha256:{}", &dir_name[6..])
    } else if dir_name.starts_with("sha256-")
        && dir_name.len() == 71
        && dir_name[7..].chars().all(|c| c.is_ascii_hexdigit())
    {
        format!("sha256:{}", &dir_name[7..])
    } else {
        dir_name.to_string()
    }
}

fn read_log_tail(path: &Path, max_lines: usize) -> String {
    let Ok(raw) = fs::read(path) else {
        return String::new();
    };
    let content = String::from_utf8_lossy(&raw);
    let lines: Vec<&str> = content
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let start = lines.len().saturating_sub(max_lines);
    let joined = lines[start..].join(" | ");
    if joined.chars().count() > 500 {
        let truncated: String = joined.chars().take(500).collect();
        format!("{truncated}...")
    } else {
        joined
    }
}

fn log_indicates_error(tail: &str) -> bool {
    let lower = tail.to_ascii_lowercase();
    lower.contains("traceback")
        || lower.contains("error:")
        || lower.contains("exception")
        || lower.contains("out of memory")
        || lower.contains("cuda error")
        || lower.contains("modulenotfounderror")
        || lower.contains("importerror")
        || lower.contains("unrecognized arguments")
        || lower.contains("usage:")
        || lower.contains("failed")
}

pub fn build_python_worker_args(
    cfg: &WorkerAgentConfig,
    workspace_root: &Path,
    work_unit: &WorkUnitSpec,
) -> Vec<String> {
    let model_cache_dir = workspace_root.join("model-cache");
    let local_agent_url = format!("http://127.0.0.1:{}", cfg.local_daemon_port);
    let mut args = Vec::new();
    match work_unit {
        WorkUnitSpec::TrainShard {
            session_id,
            round,
            tier,
            base_model_tag,
            base_model_digest,
            lora_r,
            lora_alpha,
            target_modules,
            batch_size,
            grad_accum_steps,
            max_seq_len,
            offload_layers,
            offload_embedding,
            sync_every_steps,
            recipe,
            base_checkpoint_round,
            base_checkpoint_sha256,
            assigned_steps,
            allow_disk_offload,
            gpu_device_index,
            max_seq_len_cap,
            sync_coupling,
            preferred_delta_format,
            overlap_upload,
            coordinator_base_url,
            ..
        } => {
            let resolved_coord_url = coordinator_base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&cfg.coordinator_url)
                .to_string();
            args.extend([
                "--coordinator-url".to_string(),
                resolved_coord_url,
                "--node-id".to_string(),
                cfg.node_id.clone(),
                "--session-id".to_string(),
                session_id.clone(),
                "--round".to_string(),
                round.to_string(),
                "--workspace".to_string(),
                workspace_root.to_string_lossy().to_string(),
                "--model-cache-dir".to_string(),
                model_cache_dir.to_string_lossy().to_string(),
                "--local-agent-url".to_string(),
                local_agent_url,
                "--tier".to_string(),
                training_tier_to_cli_str(*tier).to_string(),
                "--sync-mode".to_string(),
                sync_coupling.wire_sync_mode().to_string(),
                "--delta-format".to_string(),
                preferred_delta_format
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("safetensors")
                    .to_string(),
                "--wire-dtype".to_string(),
                "bf16".to_string(),
            ]);
            if *overlap_upload {
                args.push("--overlap-upload".to_string());
            }
            if !base_model_tag.trim().is_empty() {
                args.extend(["--base-model-tag".to_string(), base_model_tag.clone()]);
            }
            if !base_model_digest.trim().is_empty() {
                args.extend(["--base-model-digest".to_string(), base_model_digest.clone()]);
            }
            if *lora_r > 0 {
                args.extend(["--lora-r".to_string(), lora_r.to_string()]);
            }
            if *lora_alpha > 0 {
                args.extend(["--lora-alpha".to_string(), lora_alpha.to_string()]);
            }
            if !target_modules.is_empty() {
                args.extend(["--target-modules".to_string(), target_modules.join(",")]);
            }
            if *batch_size > 0 {
                args.extend(["--batch-size".to_string(), batch_size.to_string()]);
            }
            if *grad_accum_steps > 0 {
                args.extend(["--grad-accum".to_string(), grad_accum_steps.to_string()]);
            }
            if *max_seq_len > 0 {
                let effective_seq = max_seq_len_cap
                    .map(|c| (*max_seq_len).min(c))
                    .unwrap_or(*max_seq_len);
                args.extend(["--max-seq-len".to_string(), effective_seq.to_string()]);
            }
            if *offload_layers > 0 {
                args.extend(["--offload-layers".to_string(), offload_layers.to_string()]);
            }
            if *offload_embedding {
                args.push("--offload-embedding".to_string());
            }
            if *sync_every_steps > 0 {
                args.extend(["--sync-every-steps".to_string(), sync_every_steps.to_string()]);
            }
            if *allow_disk_offload {
                args.push("--allow-disk-offload".to_string());
            }
            if let Some(steps) = assigned_steps {
                args.extend(["--assigned-steps".to_string(), steps.to_string()]);
            }
            if let Some(r0) = base_checkpoint_round {
                args.extend(["--base-checkpoint-round".to_string(), r0.to_string()]);
            }
            if let Some(sha) = base_checkpoint_sha256.as_deref().filter(|s| !s.trim().is_empty()) {
                args.extend(["--base-checkpoint-sha256".to_string(), sha.to_string()]);
            }
            if let Some(idx) = gpu_device_index.or(cfg.gpu_device_index) {
                args.extend(["--gpu-device-index".to_string(), idx.to_string()]);
            }
            if let Some(rec) = recipe {
                args.extend(["--train-method".to_string(), rec.train_method.as_str().to_string()]);
                if let Some(lr) = rec.learning_rate {
                    args.extend(["--learning-rate".to_string(), lr.to_string()]);
                }
                if let Some(lr_end) = rec.learning_rate_end {
                    args.extend(["--learning-rate-end".to_string(), lr_end.to_string()]);
                }
                if let Some(wd) = rec.weight_decay {
                    args.extend(["--weight-decay".to_string(), wd.to_string()]);
                }
                if let Some(gn) = rec.max_grad_norm {
                    args.extend(["--max-grad-norm".to_string(), gn.to_string()]);
                }
                if let Some(resp_only) = rec.train_on_responses_only {
                    args.extend(["--train-on-responses-only".to_string(), resp_only.to_string()]);
                }
                if let Some(pack) = rec.packing {
                    args.extend(["--packing".to_string(), pack.to_string()]);
                }
                if let Some(gb) = rec.grpo_beta {
                    args.extend(["--grpo-beta".to_string(), gb.to_string()]);
                }
                if let Some(db) = rec.dpo_beta {
                    args.extend(["--dpo-beta".to_string(), db.to_string()]);
                }
            }
        }
        WorkUnitSpec::TrainPipelineStage {
            session_id,
            round,
            base_model_tag,
            base_model_digest,
            lora_r,
            lora_alpha,
            target_modules,
            batch_size,
            grad_accum_steps,
            max_seq_len,
            stage_plan,
            base_checkpoint_round,
            base_checkpoint_sha256,
            coordinator_base_url,
            ..
        } => {
            let resolved_coord_url = coordinator_base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&cfg.coordinator_url)
                .to_string();
            args.extend([
                "--coordinator-url".to_string(),
                resolved_coord_url,
                "--node-id".to_string(),
                cfg.node_id.clone(),
                "--session-id".to_string(),
                session_id.clone(),
                "--round".to_string(),
                round.to_string(),
                "--workspace".to_string(),
                workspace_root.to_string_lossy().to_string(),
                "--model-cache-dir".to_string(),
                model_cache_dir.to_string_lossy().to_string(),
                "--local-agent-url".to_string(),
                local_agent_url,
                "--stage-index".to_string(),
                stage_plan.stage_index.to_string(),
                "--total-stages".to_string(),
                stage_plan.total_stages.to_string(),
                "--layer-start".to_string(),
                stage_plan.layer_start.to_string(),
                "--layer-end".to_string(),
                stage_plan.layer_end.to_string(),
                "--master-addr".to_string(),
                stage_plan.master_addr.clone(),
                "--master-port".to_string(),
                stage_plan.master_port.to_string(),
                "--peer-rank".to_string(),
                stage_plan.peer_rank.to_string(),
                "--world-size".to_string(),
                stage_plan.world_size.to_string(),
                "--schedule".to_string(),
                stage_plan.schedule.clone(),
                "--transport".to_string(),
                stage_plan.transport.clone(),
            ]);
            if !base_model_tag.trim().is_empty() {
                args.extend(["--base-model-tag".to_string(), base_model_tag.clone()]);
            }
            if !base_model_digest.trim().is_empty() {
                args.extend(["--base-model-digest".to_string(), base_model_digest.clone()]);
            }
            if *lora_r > 0 {
                args.extend(["--lora-r".to_string(), lora_r.to_string()]);
            }
            if *lora_alpha > 0 {
                args.extend(["--lora-alpha".to_string(), lora_alpha.to_string()]);
            }
            if !target_modules.is_empty() {
                args.extend(["--target-modules".to_string(), target_modules.join(",")]);
            }
            if *batch_size > 0 {
                args.extend(["--batch-size".to_string(), batch_size.to_string()]);
            }
            if *grad_accum_steps > 0 {
                args.extend(["--grad-accum".to_string(), grad_accum_steps.to_string()]);
            }
            if *max_seq_len > 0 {
                args.extend(["--max-seq-len".to_string(), max_seq_len.to_string()]);
            }
            if let Some(r0) = base_checkpoint_round {
                args.extend(["--base-checkpoint-round".to_string(), r0.to_string()]);
            }
            if let Some(sha) = base_checkpoint_sha256.as_deref().filter(|s| !s.trim().is_empty()) {
                args.extend(["--base-checkpoint-sha256".to_string(), sha.to_string()]);
            }
            if let Some(idx) = stage_plan.gpu_device_index.or(cfg.gpu_device_index) {
                args.extend(["--gpu-device-index".to_string(), idx.to_string()]);
            }
        }
        WorkUnitSpec::TrainEvalOffload {
            session_id,
            round,
            base_model_tag,
            base_model_digest,
            task_kinds,
            checkpoint_round,
            checkpoint_sha256,
            gpu_device_index,
            coordinator_base_url,
        } => {
            let resolved_coord_url = coordinator_base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&cfg.coordinator_url)
                .to_string();
            args.extend([
                "--coordinator-url".to_string(),
                resolved_coord_url,
                "--node-id".to_string(),
                cfg.node_id.clone(),
                "--session-id".to_string(),
                session_id.clone(),
                "--round".to_string(),
                round.to_string(),
                "--workspace".to_string(),
                workspace_root.to_string_lossy().to_string(),
                "--model-cache-dir".to_string(),
                model_cache_dir.to_string_lossy().to_string(),
                "--local-agent-url".to_string(),
                local_agent_url,
                "--tier".to_string(),
                "eval_offload".to_string(),
                "--eval-offload".to_string(),
            ]);
            if !base_model_tag.trim().is_empty() {
                args.extend(["--base-model-tag".to_string(), base_model_tag.clone()]);
            }
            if !base_model_digest.trim().is_empty() {
                args.extend(["--base-model-digest".to_string(), base_model_digest.clone()]);
            }
            if !task_kinds.is_empty() {
                args.extend(["--task-kinds".to_string(), task_kinds.join(",")]);
            }
            if let Some(r0) = checkpoint_round {
                args.extend(["--checkpoint-round".to_string(), r0.to_string()]);
            }
            if let Some(sha) = checkpoint_sha256.as_deref().filter(|s| !s.trim().is_empty()) {
                args.extend(["--checkpoint-sha256".to_string(), sha.to_string()]);
            }
            if let Some(idx) = gpu_device_index.or(cfg.gpu_device_index) {
                args.extend(["--gpu-device-index".to_string(), idx.to_string()]);
            }
        }
        _ => {}
    }
    args
}

#[derive(Debug, Clone)]
pub struct WorkerRuntimeSnapshot {
    pub phase: WorkerPhase,
    pub worker_error: Option<String>,
    pub worker_error_domain: Option<WorkerErrorDomain>,
    pub sync_progress_pct: Option<f64>,
    pub active_work_unit: WorkUnitSpec,
    pub workspace_root: PathBuf,
    pub training_venv_ready: bool,
    pub unsloth_available: bool,
    pub llama_cpp_ready: bool,
    pub rpc_server_ready: bool,
    pub synced_bundle_version: Option<String>,
    pub synced_engine_bundle_version: Option<String>,
}

pub type WorkerAgentSnapshot = WorkerRuntimeSnapshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkloadRetryKind {
    Rpc,
    Slot,
    Draft,
    Python,
    Container,
}

#[derive(Debug, Clone, Default)]
struct WorkloadRetryTimer {
    consecutive_failures: u32,
    retry_not_before: Option<Instant>,
    circuit_paused_until: Option<Instant>,
}

impl WorkloadRetryTimer {
    fn is_throttled(&self, now: Instant) -> bool {
        self.circuit_paused_until.is_some_and(|until| now < until)
            || self.retry_not_before.is_some_and(|until| now < until)
    }

    /// Bounded exponential backoff (2s -> 4s -> 8s -> 16s -> 30s cap) plus a circuit pause
    /// after `WORKLOAD_CIRCUIT_CRASH_THRESHOLD` consecutive failures.
    fn record_failure(&mut self, now: Instant) -> (Duration, bool) {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        if self.consecutive_failures >= WORKLOAD_CIRCUIT_CRASH_THRESHOLD {
            let pause = Duration::from_secs(WORKLOAD_CIRCUIT_PAUSE_SEC);
            self.circuit_paused_until = Some(now + pause);
            self.retry_not_before = Some(now + pause);
            (pause, true)
        } else {
            let shift = self.consecutive_failures.saturating_sub(1).min(4);
            let secs = (WORKLOAD_BACKOFF_BASE_SEC << shift).min(WORKLOAD_BACKOFF_CAP_SEC);
            let delay = Duration::from_secs(secs);
            self.retry_not_before = Some(now + delay);
            (delay, false)
        }
    }

    fn reset(&mut self) {
        self.consecutive_failures = 0;
        self.retry_not_before = None;
        self.circuit_paused_until = None;
    }
}

#[derive(Default)]
struct ActiveWorkerHandles {
    slot_guard: Option<SlotGuardHandle>,
    rpc_guard: Option<RpcGuardHandle>,
    rpc_child: Option<ZeroZombieChildGuard>,
    rpc_retry: WorkloadRetryTimer,
    slot_retry: WorkloadRetryTimer,
    draft_retry: WorkloadRetryTimer,
    python_child: Option<ZeroZombieChildGuard>,
    python_started_at: Option<Instant>,
    python_retry: WorkloadRetryTimer,
    container_child: Option<ZeroZombieChildGuard>,
    container_name: Option<String>,
    container_token_file: Option<PathBuf>,
    container_started_at: Option<Instant>,
    container_retry: WorkloadRetryTimer,
    last_container_run_key: Option<(String, u32)>,
    venv_bootstrap_child: Option<ZeroZombieChildGuard>,
}

impl ActiveWorkerHandles {
    fn retry_timer_mut(&mut self, kind: WorkloadRetryKind) -> &mut WorkloadRetryTimer {
        match kind {
            WorkloadRetryKind::Rpc => &mut self.rpc_retry,
            WorkloadRetryKind::Slot => &mut self.slot_retry,
            WorkloadRetryKind::Draft => &mut self.draft_retry,
            WorkloadRetryKind::Python => &mut self.python_retry,
            WorkloadRetryKind::Container => &mut self.container_retry,
        }
    }

    fn clear_other_retry_timers(&mut self, keep: Option<WorkloadRetryKind>) {
        if keep != Some(WorkloadRetryKind::Rpc) {
            self.rpc_retry.reset();
        }
        if keep != Some(WorkloadRetryKind::Slot) {
            self.slot_retry.reset();
        }
        if keep != Some(WorkloadRetryKind::Draft) {
            self.draft_retry.reset();
        }
        if keep != Some(WorkloadRetryKind::Python) {
            self.python_retry.reset();
        }
        if keep != Some(WorkloadRetryKind::Container) {
            self.container_retry.reset();
            self.last_container_run_key = None;
        }
    }
}

type SnapshotCallback = Arc<dyn Fn(WorkerAgentSnapshot) + Send + Sync>;

pub struct WorkerAgent {
    config: Mutex<WorkerAgentConfig>,
    contribute_hardware: AtomicBool,
    phase: Mutex<WorkerPhase>,
    worker_error: Mutex<Option<String>>,
    worker_error_domain: Mutex<Option<WorkerErrorDomain>>,
    sync_progress_pct: Mutex<Option<f64>>,
    active_work_unit: Mutex<WorkUnitSpec>,
    synced_bundle_version: Mutex<Option<String>>,
    synced_engine_bundle_version: Mutex<Option<String>>,
    workspace_root: PathBuf,
    model_cache: Arc<ModelCacheManager>,
    handles: tokio::sync::Mutex<ActiveWorkerHandles>,
    wake_notify: Arc<Notify>,
    snapshot_callback: Mutex<Option<SnapshotCallback>>,
    endpoint_pool: Arc<CoordinatorEndpointPool>,
    connection_health: Mutex<WorkerConnectionHealth>,
    last_rediscovery_attempt: Mutex<Option<Instant>>,
    async_venv_probe: Arc<AsyncVenvProbe>,
    last_rtt_ms: Mutex<Option<f64>>,
    sync_tx: watch::Sender<ArtifactSyncRequest>,
    sync_rx: Mutex<Option<watch::Receiver<ArtifactSyncRequest>>>,
    heartbeat_http_client: reqwest::Client,
    http_client: reqwest::Client,
    download_client: reqwest::Client,
    container_launcher: Mutex<Arc<dyn ContainerProcessLauncher>>,
    container_drain_hooks: Mutex<Arc<dyn InferenceDrainHooks>>,
}

impl WorkerAgent {
    pub fn new(config: WorkerAgentConfig, wake_notify: Arc<Notify>) -> Self {
        let drives = profiler::probe_fixed_storage_drives(true);
        let workspace_root = select_worker_workspace_root(&drives, 25, &config.state_dir);
        let free_bytes = drives
            .iter()
            .find(|d| workspace_root.to_string_lossy().starts_with(&d.drive_root))
            .map(|d| d.free_bytes)
            .unwrap_or(0);
        Self::new_with_workspace(config, workspace_root, free_bytes, wake_notify)
    }

    pub fn new_with_workspace(
        config: WorkerAgentConfig,
        workspace_root: PathBuf,
        free_bytes: u64,
        wake_notify: Arc<Notify>,
    ) -> Self {
        let cap_bytes = ModelCacheManager::compute_effective_cap_bytes(
            config.model_cache_cap_gb,
            free_bytes,
        );
        let model_cache = Arc::new(ModelCacheManager::new(
            workspace_root.join("model-cache"),
            cap_bytes,
        ));
        let contribute = config.contribute_hardware;
        let endpoint_pool = Arc::new(CoordinatorEndpointPool::new(
            config.coordinator_url.clone(),
            config.backup_coordinator_urls.clone(),
        ));
        let (sync_tx, sync_rx) = watch::channel(ArtifactSyncRequest::default());
        // Dedicated 5s timeout keep-alive client strictly for heartbeats (tcp_nodelay=true).
        let heartbeat_http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(2000))
            .timeout(Duration::from_secs(
                crate::cluster::models::DEFAULT_HEARTBEAT_TIMEOUT_SEC,
            ))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .pool_idle_timeout(Duration::from_secs(60))
            .pool_max_idle_per_host(2)
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(10))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        // Streaming GGUF downloads (10-40GB) must not hit a 10s total request timeout.
        let download_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        let initial_coord_url = endpoint_pool.current();
        let initial_known_eps = endpoint_pool.all_endpoints();
        let initial_conn_state = if initial_coord_url.trim().is_empty() {
            PeerConnectionState::Unpaired
        } else {
            PeerConnectionState::Connecting
        };
        let node_id_for_drain = config.node_id.clone();
        Self {
            config: Mutex::new(config),
            contribute_hardware: AtomicBool::new(contribute),
            phase: Mutex::new(WorkerPhase::Idle),
            worker_error: Mutex::new(None),
            worker_error_domain: Mutex::new(None),
            sync_progress_pct: Mutex::new(None),
            active_work_unit: Mutex::new(WorkUnitSpec::Standby),
            synced_bundle_version: Mutex::new(None),
            synced_engine_bundle_version: Mutex::new(None),
            workspace_root,
            model_cache,
            handles: tokio::sync::Mutex::new(ActiveWorkerHandles::default()),
            wake_notify,
            snapshot_callback: Mutex::new(None),
            endpoint_pool,
            connection_health: Mutex::new(WorkerConnectionHealth {
                connection_state: initial_conn_state,
                error_kind: ConnectionErrorKind::None,
                active_coordinator_url: initial_coord_url,
                known_coordinator_endpoints: initial_known_eps,
                consecutive_failures: 0,
                last_ack_utc: None,
                last_lease_expires_utc: None,
                last_rtt_ms: None,
                last_error: None,
                last_self_heal_action: None,
            }),
            last_rediscovery_attempt: Mutex::new(None),
            async_venv_probe: Arc::new(AsyncVenvProbe::new()),
            last_rtt_ms: Mutex::new(None),
            sync_tx,
            sync_rx: Mutex::new(Some(sync_rx)),
            heartbeat_http_client,
            http_client,
            download_client,
            container_launcher: Mutex::new(Arc::new(LiveContainerProcessLauncher)),
            container_drain_hooks: Mutex::new(Arc::new(LiveInferenceDrainHooks::new(
                node_id_for_drain,
                None,
            ))),
        }
    }

    pub fn set_container_hooks(
        &self,
        launcher: Arc<dyn ContainerProcessLauncher>,
        drain_hooks: Arc<dyn InferenceDrainHooks>,
    ) {
        *self
            .container_launcher
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = launcher;
        *self
            .container_drain_hooks
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = drain_hooks;
    }

    /// Immediately drains all active inference workloads on this worker (both worker-managed
    /// `SlotWorker`/`RpcBackbone`/`DraftHelper` guards AND local `ollama`/`llama-server`/`rpc-server`
    /// daemons) so GPU VRAM is clean before containerized training preflight starts.
    pub async fn drain_inference_now(&self) -> InferenceDrainResult {
        self.set_phase(WorkerPhase::Draining, None);
        self.stop_active_workload().await;
        let hooks = Arc::clone(
            &self
                .container_drain_hooks
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        let res = hooks.drain_local().await;
        if res.ok {
            self.set_phase(WorkerPhase::Ready, None);
        } else {
            self.set_phase(
                WorkerPhase::Error,
                Some(
                    res.error
                        .clone()
                        .unwrap_or_else(|| "Local inference drain failed".to_string()),
                ),
            );
        }
        res
    }

    /// Notifies this worker that training has finished so it can wake and resume inference leases.
    pub async fn restore_inference_now(&self) {
        let cur = self
            .active_work_unit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if matches!(cur, WorkUnitSpec::ContainerTrainWorker { .. }) {
            self.stop_active_workload().await;
        }
        self.set_phase(WorkerPhase::Ready, None);
        self.wake_notify.notify_one();
    }

    pub fn control_handle(self: &Arc<Self>) -> WorkerControlHandle {
        WorkerControlHandle {
            agent: Arc::clone(self),
        }
    }

    pub fn retarget_coordinator(&self, coordinator_url: String, auth_token: String) {
        let backups = self
            .config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backup_coordinator_urls
            .clone();
        self.retarget_coordinator_endpoints(coordinator_url, backups, auth_token, None);
    }

    pub fn retarget_coordinator_endpoints(
        &self,
        primary_url: String,
        backup_urls: Vec<String>,
        auth_token: String,
        transport_mode: Option<ClusterTransportMode>,
    ) {
        {
            let mut cfg = self.config.lock().unwrap_or_else(|e| e.into_inner());
            cfg.coordinator_url = primary_url.clone();
            cfg.backup_coordinator_urls = backup_urls.clone();
            if !auth_token.trim().is_empty() {
                cfg.auth_token = auth_token;
            }
            if let Some(mode) = transport_mode {
                cfg.transport_mode = mode;
            }
        }
        self.endpoint_pool.retarget(primary_url, backup_urls);
        {
            let mut ch = self
                .connection_health
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            ch.active_coordinator_url = self.endpoint_pool.current();
            ch.known_coordinator_endpoints = self.endpoint_pool.all_endpoints();
            ch.consecutive_failures = 0;
            ch.error_kind = ConnectionErrorKind::None;
            ch.last_error = None;
            ch.connection_state = if ch.active_coordinator_url.trim().is_empty() {
                PeerConnectionState::Unpaired
            } else {
                PeerConnectionState::Connecting
            };
        }
        *self
            .last_rediscovery_attempt
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        self.wake_notify.notify_one();
    }

    pub fn set_transport_mode(&self, mode: ClusterTransportMode) {
        self.config.lock().unwrap_or_else(|e| e.into_inner()).transport_mode = mode;
        self.endpoint_pool.refresh_rankings();
        self.wake_notify.notify_one();
    }

    pub fn refresh_network(&self) {
        self.endpoint_pool.refresh_rankings();
        {
            let mut ch = self
                .connection_health
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            ch.active_coordinator_url = self.endpoint_pool.current();
            ch.known_coordinator_endpoints = self.endpoint_pool.all_endpoints();
        }
        *self
            .last_rediscovery_attempt
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        self.wake_notify.notify_one();
    }

    pub fn connection_health_snapshot(&self) -> WorkerConnectionHealth {
        let mut snap = self
            .connection_health
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        snap.active_coordinator_url = self.endpoint_pool.current();
        snap.known_coordinator_endpoints = self.endpoint_pool.all_endpoints();
        snap
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn model_cache(&self) -> &Arc<ModelCacheManager> {
        &self.model_cache
    }

    pub fn wake_notify(&self) -> Arc<Notify> {
        Arc::clone(&self.wake_notify)
    }

    pub fn set_snapshot_callback(&self, cb: Arc<dyn Fn(WorkerAgentSnapshot) + Send + Sync>) {
        *self.snapshot_callback.lock().unwrap_or_else(|e| e.into_inner()) = Some(cb);
        self.emit_snapshot();
    }

    fn emit_snapshot(&self) {
        let cb_opt = self
            .snapshot_callback
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(cb) = cb_opt {
            cb(self.snapshot());
        }
    }

    pub fn set_contribute_hardware(&self, contribute: bool) {
        self.contribute_hardware.store(contribute, Ordering::SeqCst);
        self.config.lock().unwrap_or_else(|e| e.into_inner()).contribute_hardware = contribute;
        self.wake_notify.notify_one();
    }

    pub fn set_phase(&self, phase: WorkerPhase, error: Option<String>) {
        self.set_phase_with_domain(phase, error, None);
    }

    pub fn set_phase_with_domain(
        &self,
        phase: WorkerPhase,
        error: Option<String>,
        domain: Option<WorkerErrorDomain>,
    ) {
        *self.phase.lock().unwrap_or_else(|e| e.into_inner()) = phase;
        let next_domain = if error.is_some() { domain } else { None };
        *self.worker_error.lock().unwrap_or_else(|e| e.into_inner()) = error;
        *self
            .worker_error_domain
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = next_domain;
        self.emit_snapshot();
    }

    fn set_phase_if_changed(&self, phase: WorkerPhase, error: Option<String>) {
        let changed = {
            let mut p = self.phase.lock().unwrap_or_else(|e| e.into_inner());
            let mut e = self.worker_error.lock().unwrap_or_else(|e| e.into_inner());
            if *p == phase && *e == error {
                false
            } else {
                *p = phase;
                if error.is_none() {
                    *self
                        .worker_error_domain
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = None;
                }
                *e = error;
                true
            }
        };
        if changed {
            self.emit_snapshot();
        }
    }

    pub fn invalidate_capability_probe_cache(&self) {
        self.async_venv_probe.invalidate();
        let mut cache = venv_probe_cache().lock().unwrap_or_else(|e| e.into_inner());
        cache.retain(|(ws, _, _), _| ws != &self.workspace_root);
    }

    fn configure_child_io_and_window(
        &self,
        cmd: &mut Command,
        log_file_name: &str,
        exe: &Path,
        args: &[String],
    ) -> Result<PathBuf, String> {
        cmd.stdin(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let logs_dir = self.workspace_root.join("logs");
        fs::create_dir_all(&logs_dir)
            .map_err(|e| format!("Failed creating logs dir '{}': {e}", logs_dir.display()))?;
        let log_path = logs_dir.join(log_file_name);
        let mut log_file = fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&log_path)
            .or_else(|_| {
                fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&log_path)
            })
            .map_err(|e| format!("Failed opening log file '{}': {e}", log_path.display()))?;
        let _ = writeln!(
            log_file,
            "[{}] Launching {} {}",
            Utc::now().to_rfc3339(),
            exe.display(),
            args.join(" ")
        );
        log_file
            .flush()
            .map_err(|e| format!("Failed flushing log file '{}': {e}", log_path.display()))?;
        let _ = log_file.sync_data();
        match log_file.try_clone() {
            Ok(stderr_file) => {
                cmd.stdout(Stdio::from(log_file));
                cmd.stderr(Stdio::from(stderr_file));
            }
            Err(_) => {
                cmd.stdout(Stdio::from(log_file));
            }
        }
        Ok(log_path)
    }

    fn append_child_log_line(&self, log_file_name: &str, line: &str) {
        let logs_dir = self.workspace_root.join("logs");
        if fs::create_dir_all(&logs_dir).is_err() {
            return;
        }
        let log_path = logs_dir.join(log_file_name);
        if let Ok(mut f) = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
        {
            let _ = writeln!(f, "[{}] {}", Utc::now().to_rfc3339(), line);
            let _ = f.flush();
        }
    }

    fn set_sync_progress_pct(&self, pct: Option<f64>) {
        let changed = {
            let mut guard = self.sync_progress_pct.lock().unwrap_or_else(|e| e.into_inner());
            let prev = *guard;
            *guard = pct;
            prev != pct
        };
        if changed {
            self.emit_snapshot();
        }
    }

    fn list_all_cached_model_digests(&self) -> Vec<String> {
        // Only advertise digests whose cached directory is not an incomplete/partial GGUF download
        // (never advertise an aborted 1-of-5 multi-shard download as cached!).
        let mut digests: Vec<String> = self
            .model_cache
            .list_cached_digests()
            .into_iter()
            .filter(|d| {
                let dir = self.model_cache.digest_dir(d);
                let has_files = fs::read_dir(&dir)
                    .ok()
                    .is_some_and(|mut rd| rd.any(|e| e.ok().is_some_and(|x| x.path().is_file())));
                !has_files || stage_gguf_shards_for_worker(&dir).is_some()
            })
            .collect();
        let mut known_dirs: HashSet<PathBuf> = digests
            .iter()
            .map(|d| self.model_cache.digest_dir(d))
            .collect();
        if let Ok(entries) = fs::read_dir(self.model_cache.root_dir()) {
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_dir() || known_dirs.contains(&path) {
                    continue;
                }
                if let Some(gguf_path) = stage_gguf_shards_for_worker(&path) {
                    let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) else {
                        continue;
                    };
                    if dir_name.is_empty() {
                        continue;
                    }
                    let recovered_digest = normalize_recovered_digest(dir_name);
                    // Sum ALL split GGUF shards in the directory (not just shard 1).
                    let bytes: u64 = fs::read_dir(&path)
                        .ok()
                        .map(|rd| {
                            rd.flatten()
                                .filter_map(|e| {
                                    let p = e.path();
                                    let is_gguf = p
                                        .extension()
                                        .and_then(|ext| ext.to_str())
                                        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
                                    if p.is_file() && (is_gguf || p == gguf_path) {
                                        fs::metadata(&p).ok().map(|m| m.len())
                                    } else {
                                        None
                                    }
                                })
                                .sum()
                        })
                        .unwrap_or_else(|| fs::metadata(&gguf_path).map(|m| m.len()).unwrap_or(0));
                    let _ = self.model_cache.record_cached(
                        &recovered_digest,
                        &recovered_digest,
                        bytes,
                        Utc::now(),
                    );
                    known_dirs.insert(path);
                    if !digests.iter().any(|d| d == &recovered_digest) {
                        digests.push(recovered_digest);
                    }
                }
            }
        }
        digests.sort();
        digests.dedup();
        digests
    }

    pub fn snapshot(&self) -> WorkerRuntimeSnapshot {
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        // Non-blocking venv probe: returns cached readiness instantly and refreshes on spawn_blocking.
        let (training_venv_ready, unsloth_available) = self
            .async_venv_probe
            .get_or_trigger_refresh(self.workspace_root.clone(), cfg.bundle_source_dir.clone());
        let llama_ready = resolve_llama_server_exe(&self.workspace_root, &cfg.engine_dir).is_some();
        let rpc_ready = resolve_rpc_server_exe(&self.workspace_root, &cfg.engine_dir).is_some();
        WorkerRuntimeSnapshot {
            phase: *self.phase.lock().unwrap_or_else(|e| e.into_inner()),
            worker_error: self.worker_error.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            worker_error_domain: *self
                .worker_error_domain
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
            sync_progress_pct: *self.sync_progress_pct.lock().unwrap_or_else(|e| e.into_inner()),
            active_work_unit: self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            workspace_root: self.workspace_root.clone(),
            training_venv_ready,
            unsloth_available,
            llama_cpp_ready: llama_ready,
            rpc_server_ready: rpc_ready,
            synced_bundle_version: self.synced_bundle_version.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            synced_engine_bundle_version: self
                .synced_engine_bundle_version
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        }
    }

    pub fn build_capability(&self) -> ClusterNodeCapability {
        let current_endpoint = self.endpoint_pool.current();
        self.build_capability_for_endpoint(&current_endpoint)
    }

    pub fn build_capability_for_endpoint(&self, endpoint_url: &str) -> ClusterNodeCapability {
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let snap = self.snapshot();
        let mut cap = profiler::build_local_node_capability(
            &cfg.node_id,
            &cfg.host_name,
            &cfg.role,
            self.contribute_hardware.load(Ordering::SeqCst),
            cfg.transport_mode,
            cfg.preferred_nic_name.as_deref(),
            cfg.rpc_guard_port,
            cfg.slot_guard_port,
        );
        // Detect the exact local NIC matching `endpoint_url` rather than blindly
        // picking `mode_ifaces.first()`, preventing dual-homed Wi-Fi peers from misreporting as wired.
        let all_ifaces = lan_policy::get_local_cluster_interfaces(
            ClusterTransportMode::Auto,
            cfg.preferred_nic_name.as_deref(),
        );
        if let Some((route_wlc, route_ip, route_bw)) =
            resolve_capability_nic_for_endpoint(&all_ifaces, endpoint_url, cfg.transport_mode)
        {
            cap.link_class = route_wlc;
            cap.preferred_ip = route_ip;
            cap.estimated_bandwidth_mbps = route_bw;
        }
        cap.fastest_drive_path = self.workspace_root.to_string_lossy().to_string();
        cap.cached_model_digests = self.list_all_cached_model_digests();
        cap.available_draft_models = self.discover_local_draft_models();
        cap.training_venv_ready = snap.training_venv_ready;
        cap.unsloth_available = snap.unsloth_available;
        cap.llama_cpp_ready = snap.llama_cpp_ready;
        cap.rpc_server_ready = snap.rpc_server_ready;
        cap.worker_phase = snap.phase;
        cap.worker_error = snap.worker_error;
        cap.worker_error_domain = snap.worker_error_domain;
        cap.sync_progress_pct = snap.sync_progress_pct;
        cap.gpu_device_index = cfg.gpu_device_index;
        cap.device_slot_id = match cfg.gpu_device_index {
            Some(idx) => format!("{}:gpu{idx}", cfg.node_id),
            None => cfg.node_id.clone(),
        };
        if cap.supported_delta_formats.is_empty() {
            cap.supported_delta_formats = vec![
                "safetensors+zstd".to_string(),
                "safetensors".to_string(),
            ];
        }
        cap.last_heartbeat_utc = Utc::now();
        cap
    }

    /// Scans local model cache & draft directory for small (< 6 GB) GGUF draft models
    /// (any non-mmproj GGUF in `drafts/`, or small `*-0.5b/0.6b/0.8b/1b/1.5b/1.7b/2b/3b/4b/draft*` in `models/`).
    fn discover_local_draft_models(&self) -> Vec<crate::cluster::models::DraftModelDescriptor> {
        let mut out = Vec::new();
        let search_roots = [
            (self.workspace_root.join("drafts"), true),
            (self.workspace_root.join("models"), false),
        ];
        for (root, is_dedicated_drafts_dir) in search_roots {
            let Ok(entries) = fs::read_dir(&root) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_file() {
                    continue;
                }
                let fname = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string();
                let lower = fname.to_ascii_lowercase();
                if !lower.ends_with(".gguf") || lower.contains("mmproj") {
                    continue;
                }
                if !is_dedicated_drafts_dir {
                    let is_draft_name = lower.contains("draft")
                        || lower.contains("dflash")
                        || lower.contains("0.5b")
                        || lower.contains("0.6b")
                        || lower.contains("0.8b")
                        || lower.contains("1.5b")
                        || lower.contains("1.7b")
                        || lower.contains("1b")
                        || lower.contains("2b")
                        || lower.contains("3b")
                        || lower.contains("4b");
                    if !is_draft_name {
                        continue;
                    }
                }
                let Ok(meta) = fs::metadata(&p) else {
                    continue;
                };
                let size_mb = meta.len() / (1024 * 1024);
                if size_mb == 0 || size_mb > 6144 {
                    continue;
                }
                let family = if lower.contains("dflash") || lower.contains("glimmer") {
                    "muse".to_string()
                } else if lower.contains("qwen4") || lower.contains("qwen3.5") || lower.contains("qwen35") {
                    "qwen3.5".to_string()
                } else if lower.contains("qwen") {
                    "qwen".to_string()
                } else if lower.contains("mixtral") || lower.contains("mistral") {
                    "mistral".to_string()
                } else if lower.contains("deepseek") {
                    "deepseek".to_string()
                } else if lower.contains("gemma") {
                    "gemma".to_string()
                } else if lower.contains("glm") {
                    "glm".to_string()
                } else if lower.contains("gpt-oss") || lower.contains("gptoss") {
                    "gpt-oss".to_string()
                } else if lower.contains("llama") {
                    "llama".to_string()
                } else {
                    "universal_draft".to_string()
                };
                out.push(crate::cluster::models::DraftModelDescriptor {
                    tag: fname.trim_end_matches(".gguf").to_string(),
                    digest: String::new(),
                    path: p.to_string_lossy().to_string(),
                    family,
                    size_mb,
                });
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    async fn start_draft_helper_unit(
        &self,
        cfg: &WorkerAgentConfig,
        draft_model_path: &str,
        draft_port: u16,
        coordinator_ip: &str,
        kv_cache_type: &str,
        ctx_size: Option<u32>,
        ttl: Duration,
    ) -> bool {
        let coord_ip: IpAddr = match coordinator_ip.parse() {
            Ok(ip) => ip,
            Err(e) => {
                self.set_phase(
                    WorkerPhase::Error,
                    Some(format!("Invalid coordinator IP '{coordinator_ip}': {e}")),
                );
                return false;
            }
        };
        let Some(llama_exe) = resolve_llama_server_exe(&self.workspace_root, &cfg.engine_dir) else {
            self.handles.lock().await.draft_retry.record_failure(Instant::now());
            self.set_phase_if_changed(WorkerPhase::Ready, Some(LLAMA_MISSING_WAIT_MSG.to_string()));
            return false;
        };
        let model_path = PathBuf::from(draft_model_path);
        if !model_path.is_file() {
            self.handles.lock().await.draft_retry.record_failure(Instant::now());
            self.set_phase(
                WorkerPhase::Ready,
                Some(format!("Draft GGUF not found locally at '{draft_model_path}'")),
            );
            return false;
        }
        let local_draft_port = draft_port.saturating_add(4);
        let draft_geom = crate::strata::from_gguf_paths(
            "draft-helper",
            "",
            std::slice::from_ref(&model_path),
        )
        .unwrap_or_default();
        let draft_vram_mb = crate::cluster::profiler::probe_local_gpu_total_vram_mb().max(0) as u64;
        let (draft_ram_tot, draft_ram_free) = crate::cluster::profiler::probe_total_and_free_ram_mb();
        let draft_node = crate::strata::TopologyNode {
            node_id: "draft-worker".to_string(),
            host_name: "DRAFT".to_string(),
            lan_ip: "127.0.0.1".to_string(),
            is_local: true,
            is_online: true,
            gpus: if draft_vram_mb > 0 {
                vec![crate::cluster::models::GpuDeviceSpec {
                    index: 0,
                    name: "Worker GPU".to_string(),
                    vram_total_mb: draft_vram_mb,
                    vram_free_mb: draft_vram_mb,
                    mem_bw_gbps: 500.0,
                    compute_tflops_fp16: 60.0,
                    pcie_gen: 4,
                    pcie_lanes: 16,
                    bw_provenance: "estimated".to_string(),
                }]
            } else {
                Vec::new()
            },
            total_ram_mb: draft_ram_tot.max(8192),
            free_ram_mb: draft_ram_free.max(4096),
            ..Default::default()
        };
        let draft_policy = crate::strata::StrataSolvePolicy {
            strata_mode: crate::strata::StrataMode::Auto,
            slot_mode: crate::models::SlotAllocationMode::Manual,
            manual_slots: 1,
            kv_cache_type: crate::strata::resolve_concrete_kv_fallback(Some(kv_cache_type), None)
                .to_string(),
            context_mode: crate::models::ContextWindowMode::Manual,
            manual_context_tokens: Some(ctx_size.unwrap_or(32768).max(4096) as i32),
            os_is_windows: cfg!(windows),
            ..Default::default()
        };
        let draft_caps = crate::strata::probe_binary_caps(&llama_exe);
        let draft_plan = crate::strata::solve_topology_plan(
            &draft_geom,
            &crate::strata::ClusterTopology::solo(draft_node),
            &draft_policy,
            &draft_caps,
            None,
        );
        let llama_args = crate::strata::emit_llama_server_args(
            &draft_plan,
            "127.0.0.1",
            local_draft_port,
            &model_path.to_string_lossy(),
            None,
        );
        let mut cmd = Command::new(&llama_exe);
        cmd.args(&llama_args);
        for (k, v) in crate::strata::emit_llama_server_env(&draft_plan) {
            cmd.env(k, v);
        }
        if let Some(parent) = llama_exe.parent() {
            if parent.is_dir() {
                cmd.current_dir(parent);
            }
        }
        let _ = self.configure_child_io_and_window(&mut cmd, WORKER_SLOT_LOG_FILE, &llama_exe, &llama_args);
        let mut child = match ZeroZombieChildGuard::spawn(cmd) {
            Ok(c) => c,
            Err(e) => {
                self.handles.lock().await.draft_retry.record_failure(Instant::now());
                self.set_phase(
                    WorkerPhase::Error,
                    Some(format!("Failed spawning draft oflo-engine: {e}")),
                );
                return false;
            }
        };
        tokio::time::sleep(Duration::from_millis(350)).await;
        if !child.is_alive() {
            self.handles.lock().await.draft_retry.record_failure(Instant::now());
            let tail = read_log_tail(&self.workspace_root.join("logs").join(WORKER_SLOT_LOG_FILE), 8);
            self.set_phase(
                WorkerPhase::Error,
                Some(format!("Draft oflo-engine exited immediately: {tail}")),
            );
            return false;
        }
        // Wait briefly for draft oflo-engine /health so coordinator doesn't fire into an unloaded port.
        let health_client = reqwest::Client::builder()
            .timeout(Duration::from_millis(800))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let health_url = format!("http://127.0.0.1:{local_draft_port}/health");
        let load_deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < load_deadline {
            if !child.is_alive() {
                self.handles.lock().await.draft_retry.record_failure(Instant::now());
                let tail = read_log_tail(&self.workspace_root.join("logs").join(WORKER_SLOT_LOG_FILE), 8);
                self.set_phase(
                    WorkerPhase::Error,
                    Some(format!("Draft oflo-engine exited during load: {tail}")),
                );
                return false;
            }
            if let Ok(resp) = health_client.get(&health_url).send().await {
                if resp.status().is_success() {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(120)).await;
        }
        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), draft_port);
        let backend_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), local_draft_port);
        let active_ep = self.endpoint_pool.current();
        let all_eps = self.endpoint_pool.all_endpoints();
        let local_ifaces = lan_policy::get_local_cluster_interfaces(
            cfg.transport_mode,
            cfg.preferred_nic_name.as_deref(),
        );
        let (bind_link_class, allowed_coords) = resolve_guard_link_class_and_allowlist(
            coord_ip,
            &active_ep,
            &all_eps,
            &local_ifaces,
            cfg.transport_mode,
        );
        let effective_primary_coord = allowed_coords
            .first()
            .copied()
            .unwrap_or_else(|| lan_policy::normalize_ip(coord_ip));
        let sg = match start_slot_guard(SlotGuardConfig {
            bind_addr,
            backend_addr,
            coordinator_ip: effective_primary_coord,
            coordinator_ips: allowed_coords,
            auth_token: cfg.auth_token.clone(),
            coordinator_link_class: bind_link_class,
            lease_ttl: ttl,
        })
        .await
        {
            Ok(g) => g,
            Err(e) => {
                let mut c = child;
                c.terminate_now();
                self.handles.lock().await.draft_retry.record_failure(Instant::now());
                self.set_phase(
                    WorkerPhase::Error,
                    Some(format!("Failed starting draft slot_guard :{draft_port}: {e}")),
                );
                return false;
            }
        };
        sg.attach_child(child);
        {
            let mut h = self.handles.lock().await;
            h.slot_guard = Some(sg);
            h.draft_retry.reset();
        }
        self.set_phase(WorkerPhase::SlotServing, None);
        true
    }

    /// Stops every active GPU child / guard immediately (single-tenant VRAM release <= 2s).
    pub async fn stop_active_workload(&self) {
        {
            let mut h = self.handles.lock().await;
            if let Some(sg) = h.slot_guard.take() {
                sg.shutdown().await;
            }
            if let Some(rg) = h.rpc_guard.take() {
                rg.shutdown().await;
            }
            if let Some(mut c) = h.rpc_child.take() {
                c.terminate_now();
            }
            if let Some(mut p) = h.python_child.take() {
                p.terminate_now();
            }
            h.python_started_at = None;
            if let Some(mut c) = h.container_child.take() {
                c.terminate_now();
            }
            if let Some(cname) = h.container_name.take() {
                let launcher = Arc::clone(
                    &self
                        .container_launcher
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()),
                );
                launcher.cleanup_container(&cname);
            }
            if let Some(tok_file) = h.container_token_file.take() {
                let _ = fs::remove_file(tok_file);
            }
            h.container_started_at = None;
        }
        set_training_keep_awake(false);
        *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()) = WorkUnitSpec::Standby;
        self.emit_snapshot();
    }

    /// Renews deadman timers on any running `slot_guard` or `rpc_guard`.
    /// Returns `false` if an expected guard lease already expired or its child exited,
    /// signaling `apply_directive` to cleanly restart the active work unit.
    pub async fn renew_active_guards(&self, ttl: Duration) -> bool {
        let mut h = self.handles.lock().await;
        let mut ok = true;
        if let Some(ref sg) = h.slot_guard {
            if !sg.renew_lease(ttl) || !sg.is_child_alive() {
                ok = false;
            }
        }
        if let Some(ref rg) = h.rpc_guard {
            if rg.renew_lease(ttl).is_err() {
                ok = false;
            }
        }
        if let Some(ref mut rc) = h.rpc_child {
            if !rc.is_alive() {
                ok = false;
            }
        }
        ok
    }

    /// Checks whether the live Python worker child is still running.
    /// If it exited unexpectedly, captures the last 10 lines of `worker-train.log`,
    /// surfaces `WorkerPhase::Error`, clears `active_work_unit` to `Standby`, and arms a 15s retry backoff.
    async fn check_python_child_health(&self) -> bool {
        enum ExitOutcome {
            Alive,
            NotRunning,
            Crashed(String),
            ExitedCleanly,
        }

        let outcome = {
            let mut h = self.handles.lock().await;
            match h.python_child.as_mut() {
                Some(child) => {
                    if child.is_alive() {
                        ExitOutcome::Alive
                    } else {
                        h.python_child = None;
                        let elapsed = h
                            .python_started_at
                            .take()
                            .map(|t| t.elapsed())
                            .unwrap_or_default();
                        h.python_retry.record_failure(Instant::now());
                        let log_path = self.workspace_root.join("logs").join(WORKER_TRAIN_LOG_FILE);
                        let tail = read_log_tail(&log_path, 10);
                        if log_indicates_error(&tail)
                            || elapsed < Duration::from_secs(PYTHON_QUICK_CRASH_SEC)
                        {
                            let snippet = if tail.is_empty() {
                                format!("process exited after {:.1}s (no log output)", elapsed.as_secs_f64())
                            } else {
                                tail
                            };
                            ExitOutcome::Crashed(snippet)
                        } else {
                            ExitOutcome::ExitedCleanly
                        }
                    }
                }
                None => ExitOutcome::NotRunning,
            }
        };

        match outcome {
            ExitOutcome::Alive => true,
            ExitOutcome::NotRunning => false,
            ExitOutcome::Crashed(tail_snippet) => {
                *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()) = WorkUnitSpec::Standby;
                set_training_keep_awake(false);
                self.set_phase(
                    WorkerPhase::Error,
                    Some(format!("Worker exited: {tail_snippet}")),
                );
                false
            }
            ExitOutcome::ExitedCleanly => {
                *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()) = WorkUnitSpec::Standby;
                set_training_keep_awake(false);
                self.set_phase(WorkerPhase::Ready, None);
                false
            }
        }
    }

    /// Checks whether the active `ContainerTrainWorker` child is still alive.
    /// If it exited unexpectedly, captures the last 12 lines of `worker-container-train.log`
    /// and bubbles stderr/exit loudly into `WorkerPhase::Error` -> Coordinator `clusterErrors`.
    async fn check_container_child_health(&self) -> bool {
        enum ContainerExit {
            Alive,
            NotRunning,
            Crashed(String),
            ExitedCleanly,
        }

        let outcome = {
            let mut h = self.handles.lock().await;
            match h.container_child.as_mut() {
                Some(child) => {
                    if child.is_alive() {
                        ContainerExit::Alive
                    } else {
                        h.container_child = None;
                        if let Some(cname) = h.container_name.take() {
                            let launcher = Arc::clone(
                                &self
                                    .container_launcher
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner()),
                            );
                            launcher.cleanup_container(&cname);
                        }
                        if let Some(tok_file) = h.container_token_file.take() {
                            let _ = fs::remove_file(tok_file);
                        }
                        let elapsed = h
                            .container_started_at
                            .take()
                            .map(|t| t.elapsed())
                            .unwrap_or_default();
                        h.container_retry.record_failure(Instant::now());
                        let log_path = self
                            .workspace_root
                            .join("logs")
                            .join(WORKER_CONTAINER_TRAIN_LOG_FILE);
                        let tail = read_log_tail(&log_path, 12);
                        if log_indicates_error(&tail)
                            || elapsed < Duration::from_secs(PYTHON_QUICK_CRASH_SEC)
                        {
                            let snippet = if tail.is_empty() {
                                format!(
                                    "container worker exited after {:.1}s with no output",
                                    elapsed.as_secs_f64()
                                )
                            } else {
                                tail
                            };
                            ContainerExit::Crashed(snippet)
                        } else {
                            ContainerExit::ExitedCleanly
                        }
                    }
                }
                None => {
                    // Mock launcher in unit tests returns Ok(None) while keeping container_started_at set.
                    if h.container_started_at.is_some() {
                        ContainerExit::Alive
                    } else {
                        ContainerExit::NotRunning
                    }
                }
            }
        };

        match outcome {
            ContainerExit::Alive => true,
            ContainerExit::NotRunning => false,
            ContainerExit::Crashed(tail_snippet) => {
                *self
                    .active_work_unit
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = WorkUnitSpec::Standby;
                set_training_keep_awake(false);
                self.set_phase(
                    WorkerPhase::Error,
                    Some(format!("Container training worker crashed: {tail_snippet}")),
                );
                false
            }
            ContainerExit::ExitedCleanly => {
                *self
                    .active_work_unit
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = WorkUnitSpec::Standby;
                set_training_keep_awake(false);
                self.set_phase(WorkerPhase::Ready, None);
                false
            }
        }
    }

    fn phase_for_active_work_unit(work_unit: &WorkUnitSpec) -> WorkerPhase {
        match work_unit {
            WorkUnitSpec::Standby => WorkerPhase::Ready,
            WorkUnitSpec::RpcBackbone { .. } => WorkerPhase::RpcServing,
            WorkUnitSpec::SlotWorker { .. } | WorkUnitSpec::DraftHelper { .. } => {
                WorkerPhase::SlotServing
            }
            WorkUnitSpec::TrainShard { .. }
            | WorkUnitSpec::TrainPipelineStage { .. }
            | WorkUnitSpec::ContainerTrainWorker { .. } => WorkerPhase::Training,
            WorkUnitSpec::TrainEvalOffload { .. } => WorkerPhase::EvalOffload,
        }
    }

    /// Clears transient `OfflineSolo` / `Heartbeat unreachable` errors across ALL work-unit
    /// variants once a heartbeat succeeds, without interrupting healthy running workloads.
    fn clear_transient_reconnect_error(&self, active_work_unit: &WorkUnitSpec) {
        let should_clear = {
            let phase = *self.phase.lock().unwrap_or_else(|e| e.into_inner());
            let err = self
                .worker_error
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let is_transient_hb_err = err.as_deref().is_some_and(|e| {
                e.starts_with("Heartbeat unreachable")
                    || e.starts_with("Heartbeat HTTP ")
                    || e.starts_with("Invalid directive JSON")
            });
            phase == WorkerPhase::OfflineSolo || is_transient_hb_err
        };
        if should_clear {
            self.set_phase(Self::phase_for_active_work_unit(active_work_unit), None);
        }
    }

    /// Single-tenant WorkUnitSpec FSM transition: tears down any prior workload before starting
    /// the newly assigned workload so dual-workload VRAM collisions are impossible, while
    /// keeping warm Python training sessions alive across DiLoCo round transitions.
    pub async fn apply_directive(&self, directive: &HeartbeatDirective) {
        if !self.contribute_hardware.load(Ordering::SeqCst) {
            self.stop_active_workload().await;
            self.set_phase(WorkerPhase::Idle, None);
            return;
        }

        let effective_link = directive
            .effective_link_class
            .unwrap_or(WireLinkClass::EthernetDirect);
        let ttl = Duration::from_secs(resolve_lease_ttl_for_link(
            effective_link,
            Some(directive.lease_ttl_sec),
            DEFAULT_LEASE_TTL_SEC,
        ));
        let mut current = self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()).clone();

        if matches!(current, WorkUnitSpec::ContainerTrainWorker { .. }) {
            let cont_alive = self.check_container_child_health().await;
            current = self
                .active_work_unit
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if cont_alive && current == directive.work_unit {
                self.clear_transient_reconnect_error(&directive.work_unit);
                return;
            }
        }

        if matches!(
            current,
            WorkUnitSpec::TrainShard { .. }
                | WorkUnitSpec::TrainPipelineStage { .. }
                | WorkUnitSpec::TrainEvalOffload { .. }
        ) {
            let py_alive = self.check_python_child_health().await;
            current = self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if py_alive
                && (current == directive.work_unit
                    || is_same_warm_training_session(&current, &directive.work_unit))
            {
                if current != directive.work_unit {
                    *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()) =
                        directive.work_unit.clone();
                    self.emit_snapshot();
                }
                self.clear_transient_reconnect_error(&directive.work_unit);
                return;
            }
        }

        let same_rpc_endpoint = matches!(
            (&current, &directive.work_unit),
            (
                WorkUnitSpec::RpcBackbone {
                    rpc_guard_port: gp1,
                    rpc_backend_port: bp1,
                    ..
                },
                WorkUnitSpec::RpcBackbone {
                    rpc_guard_port: gp2,
                    rpc_backend_port: bp2,
                    ..
                }
            ) if gp1 == gp2 && bp1 == bp2
        );
        if current == directive.work_unit || same_rpc_endpoint {
            if same_rpc_endpoint && current != directive.work_unit {
                *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()) =
                    directive.work_unit.clone();
            }
            let guards_healthy = self.renew_active_guards(ttl).await;
            let needs_guard_restart = !guards_healthy
                && matches!(
                    current,
                    WorkUnitSpec::RpcBackbone { .. }
                        | WorkUnitSpec::SlotWorker { .. }
                        | WorkUnitSpec::DraftHelper { .. }
                );
            if !needs_guard_restart {
                self.clear_transient_reconnect_error(&directive.work_unit);
                if matches!(directive.work_unit, WorkUnitSpec::Standby) {
                    let cur_phase = *self.phase.lock().unwrap_or_else(|e| e.into_inner());
                    let cur_err = self
                        .worker_error
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    let cur_domain = *self
                        .worker_error_domain
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let has_bundle = self
                        .synced_bundle_version
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_some();
                    let has_engine_bundle = self
                        .synced_engine_bundle_version
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_some();
                    let is_calm_wait_msg = matches!(
                        cur_err.as_deref(),
                        Some(RPC_MISSING_WAIT_MSG) | Some(LLAMA_MISSING_WAIT_MSG)
                    );
                    if matches!(
                        cur_phase,
                        WorkerPhase::Idle | WorkerPhase::Probing | WorkerPhase::OfflineSolo
                    ) || (cur_phase == WorkerPhase::SyncingScripts
                        && (has_bundle || has_engine_bundle))
                        || (cur_phase == WorkerPhase::Ready && is_calm_wait_msg)
                        || (cur_phase == WorkerPhase::Error
                            && cur_domain == Some(WorkerErrorDomain::Training))
                    {
                        self.set_phase(WorkerPhase::Ready, None);
                    }
                }
                return;
            }
        }

        let target_retry_kind = match &directive.work_unit {
            WorkUnitSpec::RpcBackbone { .. } => Some(WorkloadRetryKind::Rpc),
            WorkUnitSpec::SlotWorker { .. } => Some(WorkloadRetryKind::Slot),
            WorkUnitSpec::DraftHelper { .. } => Some(WorkloadRetryKind::Draft),
            WorkUnitSpec::TrainShard { .. }
            | WorkUnitSpec::TrainPipelineStage { .. }
            | WorkUnitSpec::TrainEvalOffload { .. } => Some(WorkloadRetryKind::Python),
            WorkUnitSpec::ContainerTrainWorker { .. } => Some(WorkloadRetryKind::Container),
            WorkUnitSpec::Standby => None,
        };
        {
            let mut h = self.handles.lock().await;
            h.clear_other_retry_timers(target_retry_kind);
            if let WorkUnitSpec::ContainerTrainWorker {
                ref run_id,
                restart_epoch,
                ..
            } = directive.work_unit
            {
                let incoming_key = (run_id.clone(), restart_epoch);
                if h.last_container_run_key.as_ref() != Some(&incoming_key) {
                    // New run_id or coordinator-incremented restart_epoch bypasses local crash backoff
                    // so paired workers rejoin immediately when the coordinator crash-restarts!
                    h.container_retry.reset();
                    h.last_container_run_key = Some(incoming_key);
                }
            }
            if let Some(kind) = target_retry_kind {
                if h.retry_timer_mut(kind).is_throttled(Instant::now()) {
                    return;
                }
            }
        }

        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();

        if !matches!(current, WorkUnitSpec::Standby) {
            self.set_phase(WorkerPhase::Draining, None);
        }
        self.stop_active_workload().await;

        let next = directive.work_unit.clone();
        let started = match &next {
            WorkUnitSpec::Standby => {
                self.set_phase(WorkerPhase::Ready, None);
                true
            }
            WorkUnitSpec::RpcBackbone {
                rpc_guard_port,
                rpc_backend_port,
                coordinator_ip,
                ..
            } => {
                self.start_rpc_backbone_unit(
                    &cfg,
                    *rpc_guard_port,
                    *rpc_backend_port,
                    coordinator_ip,
                    ttl,
                )
                .await
            }
            WorkUnitSpec::SlotWorker {
                model_tag,
                model_digest,
                slot_guard_port,
                local_llama_port,
                parallel_slots,
                ctx_size,
                gpu_layers,
                coordinator_ip,
                kv_cache_type,
                ..
            } => {
                self.start_slot_worker_unit(
                    &cfg,
                    model_tag,
                    model_digest,
                    *slot_guard_port,
                    *local_llama_port,
                    *parallel_slots,
                    *ctx_size,
                    *gpu_layers,
                    coordinator_ip,
                    kv_cache_type,
                    ttl,
                )
                .await
            }
            WorkUnitSpec::DraftHelper {
                draft_model_path,
                draft_port,
                coordinator_ip,
                kv_cache_type,
                ctx_size,
                ..
            } => {
                self.start_draft_helper_unit(
                    &cfg,
                    draft_model_path,
                    *draft_port,
                    coordinator_ip,
                    kv_cache_type,
                    *ctx_size,
                    ttl,
                )
                .await
            }
            WorkUnitSpec::TrainShard { .. }
            | WorkUnitSpec::TrainPipelineStage { .. }
            | WorkUnitSpec::TrainEvalOffload { .. } => {
                self.start_python_worker_unit(&cfg, &next).await
            }
            WorkUnitSpec::ContainerTrainWorker {
                run_id,
                coordinator_host,
                coordinator_backup_hosts,
                control_port,
                tensor_port,
                expected_nodes,
                model_id,
                workload,
                trainer_backend,
                parallelism_mode,
                cluster_token,
                image_tag,
                runtime_mode,
                advertise_ip,
                drain_inference_before_launch,
                continuous,
                steps_per_round,
                max_rounds,
                max_consecutive_restarts,
                restart_backoff_base_ms,
                restart_backoff_max_ms,
                rollback_eval_tolerance,
                restart_epoch,
            } => {
                let mut strata_policy = crate::strata::StrataTrainingPolicy::default();
                let drives = crate::cluster::profiler::probe_fixed_storage_drives(true);
                strata_policy.strata_nvme_cache_dir =
                    crate::strata::resolve_fastest_strata_train_cache_dir(
                        &drives,
                        "",
                        &self.workspace_root,
                    )
                    .to_string_lossy()
                    .into_owned();
                let loop_config = ContainerTrainLaunchConfig {
                    continuous: *continuous,
                    steps_per_round: (*steps_per_round).max(1),
                    max_rounds: *max_rounds,
                    max_consecutive_restarts: (*max_consecutive_restarts).max(1),
                    restart_backoff_base_ms: (*restart_backoff_base_ms).max(50),
                    restart_backoff_max_ms: (*restart_backoff_max_ms)
                        .max((*restart_backoff_base_ms).max(50)),
                    rollback_eval_tolerance: *rollback_eval_tolerance,
                    eval_every_rounds: 1,
                    resume_path: None,
                    pause_file: None,
                    stop_file: None,
                    schedule_start: None,
                    schedule_end: None,
                    strata: strata_policy,
                };
                self.start_container_worker_unit(
                    &cfg,
                    run_id,
                    coordinator_host,
                    coordinator_backup_hosts,
                    *control_port,
                    *tensor_port,
                    *expected_nodes,
                    model_id.as_deref(),
                    workload,
                    trainer_backend,
                    parallelism_mode,
                    cluster_token,
                    image_tag.as_deref(),
                    runtime_mode.as_deref(),
                    advertise_ip.as_deref(),
                    *drain_inference_before_launch,
                    loop_config,
                    *restart_epoch,
                )
                .await
            }
        };
        *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()) = if started {
            next
        } else {
            WorkUnitSpec::Standby
        };
        self.emit_snapshot();
    }

    async fn start_rpc_backbone_unit(
        &self, cfg: &WorkerAgentConfig, rpc_guard_port: u16, rpc_backend_port: u16,
        coordinator_ip: &str, ttl: Duration,
    ) -> bool {
        let coord_ip: IpAddr = match coordinator_ip.parse() {
            Ok(ip) => ip,
            Err(e) => { self.set_phase(WorkerPhase::Error, Some(format!("Invalid coordinator IP '{coordinator_ip}': {e}"))); return false; }
        };
        let Some(rpc_exe) = resolve_rpc_server_exe(&self.workspace_root, &cfg.engine_dir) else {
            self.handles.lock().await.rpc_retry.record_failure(Instant::now());
            self.set_phase_if_changed(
                WorkerPhase::Ready,
                Some(RPC_MISSING_WAIT_MSG.to_string()),
            );
            return false;
        };
        let rpc_cache_dir = self.workspace_root.join("rpc-cache");
        let _ = fs::create_dir_all(&rpc_cache_dir);
        let (phys_cores, _) = crate::cluster::profiler::probe_local_cpu_core_counts();
        let rpc_args = vec![
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            rpc_backend_port.to_string(),
            "--cache".to_string(),
            "-t".to_string(),
            phys_cores.max(1).to_string(),
        ];
        // Native `oflo-rpc` dynamically probes Blackwell GPU / CPU hardware (never hardcode `-d CUDA0`).
        let mut cmd = Command::new(&rpc_exe);
        cmd.args(&rpc_args)
            .env("OFLO_CACHE", &rpc_cache_dir)
            .env("OFLO_WDDM_ZERO_SPILL", "1");
        if let Some(parent) = rpc_exe.parent() {
            if !parent.as_os_str().is_empty() && parent.is_dir() {
                cmd.current_dir(parent);
                #[cfg(windows)]
                {
                    let mut extra_paths = vec![parent.to_path_buf()];
                    for sub in ["cuda_v13", "cuda_v12", "bin"] {
                        let sd = parent.join(sub);
                        if sd.is_dir() {
                            extra_paths.push(sd);
                        }
                    }
                    if let Ok(cur_path) = std::env::var("PATH") {
                        let joined = extra_paths
                            .iter()
                            .map(|p| p.to_string_lossy().into_owned())
                            .collect::<Vec<_>>()
                            .join(";");
                        cmd.env("PATH", format!("{joined};{cur_path}"));
                    }
                }
            }
        }
        let rpc_label = rpc_exe
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("oflo-rpc");
        let rpc_pid_path = cfg.state_dir.join("oflo-rpc.pid");
        // Self-healing pre-flight: reap stale PID file and clear any stale oflo-rpc/rpc-server
        // port squatter on rpc_backend_port before spawning.
        let _ = crate::resilience::cleanup_stale_pid_file(&rpc_pid_path);
        if let crate::resilience::PortRemediationOutcome::BlockedByExternal { port, blockers } =
            crate::resilience::remediate_port_squatter(
                rpc_backend_port,
                &["oflo-rpc"],
                Duration::from_millis(1500),
            )
        {
            let desc = blockers
                .iter()
                .map(|b| format!("{} (PID {})", b.image_name, b.pid))
                .collect::<Vec<_>>()
                .join(", ");
            self.handles.lock().await.rpc_retry.record_failure(Instant::now());
            self.set_phase_with_domain(
                WorkerPhase::Error,
                Some(format!(
                    "[OFLO_ERR_PORT_SQUATTER] Cannot spawn {rpc_label}: port {port} occupied by external process(es) [{desc}]. Hint: stop the conflicting process or change rpcBackendPort."
                )),
                Some(WorkerErrorDomain::Inference),
            );
            return false;
        }
        let _ = self.configure_child_io_and_window(&mut cmd, WORKER_RPC_LOG_FILE, &rpc_exe, &rpc_args);
        let mut child = match ZeroZombieChildGuard::spawn(cmd) {
            Ok(c) => {
                let pid = c.pid();
                if pid > 0 {
                    let _ = crate::resilience::write_pid_file(&rpc_pid_path, pid);
                }
                c
            }
            Err(e) => {
                self.handles.lock().await.rpc_retry.record_failure(Instant::now());
                self.set_phase_with_domain(
                    WorkerPhase::Error,
                    Some(format!(
                        "[OFLO_ERR_ENGINE_SPAWN_FAILED] Failed spawning {rpc_label}: {e}. Hint: verify {rpc_label} binary and runtime dependencies."
                    )),
                    Some(WorkerErrorDomain::Inference),
                );
                return false;
            }
        };
        // Real TCP readiness gate on 127.0.0.1:{rpc_backend_port} (up to 10s) so coordinator never
        // connects to an unready oflo-rpc worker and receives EOF / recv returned 0.
        let backend_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), rpc_backend_port);
        let ready_deadline = Instant::now() + Duration::from_secs(10);
        let mut tcp_ready = false;
        while Instant::now() < ready_deadline {
            if !child.is_alive() {
                let _ = fs::remove_file(&rpc_pid_path);
                self.handles.lock().await.rpc_retry.record_failure(Instant::now());
                self.set_phase_with_domain(
                    WorkerPhase::Error,
                    Some(format!(
                        "[OFLO_ERR_ENGINE_UNAVAILABLE] {rpc_label} exited immediately after launch (check worker-rpc.log)"
                    )),
                    Some(WorkerErrorDomain::Inference),
                );
                return false;
            }
            if tokio::time::timeout(
                Duration::from_millis(80),
                tokio::net::TcpStream::connect(backend_addr),
            )
            .await
            .is_ok_and(|r| r.is_ok())
            {
                tcp_ready = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        if !tcp_ready {
            child.terminate_now();
            let _ = fs::remove_file(&rpc_pid_path);
            self.handles.lock().await.rpc_retry.record_failure(Instant::now());
            self.set_phase_with_domain(
                WorkerPhase::Error,
                Some(format!(
                    "[OFLO_ERR_ENGINE_UNAVAILABLE] {rpc_label} did not start listening on 127.0.0.1:{rpc_backend_port} within 10s (check worker-rpc.log)"
                )),
                Some(WorkerErrorDomain::Inference),
            );
            return false;
        }

        // Allow ALL compatible multi-NIC coordinator IPs (resolving bind_link_class across
        // coord_ip + endpoint_pool + local wired NICs so dual-homed 169.254/16 + Wi-Fi never
        // falsely downgrades to LinkClass::Wifi and triggers PermissionDenied crash-relaunch churn).
        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), rpc_guard_port);
        let active_ep = self.endpoint_pool.current();
        let all_eps = self.endpoint_pool.all_endpoints();
        let local_ifaces = lan_policy::get_local_cluster_interfaces(
            cfg.transport_mode,
            cfg.preferred_nic_name.as_deref(),
        );
        let (bind_link_class, allowed_coord_ips) = resolve_guard_link_class_and_allowlist(
            coord_ip,
            &active_ep,
            &all_eps,
            &local_ifaces,
            cfg.transport_mode,
        );
        let effective_primary_coord = allowed_coord_ips
            .first()
            .copied()
            .unwrap_or_else(|| lan_policy::normalize_ip(coord_ip));
        let rg = match start_rpc_guard(RpcGuardConfig {
            listen_addr: bind_addr,
            backend_addr,
            coordinator_ip: effective_primary_coord,
            coordinator_ips: allowed_coord_ips,
            bind_link_class,
            lease_ttl: ttl,
            cluster_epoch: 1,
        }).await {
            Ok(g) => g,
            Err(e) => {
                let mut c = child; c.terminate_now();
                self.handles.lock().await.rpc_retry.record_failure(Instant::now());
                self.set_phase_with_domain(
                    WorkerPhase::Error,
                    Some(format!("Failed starting rpc_guard :{rpc_guard_port}: {e}")),
                    Some(WorkerErrorDomain::Network),
                );
                return false;
            }
        };
        {
            let mut h = self.handles.lock().await;
            h.rpc_child = Some(child);
            h.rpc_guard = Some(rg);
            h.rpc_retry.reset();
        }
        self.set_phase(WorkerPhase::RpcServing, None);
        // Immediately notify coordinator so it does not wait a full 3s heartbeat interval to see RpcServing!
        self.wake_notify.notify_one();
        true
    }

    #[allow(clippy::too_many_arguments)]
    async fn start_slot_worker_unit(
        &self, cfg: &WorkerAgentConfig, model_tag: &str, model_digest: &str, slot_guard_port: u16,
        local_llama_port: u16, parallel_slots: u32, ctx_size: u32, gpu_layers: i32,
        coordinator_ip: &str, kv_cache_type: &str, ttl: Duration,
    ) -> bool {
        let coord_ip: IpAddr = match coordinator_ip.parse() {
            Ok(ip) => ip,
            Err(e) => { self.set_phase(WorkerPhase::Error, Some(format!("Invalid coordinator IP '{coordinator_ip}': {e}"))); return false; }
        };
        let Some(llama_exe) = resolve_llama_server_exe(&self.workspace_root, &cfg.engine_dir) else {
            self.handles.lock().await.slot_retry.record_failure(Instant::now());
            self.set_phase_if_changed(
                WorkerPhase::Ready,
                Some(LLAMA_MISSING_WAIT_MSG.to_string()),
            );
            return false;
        };
        let model_dir = self.model_cache.digest_dir(model_digest);
        let local_gguf_fallback = || -> Option<PathBuf> {
            let store = crate::config::OfloConfigStore::new(cfg.state_dir.clone(), None);
            let local_cfg = store.load();
            if !model_tag.trim().is_empty()
                && local_cfg.active_model.tag.eq_ignore_ascii_case(model_tag.trim())
            {
                if let Some(first) = local_cfg
                    .active_model
                    .gguf_paths
                    .iter()
                    .map(PathBuf::from)
                    .find(|p| p.is_file())
                {
                    return Some(first);
                }
            }
            None
        };
        let Some(model_path) = stage_gguf_shards_for_worker(&model_dir).or_else(local_gguf_fallback) else {
            self.set_phase(WorkerPhase::SyncingModel, Some(format!("Waiting for cached GGUF for digest '{model_digest}'")));
            return false;
        };
        let slot_geom = crate::strata::from_gguf_paths(
            model_digest,
            model_digest,
            std::slice::from_ref(&model_path),
        )
        .unwrap_or_default();
        let (slot_ram_tot, slot_ram_free) = crate::cluster::profiler::probe_total_and_free_ram_mb();
        let slot_drives = crate::cluster::profiler::probe_fixed_storage_drives(true);
        let probed_gpus = crate::cluster::profiler::probe_gpus();
        let (slot_phys_cores, logical_cpus) = crate::cluster::profiler::probe_local_cpu_core_counts();
        let slot_node = crate::strata::TopologyNode {
            node_id: "slot-worker".to_string(),
            host_name: std::env::var("COMPUTERNAME")
                .or_else(|_| std::env::var("HOSTNAME"))
                .unwrap_or_else(|_| "oflo-worker".to_string()),
            lan_ip: "127.0.0.1".to_string(),
            is_local: true,
            is_online: true,
            gpus: probed_gpus,
            total_ram_mb: slot_ram_tot.max(8192),
            free_ram_mb: slot_ram_free.max(4096),
            physical_cores: slot_phys_cores.max(1),
            logical_cores: logical_cpus.max(1),
            drives: slot_drives,
            ..Default::default()
        };
        let slot_policy = crate::strata::StrataSolvePolicy {
            strata_mode: crate::strata::StrataMode::Auto,
            slot_mode: crate::models::SlotAllocationMode::Manual,
            manual_slots: parallel_slots.clamp(1, 8) as i32,
            kv_cache_type: crate::strata::resolve_concrete_kv_fallback(Some(kv_cache_type), None)
                .to_string(),
            context_mode: crate::models::ContextWindowMode::Manual,
            manual_context_tokens: Some(ctx_size.max(2048) as i32),
            os_is_windows: cfg!(windows),
            ..Default::default()
        };
        let slot_caps = crate::strata::probe_binary_caps(&llama_exe);
        let mut slot_plan = crate::strata::solve_topology_plan(
            &slot_geom,
            &crate::strata::ClusterTopology::solo(slot_node),
            &slot_policy,
            &slot_caps,
            None,
        );
        if (0..99).contains(&gpu_layers)
            && matches!(slot_plan.offload, crate::strata::StrataOffloadDirective::FullGpu)
        {
            slot_plan.n_gpu_layers = gpu_layers;
        }
        let is_oflo_engine_bin = llama_exe
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("oflo-engine.exe") || n.eq_ignore_ascii_case("oflo-engine"));
        let llama_args = if is_oflo_engine_bin {
            vec![
                "--host".to_string(),
                "127.0.0.1".to_string(),
                "--port".to_string(),
                local_llama_port.to_string(),
                "--model".to_string(),
                model_path.to_string_lossy().into_owned(),
                "-c".to_string(),
                ctx_size.max(4096).to_string(),
                "-ub".to_string(),
                "2048".to_string(),
                "--vram-cache-frac".to_string(),
                "0.85".to_string(),
            ]
        } else {
            crate::strata::emit_llama_server_args(
                &slot_plan,
                "127.0.0.1",
                local_llama_port,
                &model_path.to_string_lossy(),
                None,
            )
        };
        let mut cmd = Command::new(&llama_exe);
        cmd.args(&llama_args);
        for (k, v) in crate::strata::emit_llama_server_env(&slot_plan) {
            cmd.env(k, v);
        }
        if let Some(parent) = llama_exe.parent() {
            if !parent.as_os_str().is_empty() && parent.is_dir() {
                cmd.current_dir(parent);
            }
        }
        let _ = self.configure_child_io_and_window(&mut cmd, WORKER_SLOT_LOG_FILE, &llama_exe, &llama_args);
        let mut child = match ZeroZombieChildGuard::spawn(cmd) {
            Ok(c) => c,
            Err(e) => {
                self.handles.lock().await.slot_retry.record_failure(Instant::now());
                self.set_phase(WorkerPhase::Error, Some(format!("Failed spawning worker oflo-engine: {e}")));
                return false;
            }
        };
        // Real HTTP /health readiness gate on local oflo-engine (up to 30s) before advertising SlotServing.
        let health_url = format!("http://127.0.0.1:{local_llama_port}/health");
        let slot_ready_deadline = Instant::now() + Duration::from_secs(30);
        let mut http_ready = false;
        while Instant::now() < slot_ready_deadline {
            if !child.is_alive() {
                self.handles.lock().await.slot_retry.record_failure(Instant::now());
                let tail = read_log_tail(&self.workspace_root.join("logs").join(WORKER_SLOT_LOG_FILE), 4);
                let msg = if tail.trim().is_empty() {
                    "Worker oflo-engine exited immediately after launch (check worker-slot.log)".to_string()
                } else {
                    format!("Worker oflo-engine exited immediately after launch: {tail}")
                };
                self.set_phase_with_domain(
                    WorkerPhase::Error,
                    Some(msg),
                    Some(WorkerErrorDomain::Inference),
                );
                return false;
            }
            if let Ok(resp) = self
                .heartbeat_http_client
                .get(&health_url)
                .timeout(Duration::from_millis(500))
                .send()
                .await
            {
                if resp.status().is_success() {
                    http_ready = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        if !http_ready {
            child.terminate_now();
            self.handles.lock().await.slot_retry.record_failure(Instant::now());
            let tail = read_log_tail(&self.workspace_root.join("logs").join(WORKER_SLOT_LOG_FILE), 4);
            let msg = if tail.trim().is_empty() {
                format!("Worker oflo-engine did not pass /health on :{local_llama_port} within 30s (check worker-slot.log)")
            } else {
                format!("Worker oflo-engine did not pass /health on :{local_llama_port} within 30s: {tail}")
            };
            self.set_phase_with_domain(
                WorkerPhase::Error,
                Some(msg),
                Some(WorkerErrorDomain::Inference),
            );
            return false;
        }

        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), slot_guard_port);
        let backend_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), local_llama_port);
        let active_ep = self.endpoint_pool.current();
        let all_eps = self.endpoint_pool.all_endpoints();
        let local_ifaces = lan_policy::get_local_cluster_interfaces(
            cfg.transport_mode,
            cfg.preferred_nic_name.as_deref(),
        );
        let (coord_link_class, allowed_coord_ips) = resolve_guard_link_class_and_allowlist(
            coord_ip,
            &active_ep,
            &all_eps,
            &local_ifaces,
            cfg.transport_mode,
        );
        let effective_primary_coord = allowed_coord_ips
            .first()
            .copied()
            .unwrap_or_else(|| lan_policy::normalize_ip(coord_ip));
        match start_slot_guard(SlotGuardConfig {
            bind_addr,
            backend_addr,
            coordinator_ip: effective_primary_coord,
            coordinator_ips: allowed_coord_ips,
            coordinator_link_class: coord_link_class,
            auth_token: cfg.auth_token.clone(),
            lease_ttl: ttl,
        }).await {
            Ok(sg) => {
                sg.attach_child(child);
                let mut h = self.handles.lock().await;
                h.slot_guard = Some(sg);
                h.slot_retry.reset();
                drop(h);
                self.set_phase(WorkerPhase::SlotServing, None);
                self.wake_notify.notify_one();
                true
            }
            Err(e) => {
                let mut c = child; c.terminate_now();
                self.handles.lock().await.slot_retry.record_failure(Instant::now());
                self.set_phase(WorkerPhase::Error, Some(format!("Failed starting slot_guard :{slot_guard_port}: {e}")));
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn start_container_worker_unit(
        &self,
        cfg: &WorkerAgentConfig,
        run_id: &str,
        coordinator_host: &str,
        coordinator_backup_hosts: &[String],
        control_port: u16,
        tensor_port: u16,
        expected_nodes: u32,
        model_id: Option<&str>,
        workload: &str,
        trainer_backend: &str,
        parallelism_mode: &str,
        cluster_token: &str,
        image_tag_override: Option<&str>,
        runtime_mode_override: Option<&str>,
        advertise_ip_override: Option<&str>,
        drain_inference_before_launch: bool,
        mut loop_config: ContainerTrainLaunchConfig,
        restart_epoch: u32,
    ) -> bool {
        // 1. Preflight Docker / native Python runtime BEFORE draining inference so missing
        //    training dependencies never kill a healthy RPC/inference worker!
        let hw = detect_local_hardware();
        let docker_probe = probe_docker_runtime(hw.primary_backend, true, false);
        let docker_available = docker_probe.docker_cli_found && docker_probe.daemon_reachable;
        let runtime_mode = runtime_mode_override
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            .map(ContainerRuntimeMode::parse_loose)
            .map(|m| match m {
                ContainerRuntimeMode::DockerHost
                    if !docker_available || !cfg!(target_os = "linux") =>
                {
                    docker_probe.recommended_mode
                }
                ContainerRuntimeMode::DockerNat if !docker_available => {
                    ContainerRuntimeMode::Native
                }
                other => other,
            })
            .unwrap_or(docker_probe.recommended_mode);
        let inferred_repo_root = cfg
            .bundle_source_dir
            .as_deref()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent());
        let resolved_native_py = resolve_native_python_exe(inferred_repo_root);
        if runtime_mode == ContainerRuntimeMode::Native && resolved_native_py.is_none() {
            let scripts_dir = cfg
                .bundle_source_dir
                .clone()
                .unwrap_or_else(|| self.workspace_root.join("training-scripts"));
            self.maybe_spawn_venv_bootstrap(&scripts_dir).await;
            self.set_phase_with_domain(
                WorkerPhase::ProvisioningVenv,
                Some("Auto-provisioning Python CUDA .venv (setup-venv.ps1)...".to_string()),
                Some(WorkerErrorDomain::Training),
            );
            return false;
        }

        // 2. Pre-launch local inference drain (runs only after runtime preflight succeeds!).
        if drain_inference_before_launch {
            self.set_phase(WorkerPhase::Draining, None);
            let hooks = Arc::clone(
                &self
                    .container_drain_hooks
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
            let drain_res = hooks.drain_local().await;
            if !drain_res.ok {
                let err_msg = format!(
                    "Worker pre-flight inference drain failed before container launch: {}",
                    drain_res.error.unwrap_or_else(|| "unknown error".to_string())
                );
                self.handles.lock().await.container_retry.record_failure(Instant::now());
                self.set_phase_with_domain(
                    WorkerPhase::Error,
                    Some(err_msg),
                    Some(WorkerErrorDomain::Training),
                );
                return false;
            }
        }

        // 3. Write private token env-file (never pass raw secret in CLI argv).
        let effective_token = if !cluster_token.trim().is_empty() {
            cluster_token.trim().to_string()
        } else {
            cfg.auth_token.trim().to_string()
        };
        let token_file = self.workspace_root.join(format!(
            "oflo-worker-train-{}.env",
            run_id
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
                .take(24)
                .collect::<String>()
        ));
        if let Err(e) = write_private_token_env_file(&token_file, &effective_token) {
            self.handles.lock().await.container_retry.record_failure(Instant::now());
            self.set_phase_with_domain(
                WorkerPhase::Error,
                Some(format!("Failed writing worker token env-file: {e}")),
                Some(WorkerErrorDomain::Training),
            );
            return false;
        }

        let advertise_ip = advertise_ip_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| {
                discover_ranked_physical_nics(cfg.transport_mode, cfg.preferred_nic_name.as_deref())
                    .into_iter()
                    .next()
                    .map(|n| n.ip)
            })
            .unwrap_or_else(|| "127.0.0.1".to_string());

        let hf_cache_dir = resolve_effective_hf_cache_dir(&self.workspace_root.join("hf-cache"));
        let output_dir = self.workspace_root.join("container-train-output");
        let _ = fs::create_dir_all(&hf_cache_dir);
        let _ = fs::create_dir_all(&output_dir);

        let format_ep = |raw: &str| -> String {
            let clean = raw.trim();
            if clean.contains(':') {
                clean.to_string()
            } else {
                format!("{clean}:{control_port}")
            }
        };
        let mut all_coord_eps = vec![format_ep(coordinator_host)];
        for b in coordinator_backup_hosts {
            let trimmed = b.trim();
            if !trimmed.is_empty() {
                let ep = format_ep(trimmed);
                if !all_coord_eps.contains(&ep) {
                    all_coord_eps.push(ep);
                }
            }
        }
        let coordinator_endpoint = all_coord_eps.join(",");

        if loop_config.continuous {
            if loop_config.resume_path.is_none() {
                loop_config.resume_path = Some(output_dir.join("checkpoints").join("latest"));
            }
            if loop_config.pause_file.is_none() {
                loop_config.pause_file = Some(cfg.state_dir.join("pause-for-query.json"));
            }
            if loop_config.stop_file.is_none() {
                loop_config.stop_file = Some(cfg.state_dir.join("stop-requested.flag"));
            }
        }
        let req = ContainerLaunchRequest {
            run_id: run_id.to_string(),
            role: ContainerLaunchRole::Worker,
            node_id: cfg.node_id.clone(),
            model_id: model_id.unwrap_or("").trim().to_string(),
            workload: workload.to_string(),
            trainer_backend: trainer_backend.to_string(),
            parallelism_mode: parallelism_mode.to_string(),
            expected_nodes: expected_nodes.max(2),
            require_cluster: true,
            allow_degraded: false,
            advertise_ip,
            coordinator_endpoint: Some(coordinator_endpoint),
            control_port,
            tensor_port,
            telemetry_port: DEFAULT_TELEMETRY_PORT,
            host_pid: std::process::id(),
            token_env_file: token_file.clone(),
            oflo_state_dir: cfg.state_dir.clone(),
            hf_cache_dir,
            output_dir,
            dataset_path: None,
            reward_plugin: None,
            steps: None,
            max_seq_len: None,
            diloco_sync_steps: None,
            hardware_backend: hw.primary_backend,
            runtime_mode,
            image_tag: image_tag_override
                .map(String::from)
                .unwrap_or_else(|| docker_probe.image_tag.clone()),
            training_cluster_src_dir: resolve_training_cluster_dir(inferred_repo_root),
            native_python_exe: resolved_native_py,
            loop_config,
        };
        let spec = build_container_launch_spec(&req);
        let log_path = self
            .workspace_root
            .join("logs")
            .join(WORKER_CONTAINER_TRAIN_LOG_FILE);

        let launcher = Arc::clone(
            &self
                .container_launcher
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        if let Some(ref cname) = spec.container_name {
            let l = Arc::clone(&launcher);
            let cn = cname.clone();
            let _ = tokio::task::spawn_blocking(move || l.cleanup_container(&cn)).await;
        }
        match launcher.launch(&spec, &log_path) {
            Ok(mut child_opt) => {
                if let Some(ref mut child) = child_opt {
                    // Brief startup check so immediate container/CLI crashes bubble loudly right away!
                    tokio::time::sleep(Duration::from_millis(150)).await;
                    if !child.is_alive() {
                        let tail = read_log_tail(&log_path, 12);
                        if let Some(ref cname) = spec.container_name {
                            launcher.cleanup_container(cname);
                        }
                        let _ = fs::remove_file(&token_file);
                        self.handles.lock().await.container_retry.record_failure(Instant::now());
                        let msg = if tail.is_empty() {
                            format!(
                                "Container training worker ({:?}) exited immediately after launch",
                                spec.runtime_mode
                            )
                        } else {
                            format!("Container training worker exited immediately: {tail}")
                        };
                        self.set_phase_with_domain(
                            WorkerPhase::Error,
                            Some(msg),
                            Some(WorkerErrorDomain::Training),
                        );
                        return false;
                    }
                }
                {
                    let mut h = self.handles.lock().await;
                    h.container_child = child_opt;
                    h.container_name = spec.container_name.clone();
                    h.container_token_file = Some(token_file);
                    h.container_started_at = Some(Instant::now());
                    h.container_retry.reset();
                    h.last_container_run_key = Some((run_id.to_string(), restart_epoch));
                }
                set_training_keep_awake(true);
                self.set_phase(WorkerPhase::Training, None);
                self.wake_notify.notify_one();
                true
            }
            Err(err) => {
                let _ = fs::remove_file(&token_file);
                self.handles.lock().await.container_retry.record_failure(Instant::now());
                self.set_phase_with_domain(
                    WorkerPhase::Error,
                    Some(format!("Failed launching container training worker: {err}")),
                    Some(WorkerErrorDomain::Training),
                );
                false
            }
        }
    }

    async fn start_python_worker_unit(
        &self, cfg: &WorkerAgentConfig, work_unit: &WorkUnitSpec,
    ) -> bool {
        let eval_offload_only = matches!(work_unit, WorkUnitSpec::TrainEvalOffload { .. });
        let is_pipeline = matches!(work_unit, WorkUnitSpec::TrainPipelineStage { .. });
        let scripts_dir = self.workspace_root.join("training");
        let runner_name = if is_pipeline {
            "pipeline_parallel_runner.py"
        } else {
            "cluster_worker_runner.py"
        };
        let runner = scripts_dir.join(runner_name);
        if !runner.is_file() {
            self.append_child_log_line(
                WORKER_TRAIN_LOG_FILE,
                &format!(
                    "Waiting for training-bundle script sync (missing '{}')",
                    runner.display()
                ),
            );
            self.set_phase(WorkerPhase::SyncingScripts, Some("Waiting for training-bundle script sync".to_string()));
            return false;
        }
        let (py_opt, _, _) = self.async_venv_probe.get_cached();
        let py_opt = match py_opt {
            Some(p) => Some(p),
            None => {
                let ws = self.workspace_root.clone();
                let bdir = cfg.bundle_source_dir.clone();
                tokio::task::spawn_blocking(move || {
                    probe_worker_venv_with_extras(&ws, bdir.as_deref()).0
                })
                .await
                .ok()
                .flatten()
            }
        };
        let python_exe = match py_opt {
            Some(p) => p,
            None => {
                self.maybe_spawn_venv_bootstrap(&scripts_dir).await;
                if eval_offload_only {
                    match crate::python_env::resolve_any_real_python() {
                        Some(real_py) => real_py,
                        None => {
                            self.set_phase_with_domain(
                                WorkerPhase::ProvisioningVenv,
                                Some("Python training venv not found; bootstrapping .venv".to_string()),
                                Some(WorkerErrorDomain::Training),
                            );
                            return false;
                        }
                    }
                } else {
                    self.append_child_log_line(
                        WORKER_TRAIN_LOG_FILE,
                        &format!("No CUDA-ready Python .venv found yet; provisioning .venv before launching {runner_name}"),
                    );
                    self.set_phase_with_domain(
                        WorkerPhase::ProvisioningVenv,
                        Some("Bootstrapping Python .venv (Inference & Tier-3 EvalOffload remain available)".to_string()),
                        Some(WorkerErrorDomain::Training),
                    );
                    return false;
                }
            }
        };

        let cli_args = build_python_worker_args(cfg, &self.workspace_root, work_unit);
        let mut cmd = Command::new(&python_exe);
        cmd.arg(&runner).args(&cli_args);
        cmd.env("PYTHONUNBUFFERED", "1");
        if !cfg.auth_token.trim().is_empty() {
            cmd.env("OFLO_CLUSTER_TOKEN", cfg.auth_token.trim());
        }
        // Pin per-GPU CUDA_VISIBLE_DEVICES on multi-PCIe hosts.
        let gpu_pin = match work_unit {
            WorkUnitSpec::TrainShard { gpu_device_index, .. } => *gpu_device_index,
            WorkUnitSpec::TrainPipelineStage { stage_plan, .. } => stage_plan.gpu_device_index,
            WorkUnitSpec::TrainEvalOffload { gpu_device_index, .. } => *gpu_device_index,
            _ => None,
        }
        .or(cfg.gpu_device_index);
        if let Some(idx) = gpu_pin {
            cmd.env("CUDA_VISIBLE_DEVICES", idx.to_string());
        }

        let mut full_args = Vec::with_capacity(cli_args.len() + 1);
        full_args.push(runner.to_string_lossy().into_owned());
        full_args.extend(cli_args.iter().cloned());
        if let Err(log_err) = self.configure_child_io_and_window(
            &mut cmd,
            WORKER_TRAIN_LOG_FILE,
            &python_exe,
            &full_args,
        ) {
            self.handles.lock().await.python_retry.record_failure(Instant::now());
            self.set_phase_with_domain(
                WorkerPhase::Error,
                Some(format!("Failed preparing worker-train.log: {log_err}")),
                Some(WorkerErrorDomain::Training),
            );
            return false;
        }

        match ZeroZombieChildGuard::spawn(cmd) {
            Ok(child) => {
                {
                    let mut h = self.handles.lock().await;
                    h.python_child = Some(child);
                    h.python_started_at = Some(Instant::now());
                    h.python_retry.reset();
                }
                set_training_keep_awake(true);
                self.set_phase(
                    if eval_offload_only {
                        WorkerPhase::EvalOffload
                    } else {
                        WorkerPhase::Training
                    },
                    None,
                );
                true
            }
            Err(e) => {
                self.append_child_log_line(
                    WORKER_TRAIN_LOG_FILE,
                    &format!("Spawn error launching {runner_name}: {e}"),
                );
                self.handles.lock().await.python_retry.record_failure(Instant::now());
                self.set_phase_with_domain(
                    WorkerPhase::Error,
                    Some(format!("Failed launching {runner_name}: {e}")),
                    Some(WorkerErrorDomain::Training),
                );
                false
            }
        }
    }

    async fn maybe_spawn_venv_bootstrap(&self, scripts_dir: &Path) {
        let mut h = self.handles.lock().await;
        if let Some(ref mut child) = h.venv_bootstrap_child {
            if child.is_alive() { return; }
        }
        let venv_dir = self.workspace_root.join(".venv");
        let mut setup_candidates: Vec<PathBuf> = vec![
            scripts_dir.join("setup-venv.ps1"),
            self.workspace_root.join("setup-venv.ps1"),
        ];
        if let Ok(exe) = std::env::current_exe() {
            let mut cur = exe.parent();
            for _ in 0..6 {
                if let Some(dir) = cur {
                    setup_candidates.push(dir.join("local-aide").join("training-staging").join("setup-venv.ps1"));
                    cur = dir.parent();
                } else {
                    break;
                }
            }
        }
        if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
            let hp = PathBuf::from(home);
            setup_candidates.push(hp.join("oflo").join("training").join("setup-venv.ps1"));
            setup_candidates.push(hp.join("local-aide").join("training-staging").join("setup-venv.ps1"));
            setup_candidates.push(hp.join("Offload").join("local-aide").join("training-staging").join("setup-venv.ps1"));
        }
        let setup_ps1 = setup_candidates.into_iter().find(|p| p.is_file());
        let mut cmd = if let Some(ps1) = setup_ps1 {
            let mut c = Command::new("powershell.exe");
            c.args([
                "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", &ps1.to_string_lossy(),
                "-VenvDir", &venv_dir.to_string_lossy(),
            ]);
            c
        } else if let Some(real_py) = crate::python_env::resolve_any_real_python() {
            let mut c = Command::new(real_py);
            c.args(["-m", "venv", &venv_dir.to_string_lossy()]);
            c
        } else {
            return;
        };
        if scripts_dir.is_dir() { cmd.current_dir(scripts_dir); }
        if let Ok(child) = ZeroZombieChildGuard::spawn(cmd) {
            h.venv_bootstrap_child = Some(child);
        }
    }

    pub async fn sync_training_bundle_if_needed(&self, desired_version: Option<&str>) {
        let Some(ver) = desired_version.map(str::trim).filter(|s| !s.is_empty()) else { return; };
        let runner_present = self.workspace_root.join("training").join("cluster_worker_runner.py").is_file();
        let already_synced = self
            .synced_bundle_version
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case(ver));
        if runner_present && already_synced {
            let cur_phase = *self.phase.lock().unwrap_or_else(|e| e.into_inner());
            let is_standby = matches!(
                *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
                WorkUnitSpec::Standby
            );
            if is_standby && cur_phase == WorkerPhase::SyncingScripts {
                self.set_phase(WorkerPhase::Ready, None);
            }
            return;
        }
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let base = cfg.coordinator_url.trim_end_matches('/');
        let mut req = self.http_client.get(format!("{base}/oflo/cluster/training-bundle/manifest"));
        if !cfg.auth_token.trim().is_empty() { req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim())); }
        let Ok(resp) = req.send().await else { return; };
        if !resp.status().is_success() { return; }
        let Ok(manifest) = resp.json::<TrainingBundleManifest>().await else { return; };
        if manifest.version_sha256.trim().is_empty() { return; }
        let is_standby = matches!(
            *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
            WorkUnitSpec::Standby
        );
        if is_standby {
            self.set_phase(WorkerPhase::SyncingScripts, None);
        }
        let sha8 = bundle_sha_short(&manifest.version_sha256);
        let dest_tar = self.workspace_root.join(format!("training-bundle-{sha8}.tar"));
        match download_file_resumable(
            &self.download_client, &format!("{base}/oflo/cluster/training-bundle/archive"),
            &cfg.auth_token, &dest_tar, &manifest.version_sha256, manifest.byte_length, |_, _| {},
        ).await {
            Ok(_) => {
                if let Err(e) = extract_ustar_archive(&dest_tar, &self.workspace_root.join("training")) {
                    self.set_phase(WorkerPhase::Error, Some(format!("Failed extracting bundle: {e}")));
                } else {
                    cleanup_old_bundle_archives(&self.workspace_root, "training-bundle", &dest_tar);
                    *self.synced_bundle_version.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(manifest.version_sha256.trim().to_string());
                    self.handles.lock().await.python_retry.reset();
                    let still_standby = matches!(
                        *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
                        WorkUnitSpec::Standby
                    );
                    if still_standby {
                        self.set_phase(WorkerPhase::Ready, None);
                    }
                }
            }
            Err(e) => self.set_phase(WorkerPhase::Error, Some(format!("Bundle sync failed: {e}"))),
        }
    }

    pub async fn sync_engine_bundle_if_needed(&self, desired_version: Option<&str>) {
        let Some(ver) = desired_version.map(str::trim).filter(|s| !s.is_empty()) else {
            return;
        };
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let rpc_present = resolve_rpc_server_exe(&self.workspace_root, &cfg.engine_dir).is_some();
        let already_synced = self
            .synced_engine_bundle_version
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_deref()
            == Some(ver);
        if rpc_present && already_synced {
            let cur_phase = *self.phase.lock().unwrap_or_else(|e| e.into_inner());
            let is_standby = matches!(
                *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
                WorkUnitSpec::Standby
            );
            if is_standby && cur_phase == WorkerPhase::SyncingScripts {
                self.set_phase(WorkerPhase::Ready, None);
            }
            return;
        }
        // Avoid overwriting locked running engine binaries on Windows while RPC/Slot is active.
        let active_is_engine_workload = matches!(
            *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
            WorkUnitSpec::RpcBackbone { .. } | WorkUnitSpec::SlotWorker { .. }
        );
        if rpc_present && active_is_engine_workload {
            return;
        }

        let base = cfg.coordinator_url.trim_end_matches('/');
        let mut req = self
            .http_client
            .get(format!("{base}/oflo/cluster/engine-bundle/manifest"));
        if !cfg.auth_token.trim().is_empty() {
            req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim()));
        }
        let Ok(resp) = req.send().await else {
            return;
        };
        if !resp.status().is_success() {
            return;
        }
        let Ok(manifest) = resp.json::<EngineBundleManifest>().await else {
            return;
        };
        if manifest.version_sha256.trim().is_empty() {
            return;
        }
        if already_synced && !manifest.has_rpc_server {
            return;
        }

        let is_standby = matches!(
            *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
            WorkUnitSpec::Standby
        );
        if is_standby {
            self.set_phase(WorkerPhase::SyncingScripts, None);
        }

        let sha8 = bundle_sha_short(&manifest.version_sha256);
        let dest_tar = self.workspace_root.join(format!("engine-bundle-{sha8}.tar"));
        let archive_url = format!("{base}/oflo/cluster/engine-bundle/archive");
        let download_res = download_file_resumable(
            &self.download_client,
            &archive_url,
            &cfg.auth_token,
            &dest_tar,
            &manifest.version_sha256,
            manifest.byte_length,
            |done, total| {
                if total > 0 {
                    let pct = ((done as f64 / total as f64) * 100.0).clamp(0.0, 100.0);
                    self.set_sync_progress_pct(Some((pct * 10.0).round() / 10.0));
                }
            },
        )
        .await;
        self.set_sync_progress_pct(None);

        match download_res {
            Ok(_) => {
                let engine_dest = self.workspace_root.join("engine");
                if extract_ustar_archive(&dest_tar, &engine_dest).is_ok() {
                    cleanup_old_bundle_archives(&self.workspace_root, "engine-bundle", &dest_tar);
                    *self
                        .synced_engine_bundle_version
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) =
                        Some(manifest.version_sha256.trim().to_string());
                    {
                        let mut h = self.handles.lock().await;
                        h.rpc_retry.reset();
                        h.slot_retry.reset();
                        h.draft_retry.reset();
                    }
                    self.invalidate_capability_probe_cache();
                    let still_standby = matches!(
                        *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
                        WorkUnitSpec::Standby
                    );
                    if still_standby {
                        self.set_phase(WorkerPhase::Ready, None);
                    } else {
                        self.emit_snapshot();
                    }
                    let newly_ready = !already_synced
                        || (!rpc_present
                            && resolve_rpc_server_exe(&self.workspace_root, &cfg.engine_dir)
                                .is_some());
                    if newly_ready {
                        self.wake_notify.notify_one();
                    }
                } else {
                    let still_standby = matches!(
                        *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
                        WorkUnitSpec::Standby
                    );
                    let cur_phase = *self.phase.lock().unwrap_or_else(|e| e.into_inner());
                    if still_standby && cur_phase == WorkerPhase::SyncingScripts {
                        self.set_phase(WorkerPhase::Ready, None);
                    }
                }
            }
            Err(_) => {
                // Skip calmly on 404 or transient network miss without entering Error or sticking in SyncingScripts.
                let still_standby = matches!(
                    *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
                    WorkUnitSpec::Standby
                );
                let cur_phase = *self.phase.lock().unwrap_or_else(|e| e.into_inner());
                if still_standby && cur_phase == WorkerPhase::SyncingScripts {
                    self.set_phase(WorkerPhase::Ready, None);
                }
            }
        }
    }

    pub async fn sync_model_if_needed(&self, desired_digest: Option<&str>) {
        let Some(digest) = desired_digest.filter(|s| !s.trim().is_empty()) else { return; };
        if self.list_all_cached_model_digests().iter().any(|d| d == digest) {
            self.model_cache.touch(digest, Utc::now());
            return;
        }
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let base = cfg.coordinator_url.trim_end_matches('/');
        let mut req = self.http_client.get(format!("{base}/oflo/cluster/models/{digest}/manifest"));
        if !cfg.auth_token.trim().is_empty() { req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim())); }
        let Ok(resp) = req.send().await else { return; };
        let Ok(manifest) = resp.json::<ModelManifest>().await else { return; };
        let is_standby = matches!(
            *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
            WorkUnitSpec::Standby
        );
        // Never attempt to pull a model larger than the worker's safe disk cache cap or live
        // workspace drive free space (e.g. a 465 GB multi-shard model onto a 100 GB drive):
        // skip cleanly in Ready state with zero partial downloads and zero disk-full errors.
        let cache_cap = self.model_cache.cap_bytes();
        if manifest.total_bytes > cache_cap {
            self.set_sync_progress_pct(None);
            if is_standby {
                self.set_phase(WorkerPhase::Ready, None);
            }
            return;
        }
        if manifest.total_bytes >= 64 * 1024 * 1024 {
            let drives = crate::cluster::profiler::probe_fixed_storage_drives(false);
            let ws_lower = self.workspace_root.to_string_lossy().to_ascii_lowercase();
            if let Some(drv) = drives.iter().find(|d| {
                !d.drive_root.is_empty() && ws_lower.starts_with(&d.drive_root.to_ascii_lowercase())
            }) {
                let need_bytes = manifest.total_bytes.saturating_add(8 * 1024 * 1024 * 1024);
                if drv.free_bytes < need_bytes {
                    self.set_sync_progress_pct(None);
                    if is_standby {
                        self.set_phase(WorkerPhase::Ready, None);
                    }
                    return;
                }
            }
        }
        if is_standby {
            self.set_phase(WorkerPhase::SyncingModel, None);
        }
        let target_dir = self.model_cache.digest_dir(&manifest.digest);
        let ollama_blob_dirs = cfg
            .ollama_blob_dirs_override
            .clone()
            .unwrap_or_else(default_local_ollama_blob_dirs);
        let mut acc_done = 0u64;
        for entry in &manifest.files {
            let dest = target_dir.join(entry.relative_path.replace('/', std::path::MAIN_SEPARATOR_STR));
            if try_stage_from_local_ollama_blobs(
                &ollama_blob_dirs,
                &entry.sha256,
                entry.byte_length,
                &dest,
            )
            .is_some()
            {
                acc_done += entry.byte_length;
                let total = manifest.total_bytes.max(1);
                let pct = ((acc_done as f64 / total as f64) * 100.0).clamp(0.0, 100.0);
                self.set_sync_progress_pct(Some((pct * 10.0).round() / 10.0));
                continue;
            }
            let url = format!("{base}/oflo/cluster/models/{}/files/{}", manifest.digest, entry.index);
            let total = manifest.total_bytes.max(1);
            let res = download_file_resumable(
                &self.download_client, &url, &cfg.auth_token, &dest, &entry.sha256, entry.byte_length,
                |done, _| {
                    let pct = (((acc_done + done) as f64 / total as f64) * 100.0).clamp(0.0, 100.0);
                    self.set_sync_progress_pct(Some((pct * 10.0).round() / 10.0));
                },
            ).await;
            match res {
                Ok(n) => acc_done += n,
                Err(e) => {
                    self.set_sync_progress_pct(None);
                    self.set_phase(WorkerPhase::Error, Some(format!("Model sync failed: {e}")));
                    return;
                }
            }
        }
        self.set_sync_progress_pct(None);
        let _ = self.model_cache.record_cached(&manifest.digest, &manifest.model_tag, manifest.total_bytes, Utc::now());
        if matches!(
            *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
            WorkUnitSpec::Standby
        ) {
            self.set_phase(WorkerPhase::Ready, None);
        }
    }

    pub async fn send_release_lease(&self, reason: &str) {
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let url = format!("{}/oflo/cluster/lease/release", cfg.coordinator_url.trim_end_matches('/'));
        let mut req = self.http_client.post(&url).json(&serde_json::json!({
            "nodeId": cfg.node_id,
            "reason": reason,
        }));
        if !cfg.auth_token.trim().is_empty() {
            req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim()));
        }
        let _ = req.send().await;
    }

    fn try_reload_paired_token_from_store(&self, state_dir: &Path, current_token: &str) -> Option<String> {
        let store = OfloConfigStore::new(state_dir, None);
        let fresh = store.load_secrets().paired_host_token.trim().to_string();
        if fresh.len() >= 24 && fresh != current_token.trim() {
            self.config
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .auth_token = fresh.clone();
            return Some(fresh);
        }
        None
    }

    /// Self-healing auto-rediscovery when all known Coordinator endpoints fail:
    /// scans active LAN/Ethernet NICs over UDP `:11437`, cryptographically verifies any responding
    /// Coordinator with our paired Bearer token against `GET /oflo/cluster/status`, merges all of
    /// its bound Ethernet/Wi-Fi endpoints, persists the healed IP, and returns true if recovered.
    async fn try_self_heal_rediscover_coordinator(&self, cfg: &WorkerAgentConfig) -> Option<String> {
        let existing_eps = self.endpoint_pool.all_endpoints();
        let all_loopback = !existing_eps.is_empty()
            && existing_eps
                .iter()
                .all(|u| parse_endpoint_ip(u).is_some_and(lan_policy::is_loopback));
        if all_loopback || cfg.auth_token.trim().is_empty() {
            return None;
        }
        {
            let mut last = self
                .last_rediscovery_attempt
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if last.is_some_and(|t| t.elapsed() < Duration::from_secs(SELF_HEAL_REDISCOVERY_INTERVAL_SEC)) {
                return None;
            }
            *last = Some(Instant::now());
        }

        let hint_ips: Vec<String> = existing_eps
            .iter()
            .filter_map(|u| parse_endpoint_ip(u).map(|ip| ip.to_string()))
            .collect();
        let disc = LanDiscoveryService::new(DISCOVERY_PORT);
        let found = disc
            .scan_once_for_mode_with_hints(
                Duration::from_millis(1200),
                cfg.transport_mode,
                cfg.preferred_nic_name.as_deref(),
                &hint_ips,
            )
            .await;

        let mut candidate_bases = Vec::new();
        for host in found {
            let port = host.cluster_port.unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT);
            let base = format!("http://{}:{port}", host.lan_ip.trim());
            if !candidate_bases.iter().any(|u: &String| u.eq_ignore_ascii_case(&base)) {
                candidate_bases.push(base);
            }
        }
        sort_coordinator_endpoints_fastest_first(&mut candidate_bases);

        for base in candidate_bases {
            let status_url = format!("{}/oflo/cluster/status", base.trim_end_matches('/'));
            let resp = self
                .heartbeat_http_client
                .get(&status_url)
                .timeout(Duration::from_millis(1800))
                .header("Authorization", format!("Bearer {}", cfg.auth_token.trim()))
                .send()
                .await;
            let Ok(r) = resp else { continue };
            if !r.status().is_success() {
                continue;
            }
            let body_json = r.json::<serde_json::Value>().await.ok();
            let mut discovered_urls = vec![base.clone()];
            if let Some(val) = body_json {
                // Only adopt genuine coordinator daemons, not another worker node.
                if val.get("isCoordinator").and_then(|v| v.as_bool()) == Some(false) {
                    continue;
                }
                if let Some(eps) = val.get("boundCoordinatorEndpoints").and_then(|v| v.as_array()) {
                    for ep in eps {
                        let ip = ep
                            .get("localIp")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim();
                        let port = ep
                            .get("port")
                            .and_then(|v| v.as_u64())
                            .and_then(|p| u16::try_from(p).ok())
                            .unwrap_or(DEFAULT_CLUSTER_DAEMON_PORT);
                        if !ip.is_empty()
                            && parse_endpoint_ip(&format!("http://{ip}:{port}")).is_some_and(|parsed| {
                                !lan_policy::is_loopback(parsed)
                                    && lan_policy::is_trusted_cluster_lan_ip(
                                        parsed,
                                        LinkClass::WiredEthernet,
                                    )
                            })
                        {
                            let ep_url = format!("http://{ip}:{port}");
                            if !discovered_urls
                                .iter()
                                .any(|u| u.eq_ignore_ascii_case(&ep_url))
                            {
                                discovered_urls.push(ep_url);
                            }
                        }
                    }
                }
            }
            self.endpoint_pool.merge_endpoints(&discovered_urls);
            self.endpoint_pool.refresh_rankings();
            let best_url = self.endpoint_pool.current();
            self.config
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .coordinator_url = best_url.clone();

            // Persist healed IP into config store so future restarts start directly on the healed route.
            if let Some(best_ip) = parse_endpoint_ip(&best_url) {
                let ip_str = best_ip.to_string();
                let store = OfloConfigStore::new(&cfg.state_dir, None);
                let mut persisted = store.load();
                persisted
                    .cluster
                    .manual_peer_ips
                    .retain(|ip| !ip.eq_ignore_ascii_case(&ip_str));
                persisted.cluster.manual_peer_ips.insert(0, ip_str.clone());
                if let Some(ref mut lh) = persisted.lan_host {
                    lh.ip = ip_str;
                }
                let _ = store.save(persisted, false);
            }
            return Some(best_url);
        }
        None
    }

    pub async fn send_heartbeat_once(&self) -> Result<HeartbeatDirective, String> {
        let mut cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if !self.contribute_hardware.load(Ordering::SeqCst) {
            self.stop_active_workload().await;
            self.send_release_lease("contribute_hardware_disabled").await;
            self.set_phase(WorkerPhase::Idle, None);
            return Err("contribute_hardware_disabled".to_string());
        }
        // Authenticated automatic failback/upgrade: whenever currently running on a slower backup
        // endpoint (e.g., Wi-Fi LAN), periodically probe higher-priority Ethernet endpoints and
        // ONLY promote on verified HTTP 200 OK (never on 401 Unauthorized or unverified errors).
        if cfg.transport_mode != ClusterTransportMode::WifiLan {
            for (faster_idx, faster_base) in self.endpoint_pool.take_faster_upgrade_candidates() {
                let probe_url = format!("{}/oflo/cluster/status", faster_base.trim_end_matches('/'));
                let mut probe_req = self
                    .heartbeat_http_client
                    .get(&probe_url)
                    .timeout(Duration::from_millis(1500));
                if !cfg.auth_token.trim().is_empty() {
                    probe_req = probe_req
                        .header("Authorization", format!("Bearer {}", cfg.auth_token.trim()));
                }
                if let Ok(r) = probe_req.send().await {
                    if r.status().is_success() {
                        let promoted = self.endpoint_pool.promote_to(faster_idx);
                        self.config
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .coordinator_url = promoted.clone();
                        self.connection_health
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .last_self_heal_action =
                            Some(format!("upgraded_to_faster_link:{promoted}"));
                        break;
                    }
                }
            }
        }

        let prev_active_base = self.endpoint_pool.current();
        let candidates = self.endpoint_pool.ordered_failover_candidates();
        if candidates.is_empty() {
            let err_msg = "No Coordinator endpoint configured — pair this PC with your Main Server PC.".to_string();
            let mut ch = self
                .connection_health
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            ch.connection_state = PeerConnectionState::Unpaired;
            ch.error_kind = ConnectionErrorKind::NetworkUnreachable;
            ch.last_error = Some(err_msg.clone());
            return Err(err_msg);
        }

        let prev_rtt_ms = *self.last_rtt_ms.lock().unwrap_or_else(|e| e.into_inner());
        let mut last_err_kind = ConnectionErrorKind::NetworkUnreachable;
        let mut last_err_msg = String::from("Heartbeat unreachable");
        let mut saw_auth_rejection = false;
        let mut token_reloaded_once = false;
        let mut self_heal_note: Option<String> = None;

        // Same-tick multi-endpoint failover: walk every candidate (active first, then fastest
        // Ethernet -> Wi-Fi backups) within the same heartbeat cycle so link switches happen
        // smoothly in <2s instead of stalling multiple ticks.
        let mut succeeded: Option<(String, f64, HeartbeatDirective)> = None;
        let mut attempt_queue = candidates;
        let mut idx = 0usize;
        while idx < attempt_queue.len() {
            let (_, candidate_base) = attempt_queue[idx].clone();
            idx += 1;

            let cap = self.build_capability_for_endpoint(&candidate_base);
            let url = format!(
                "{}/oflo/cluster/heartbeat",
                candidate_base.trim_end_matches('/')
            );
            let requested_ttl_sec = resolve_lease_ttl_for_link(
                cap.link_class,
                Some(cfg.lease_ttl_sec),
                DEFAULT_LEASE_TTL_SEC,
            );
            let mut body = serde_json::json!({
                "leaseTtlSec": requested_ttl_sec,
                "capability": cap,
            });
            if let Some(rtt) = prev_rtt_ms {
                body["lastRttMs"] = serde_json::json!(rtt);
            }

            let is_single_wifi = attempt_queue.len() == 1
                && cap.link_class == WireLinkClass::LanWifi
                && !parse_endpoint_ip(&candidate_base).is_some_and(lan_policy::is_loopback);
            let retry_delays: &[u64] = if is_single_wifi {
                &cfg.wifi_heartbeat_retry_delays_ms
            } else {
                &[]
            };
            let per_attempt_timeout = if attempt_queue.len() > 1 {
                Duration::from_millis(3500)
            } else if cap.link_class == WireLinkClass::LanWifi {
                Duration::from_millis(5500)
            } else {
                Duration::from_millis(4500)
            };

            let mut rtt_start;
            let mut retry_idx = 0usize;
            let resp = loop {
                rtt_start = Instant::now();
                let mut req = self
                    .heartbeat_http_client
                    .post(&url)
                    .timeout(per_attempt_timeout)
                    .json(&body);
                if !cfg.auth_token.trim().is_empty() {
                    req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim()));
                }
                match req.send().await {
                    Ok(r) => break Ok(r),
                    Err(e) => {
                        if retry_idx < retry_delays.len() {
                            let base_ms = retry_delays[retry_idx];
                            let delay_ms = compute_wifi_heartbeat_backoff_ms(
                                base_ms,
                                rand::random::<f64>(),
                            );
                            retry_idx += 1;
                            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                            continue;
                        }
                        break Err(e);
                    }
                }
            };

            let resp = match resp {
                Ok(r) => r,
                Err(e) => {
                    let (kind, msg) = classify_reqwest_error(&e);
                    self.endpoint_pool.record_failure(&candidate_base, &msg);
                    last_err_kind = kind;
                    last_err_msg = msg;
                    continue;
                }
            };

            let rtt_ms = (rtt_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
            let status = resp.status();

            if status == reqwest::StatusCode::UNAUTHORIZED {
                // Self-Heal #1: reload paired_host_token from secrets store once before failing auth!
                if !token_reloaded_once {
                    token_reloaded_once = true;
                    if let Some(fresh_tok) =
                        self.try_reload_paired_token_from_store(&cfg.state_dir, &cfg.auth_token)
                    {
                        cfg.auth_token = fresh_tok;
                        self_heal_note = Some("reloaded_paired_token_from_store".to_string());
                        attempt_queue.insert(idx, (0, candidate_base));
                        continue;
                    }
                }
                saw_auth_rejection = true;
                let (kind, msg) = classify_http_status(status);
                last_err_kind = kind;
                last_err_msg = msg;
                break;
            }

            if !status.is_success() {
                let (kind, msg) = classify_http_status(status);
                self.endpoint_pool.record_failure(&candidate_base, &msg);
                last_err_kind = kind;
                last_err_msg = msg;
                // On 403 (e.g. Server rejects 169.254 while RFC1918 Wi-Fi works) or 5xx, try next candidate!
                continue;
            }

            match resp.json::<HeartbeatDirective>().await {
                Ok(directive) => {
                    succeeded = Some((candidate_base, rtt_ms, directive));
                    break;
                }
                Err(e) => {
                    let msg = format!("Invalid directive JSON: {e}");
                    self.endpoint_pool.record_failure(&candidate_base, &msg);
                    last_err_kind = ConnectionErrorKind::InvalidPayload;
                    last_err_msg = msg;
                    continue;
                }
            }
        }

        // Self-Heal #2: If ALL known endpoints failed due to network/policy errors (e.g. Server PC
        // DHCP IP changed or switched between Wi-Fi and Ethernet), scan LAN/Ethernet & verify with token.
        if succeeded.is_none() && !saw_auth_rejection {
            let prev_failures = self
                .connection_health
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .consecutive_failures;
            if prev_failures >= 1 {
                if let Some(healed_base) = self.try_self_heal_rediscover_coordinator(&cfg).await {
                    let cap = self.build_capability_for_endpoint(&healed_base);
                    let url = format!("{}/oflo/cluster/heartbeat", healed_base.trim_end_matches('/'));
                    let requested_ttl_sec = resolve_lease_ttl_for_link(
                        cap.link_class,
                        Some(cfg.lease_ttl_sec),
                        DEFAULT_LEASE_TTL_SEC,
                    );
                    let mut body = serde_json::json!({
                        "leaseTtlSec": requested_ttl_sec,
                        "capability": cap,
                    });
                    if let Some(rtt) = prev_rtt_ms {
                        body["lastRttMs"] = serde_json::json!(rtt);
                    }
                    let rtt_start = Instant::now();
                    let mut req = self
                        .heartbeat_http_client
                        .post(&url)
                        .timeout(Duration::from_millis(3500))
                        .json(&body);
                    if !cfg.auth_token.trim().is_empty() {
                        req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim()));
                    }
                    if let Ok(r) = req.send().await {
                        if r.status().is_success() {
                            let rtt_ms = (rtt_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                            if let Ok(dir) = r.json::<HeartbeatDirective>().await {
                                self_heal_note = Some(format!("rediscovered_coordinator:{healed_base}"));
                                succeeded = Some((healed_base, rtt_ms, dir));
                            }
                        }
                    }
                }
            }
        }

        let Some((winning_base, rtt_ms, directive)) = succeeded else {
            let now = Utc::now();
            let mut ch = self
                .connection_health
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            ch.consecutive_failures = ch.consecutive_failures.saturating_add(1);
            ch.error_kind = last_err_kind;
            ch.last_error = Some(last_err_msg.clone());
            ch.active_coordinator_url = self.endpoint_pool.current();
            ch.known_coordinator_endpoints = self.endpoint_pool.all_endpoints();
            if saw_auth_rejection {
                ch.connection_state = PeerConnectionState::AuthRejected;
            } else {
                let within_lease = ch
                    .last_lease_expires_utc
                    .is_some_and(|exp| now < exp);
                if within_lease && ch.consecutive_failures <= 2 {
                    ch.connection_state = PeerConnectionState::Reconnecting;
                } else {
                    ch.connection_state = PeerConnectionState::Disconnected;
                }
            }
            return Err(last_err_msg);
        };

        self.endpoint_pool.record_success(&winning_base, rtt_ms);
        self.config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .coordinator_url = winning_base.clone();
        *self.last_rtt_ms.lock().unwrap_or_else(|e| e.into_inner()) = Some(rtt_ms);

        // Merge ALL advertised Coordinator endpoints (Ethernet Direct + Switch + Wi-Fi) so
        // seamless multi-NIC failover & automatic faster-link upgrades stay live continuously!
        let mut advertised_valid = Vec::new();
        let allow_loopback_adv = parse_endpoint_ip(&winning_base).is_some_and(lan_policy::is_loopback);
        for raw_ep in directive
            .coordinator_endpoints
            .iter()
            .chain(directive.coordinator_base_url.iter())
        {
            let clean = raw_ep.trim().trim_end_matches('/');
            if clean.is_empty() {
                continue;
            }
            let trusted = parse_endpoint_ip(clean).is_some_and(|ip| {
                (allow_loopback_adv && lan_policy::is_loopback(ip))
                    || (!lan_policy::is_loopback(ip)
                        && lan_policy::is_trusted_cluster_lan_ip(ip, LinkClass::WiredEthernet))
            });
            if trusted && !advertised_valid.iter().any(|u: &String| u.eq_ignore_ascii_case(clean)) {
                advertised_valid.push(clean.to_string());
            }
        }
        if !advertised_valid.is_empty() {
            self.endpoint_pool.merge_endpoints(&advertised_valid);
            self.config
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .coordinator_url = self.endpoint_pool.current();
        }

        if self_heal_note.is_none()
            && !prev_active_base.is_empty()
            && !prev_active_base.eq_ignore_ascii_case(&winning_base)
        {
            self_heal_note = Some(format!("failed_over_to:{winning_base}"));
        }

        {
            let now = Utc::now();
            let mut ch = self
                .connection_health
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            ch.connection_state = PeerConnectionState::Connected;
            ch.error_kind = ConnectionErrorKind::None;
            ch.active_coordinator_url = self.endpoint_pool.current();
            ch.known_coordinator_endpoints = self.endpoint_pool.all_endpoints();
            ch.consecutive_failures = 0;
            ch.last_ack_utc = Some(now);
            ch.last_lease_expires_utc = Some(directive.expires_utc);
            ch.last_rtt_ms = Some(rtt_ms);
            ch.last_error = None;
            if let Some(note) = self_heal_note {
                ch.last_self_heal_action = Some(note);
            }
        }

        // Single-flight ArtifactSyncActor: enqueue sync non-blockingly so heartbeats stay <200ms!
        let sync_req = ArtifactSyncRequest {
            training_bundle_version: directive.training_bundle_version.clone(),
            engine_bundle_version: directive.engine_bundle_version.clone(),
            desired_model_digest: directive.desired_model_digest.clone(),
        };
        self.sync_tx.send_if_modified(|cur| {
            if *cur == sync_req {
                false
            } else {
                *cur = sync_req;
                true
            }
        });
        self.apply_directive(&directive).await;
        Ok(directive)
    }

    /// Runs the 3s pull-heartbeat + `<200ms` `/worker/wake` loop together with the single-flight
    /// background `ArtifactSyncActor` and orphaned temp-dir sweeper until `shutdown_rx` resolves.
    pub async fn run_loop(
        self: Arc<Self>,
        mut shutdown_rx: tokio::sync::oneshot::Receiver<()>,
    ) {
        // Sweep orphaned `%TEMP%\oflo_worker_*` dirs > 1h old on startup.
        let _ = sweep_orphaned_worker_temp_dirs(Duration::from_secs(3600));

        // Spawn single-flight ArtifactSyncActor detached from heartbeat ticks.
        let sync_actor_task = self
            .sync_rx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .map(|mut rx| {
                let agent = Arc::clone(&self);
                tokio::spawn(async move {
                    loop {
                        if rx.changed().await.is_err() {
                            break;
                        }
                        let req = rx.borrow_and_update().clone();
                        agent
                            .sync_training_bundle_if_needed(req.training_bundle_version.as_deref())
                            .await;
                        agent
                            .sync_engine_bundle_if_needed(req.engine_bundle_version.as_deref())
                            .await;
                        agent
                            .sync_model_if_needed(req.desired_model_digest.as_deref())
                            .await;
                    }
                })
            });

        let interval_sec = self
            .config
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .heartbeat_interval_sec
            .clamp(1, 5);
        let mut ticker = tokio::time::interval(Duration::from_secs(interval_sec));
        let mut gc_ticker = tokio::time::interval(Duration::from_secs(1800));
        gc_ticker.tick().await;
        let mut last_ok_heartbeat = Instant::now();
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    if let Some(t) = sync_actor_task { t.abort(); }
                    self.stop_active_workload().await;
                    self.send_release_lease("worker_shutdown").await;
                    set_training_keep_awake(false);
                    break;
                }
                _ = gc_ticker.tick() => {
                    let _ = sweep_orphaned_worker_temp_dirs(Duration::from_secs(3600));
                }
                _ = ticker.tick() => {
                    match self.send_heartbeat_once().await {
                        Ok(_) => {
                            last_ok_heartbeat = Instant::now();
                        }
                        Err(e) => {
                            if e != "contribute_hardware_disabled" {
                                let ch = self.connection_health_snapshot();
                                match ch.connection_state {
                                    PeerConnectionState::AuthRejected => {
                                        self.set_phase(WorkerPhase::Error, Some(e));
                                    }
                                    PeerConnectionState::Reconnecting => {
                                        // Stay out of OfflineSolo while Coordinator's active lease window still holds.
                                        self.emit_snapshot();
                                    }
                                    _ => {
                                        self.set_phase(WorkerPhase::OfflineSolo, Some(e));
                                    }
                                }
                            }
                            let has_active_wu = !matches!(
                                &*self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()),
                                WorkUnitSpec::Standby
                            );
                            let lease_ttl_sec = self
                                .config
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .lease_ttl_sec
                                .max(12);
                            if has_active_wu
                                && last_ok_heartbeat.elapsed() >= Duration::from_secs(lease_ttl_sec)
                            {
                                self.stop_active_workload().await;
                                set_training_keep_awake(false);
                            }
                        }
                    }
                }
                _ = self.wake_notify.notified() => {
                    match self.send_heartbeat_once().await {
                        Ok(_) => {
                            last_ok_heartbeat = Instant::now();
                            ticker.reset();
                        }
                        Err(e) => {
                            if e != "contribute_hardware_disabled" {
                                let ch = self.connection_health_snapshot();
                                match ch.connection_state {
                                    PeerConnectionState::AuthRejected => {
                                        self.set_phase(WorkerPhase::Error, Some(e));
                                    }
                                    PeerConnectionState::Reconnecting => {
                                        self.emit_snapshot();
                                    }
                                    _ => {
                                        self.set_phase(WorkerPhase::OfflineSolo, Some(e));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn resolve_guard_link_class_and_allowlist(
    coord_ip: IpAddr,
    active_endpoint: &str,
    all_endpoints: &[String],
    local_ifaces: &[lan_policy::ClusterLanInterface],
    transport_mode: ClusterTransportMode,
) -> (LinkClass, Vec<IpAddr>) {
    let norm_primary = lan_policy::normalize_ip(coord_ip);
    let mut candidates: Vec<IpAddr> = vec![norm_primary];
    for ep in all_endpoints {
        if let Some(ip) = parse_endpoint_ip(ep) {
            let norm = lan_policy::normalize_ip(ip);
            if !candidates.contains(&norm) {
                candidates.push(norm);
            }
        }
    }

    let has_wired_nic = local_ifaces
        .iter()
        .any(|c| c.iface.link_class == LinkClass::WiredEthernet);
    let any_candidate_link_local = candidates
        .iter()
        .any(|&ip| lan_policy::is_rfc3927_link_local(ip));

    // On dual-homed Ethernet + Wi-Fi workers, if any Coordinator candidate uses Direct-Ethernet
    // 169.254.0.0/16 and transport_mode permits wired link-local on a host with a physical wired
    // Ethernet NIC, promote guard bind_link_class to WiredEthernet so wired RPC/slot traffic is
    // accepted alongside RFC1918 while Wi-Fi-only machines still strictly reject 169.254.x.x.
    let bind_link_class = if any_candidate_link_local
        && transport_mode.allows_wired_link_local()
        && has_wired_nic
    {
        LinkClass::WiredEthernet
    } else if let Some(remote_ip) = parse_endpoint_ip(active_endpoint)
        .filter(|&ip| !lan_policy::is_loopback(ip))
    {
        lan_policy::select_matching_local_cluster_iface_from(
            local_ifaces,
            Some(remote_ip),
            transport_mode,
        )
        .map(|c| c.iface.link_class)
        .or_else(|| local_ifaces.first().map(|c| c.iface.link_class))
        .unwrap_or(LinkClass::Unknown)
    } else if candidates.iter().all(|&ip| lan_policy::is_loopback(ip)) {
        LinkClass::Loopback
    } else {
        local_ifaces
            .first()
            .map(|c| c.iface.link_class)
            .unwrap_or(LinkClass::Unknown)
    };

    let mut allowed: Vec<IpAddr> = candidates
        .into_iter()
        .filter(|&ip| lan_policy::is_trusted_cluster_lan_ip(ip, bind_link_class))
        .collect();
    if allowed.is_empty() {
        allowed.push(norm_primary);
    }
    (bind_link_class, allowed)
}

pub fn spawn_worker_agent(
    config: WorkerAgentConfig,
    wake_notify: Arc<Notify>,
) -> (Arc<WorkerAgent>, tokio::sync::oneshot::Sender<()>, tokio::task::JoinHandle<()>) {
    let agent = Arc::new(WorkerAgent::new(config, wake_notify));
    let (tx, rx) = tokio::sync::oneshot::channel();
    let handle = tokio::spawn(Arc::clone(&agent).run_loop(rx));
    (agent, tx, handle)
}

#[cfg(test)]
#[path = "worker_agent_tests.rs"]
mod tests;
