//! Authoritative `:11438` Rust Control Plane Hub:
//! - Push-snapshot SSE (`GET /oflo/events`) with monotonic `state_version` and `Last-Event-ID` resync
//! - `GET /oflo/control/snapshot` (`ControlPlaneSnapshot` honoring the Zero-Server-PC-Offline invariant)
//! - Native GGUF catalog endpoints (`GET /oflo/models`, `POST /oflo/models/scan`, `POST /oflo/models/select`,
//!   `POST /oflo/models/dirs`)
//! - Resumable multi-shard HuggingFace endpoints (`POST /oflo/models/hf/inspect`, `POST /oflo/models/download`,
//!   `GET /oflo/models/downloads`, `POST /oflo/models/download/{id}/cancel`)
//! - Real 1-token micro-probe Self-Heal (`POST /oflo/engine/ensure`) working in `Standalone`, `LanHost`,
//!   AND `ClusterServer`, with incomplete-shard HTTP 422 guard, dead RPC peer fencing, Win32 Job Object
//!   respawn of `oflo-engine :11436` + `jstack-router :11434`, and `--force-track cpu` escalation after
//!   2 consecutive GPU init/inference faults.
//! - `GET /oflo/config` & `POST /oflo/config` with DPAPI secret handling and legacy 5-role migration.
//! - Per-connection `LanAddressPolicy` accept-filter middleware rejecting Tailscale `100.64/10` + WAN.

use crate::cluster::profiler;
use crate::cluster::supervisor::{ClusterSupervisorState, ZeroZombieChildGuard};
use crate::engine::{
    self, build_engine_plan_with_options, resolve_effective_engine_and_router_ports,
    resolve_oflo_engine_exe, spawn_jstack_router_with_job, spawn_oflo_engine_with_job,
    EnginePlanOptions, DEFAULT_ENGINE_HOST, DEFAULT_ROUTER_PORT,
};
use crate::gguf_catalog::{inspect_shard_paths_state, resolve_configured_model_dirs};
use crate::lan_policy::{self, LanAddressPolicy};
use crate::models::{
    ConnectivityRole, ControlPlaneEvent, ControlPlaneSnapshot, EngineEnsureRequest,
    EngineEnsureResponse, GgufShardSetState, HfDownloadRequest, HfRepoInspectRequest,
    InferenceReadiness, OfloConfig, UnifiedModelEntry,
};
use crate::telemetry::local_utc_offset_sec;
use axum::body::Bytes;
use axum::extract::{ConnectInfo, Path as AxPath, Query, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::middleware::Next;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use chrono::Utc;
use futures_util::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::broadcast;

const EVENT_RING_CAPACITY: usize = 128;
const DEFAULT_MICRO_PROBE_TIMEOUT_SECS: u64 = 15;
const GPU_FAULT_CPU_ESCALATION_THRESHOLD: u32 = 2;

/// Injectable respawn callback for deterministic Self-Heal unit tests.
/// Receives `(force_cpu_track, daemon_epoch)` and returns `Ok((engine_pid, router_pid))` or `Err(msg)`.
pub type RespawnHook = Arc<
    dyn Fn(bool, u64) -> Pin<Box<dyn Future<Output = Result<(u32, u32), String>> + Send>>
        + Send
        + Sync,
>;

/// Win32 Job Object supervisor owning child handles for `oflo-engine :11436`, `jstack-router :11434`,
/// and (on `ClusterWorker`) `oflo-rpc :50053`. Dropping this supervisor closes every Job Object
/// handle, guaranteeing immediate OS termination with zero zombie engines and zero leaked VRAM.
pub struct DaemonProcessSupervisor {
    engine_child: Mutex<Option<ZeroZombieChildGuard>>,
    router_child: Mutex<Option<ZeroZombieChildGuard>>,
    rpc_child: Mutex<Option<ZeroZombieChildGuard>>,
    daemon_epoch: AtomicU64,
    consecutive_gpu_faults: AtomicU32,
    forced_cpu_track: AtomicBool,
    readiness: Mutex<(InferenceReadiness, String)>,
    /// Authoritative in-memory active model selection `(id, primary_path, shard_paths)` recorded
    /// by `POST /oflo/models/use` so `POST /oflo/engine/ensure` never loses the selected GGUF path.
    active_model_selection: Mutex<Option<(String, String, Vec<String>)>>,
    ensure_gate: tokio::sync::Mutex<()>,
    /// Optional test override pointing micro-probe HTTP requests at a mock `/v1/chat/completions` URL.
    pub micro_probe_url_override: Mutex<Option<String>>,
    /// Optional test override replacing live process respawn during Self-Heal tests.
    pub respawn_hook_override: Mutex<Option<RespawnHook>>,
}

impl Default for DaemonProcessSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl DaemonProcessSupervisor {
    pub fn new() -> Self {
        Self {
            engine_child: Mutex::new(None),
            router_child: Mutex::new(None),
            rpc_child: Mutex::new(None),
            daemon_epoch: AtomicU64::new(1),
            consecutive_gpu_faults: AtomicU32::new(0),
            forced_cpu_track: AtomicBool::new(false),
            readiness: Mutex::new((InferenceReadiness::Stopped, "Engine not started".to_string())),
            active_model_selection: Mutex::new(None),
            ensure_gate: tokio::sync::Mutex::new(()),
            micro_probe_url_override: Mutex::new(None),
            respawn_hook_override: Mutex::new(None),
        }
    }

    pub fn set_active_model(
        &self,
        model_id: impl Into<String>,
        primary_path: impl Into<String>,
        shard_paths: Vec<String>,
    ) {
        let mut g = self
            .active_model_selection
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *g = Some((model_id.into(), primary_path.into(), shard_paths));
    }

    pub fn active_model(&self) -> Option<(String, String, Vec<String>)> {
        self.active_model_selection
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn daemon_epoch(&self) -> u64 {
        self.daemon_epoch.load(Ordering::SeqCst)
    }

    pub fn bump_daemon_epoch(&self) -> u64 {
        self.daemon_epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn consecutive_gpu_faults(&self) -> u32 {
        self.consecutive_gpu_faults.load(Ordering::SeqCst)
    }

    pub fn forced_cpu_track(&self) -> bool {
        self.forced_cpu_track.load(Ordering::SeqCst)
    }

    pub fn set_readiness(&self, state: InferenceReadiness, detail: impl Into<String>) {
        let mut g = self.readiness.lock().unwrap_or_else(|e| e.into_inner());
        *g = (state, detail.into());
    }

    pub fn readiness(&self) -> (InferenceReadiness, String) {
        self.readiness
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn engine_pid(&self) -> Option<u32> {
        let mut g = self.engine_child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut child) = *g {
            if child.is_alive() {
                return Some(child.pid());
            }
        }
        None
    }

    pub fn router_pid(&self) -> Option<u32> {
        let mut g = self.router_child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut child) = *g {
            if child.is_alive() {
                return Some(child.pid());
            }
        }
        None
    }

    pub fn rpc_pid(&self) -> Option<u32> {
        let mut g = self.rpc_child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref mut child) = *g {
            if child.is_alive() {
                return Some(child.pid());
            }
        }
        None
    }

    pub fn attach_engine_child(&self, guard: ZeroZombieChildGuard) {
        let mut g = self.engine_child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut old) = g.take() {
            old.terminate_now();
        }
        *g = Some(guard);
    }

    pub fn attach_router_child(&self, guard: ZeroZombieChildGuard) {
        let mut g = self.router_child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut old) = g.take() {
            old.terminate_now();
        }
        *g = Some(guard);
    }

    pub fn attach_rpc_child(&self, guard: ZeroZombieChildGuard) {
        let mut g = self.rpc_child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut old) = g.take() {
            old.terminate_now();
        }
        *g = Some(guard);
    }

    /// Terminates supervised `oflo-engine` and `jstack-router` cleanly via their Win32 Job Objects.
    pub fn stop_inference_children(&self) {
        if let Some(mut old) = self
            .router_child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            old.terminate_now();
        }
        if let Some(mut old) = self
            .engine_child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            old.terminate_now();
        }
    }

    /// Terminates all supervised children (`oflo-engine`, `jstack-router`, `oflo-rpc`).
    pub fn stop_all(&self) {
        self.stop_inference_children();
        if let Some(mut old) = self
            .rpc_child
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            old.terminate_now();
        }
        self.set_readiness(InferenceReadiness::Stopped, "Daemon stopped");
    }
}

impl Drop for DaemonProcessSupervisor {
    fn drop(&mut self) {
        self.stop_all();
    }
}

/// Push-snapshot SSE hub maintaining a monotonic `state_version` and bounded replay ring buffer
/// so clients reconnecting with `Last-Event-ID` never miss updates or drift out of sync.
pub struct ControlPlaneEventHub {
    state_version: AtomicU64,
    tx: broadcast::Sender<ControlPlaneEvent>,
    ring: Mutex<VecDeque<ControlPlaneEvent>>,
}

impl Default for ControlPlaneEventHub {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlPlaneEventHub {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(256);
        Self {
            state_version: AtomicU64::new(1),
            tx,
            ring: Mutex::new(VecDeque::with_capacity(EVENT_RING_CAPACITY)),
        }
    }

    pub fn current_version(&self) -> u64 {
        self.state_version.load(Ordering::SeqCst)
    }

    pub fn next_version(&self) -> u64 {
        self.state_version.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn publish(&self, event: ControlPlaneEvent) {
        {
            let mut ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
            if ring.len() >= EVENT_RING_CAPACITY {
                ring.pop_front();
            }
            ring.push_back(event.clone());
        }
        let _ = self.tx.send(event);
    }

    pub fn subscribe(&self) -> broadcast::Receiver<ControlPlaneEvent> {
        self.tx.subscribe()
    }

    /// Returns buffered events strictly newer than `last_event_id`, or `None` if the client fell
    /// behind the ring buffer and needs a full `Snapshot` resync event.
    pub fn replay_since(&self, last_event_id: u64) -> Option<Vec<ControlPlaneEvent>> {
        let cur = self.current_version();
        if last_event_id >= cur {
            return Some(Vec::new());
        }
        let ring = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let oldest = ring.front()?.state_version();
        if last_event_id + 1 < oldest {
            return None;
        }
        let missed: Vec<ControlPlaneEvent> = ring
            .iter()
            .filter(|e| e.state_version() > last_event_id)
            .cloned()
            .collect();
        Some(missed)
    }
}

/// Returns the live OS hostname (never a hardcoded machine name).
pub fn live_os_machine_name() -> String {
    std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "oflo-pc".to_string())
}

/// Builds the authoritative [`ControlPlaneSnapshot`] for `GET /oflo/control/snapshot` and SSE.
pub fn build_control_plane_snapshot(st: &ClusterSupervisorState) -> ControlPlaneSnapshot {
    let cfg = st.config_store.load();
    let role = cfg.effective_connectivity_role();
    let catalog_snap = st.catalog.snapshot(false);
    let downloads = st.hf_downloads.list_downloads();
    let training_lock = st.evaluate_training_lock();
    let engine_dir = st.config_store.resolve_engine_dir();
    let (engine_port, router_port) = resolve_effective_engine_and_router_ports(&engine_dir);
    let (mut readiness, mut detail) = st.process_supervisor.readiness();
    if training_lock.active_locked {
        readiness = InferenceReadiness::TrainingLocked;
        detail = if training_lock.reason.is_empty() {
            "Training active".to_string()
        } else {
            training_lock.reason
        };
    } else if role.delegates_to_remote_server() && readiness == InferenceReadiness::Stopped {
        detail = "Delegated to paired remote server".to_string();
    } else if role.owns_local_inference() && readiness == InferenceReadiness::Stopped {
        // Reconcile cold daemon readiness with already-running local inference (e.g. engine
        // started by Oflo.exe or Cluster InferenceOrchestratorActor) so the Main Server PC
        // never falsely reports "Offline" while actively serving.
        let orch_reconfiguring = st
            .inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|h| {
                let ph = h.snapshot().orchestrator_phase;
                ph.eq_ignore_ascii_case("reconfiguring") || ph.eq_ignore_ascii_case("draining")
            });
        if orch_reconfiguring {
            readiness = InferenceReadiness::Loading;
            detail = "Cluster inference topology starting/reconfiguring".to_string();
        } else {
            let has_test_override = st
                .process_supervisor
                .micro_probe_url_override
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_some();
            if !has_test_override {
                let probe_local_port = |p: u16| -> bool {
                    if p == 0 {
                        return false;
                    }
                    let addr = SocketAddr::from(([127, 0, 0, 1], p));
                    std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(35)).is_ok()
                };
                if probe_local_port(router_port) || probe_local_port(engine_port) {
                    readiness = InferenceReadiness::Ready;
                    detail = format!("Local inference endpoint active on :{router_port}");
                    st.process_supervisor.set_readiness(readiness, &detail);
                }
            }
        }
    }

    let active_model_id = if !cfg.active_model.tag.trim().is_empty() {
        cfg.active_model.tag.clone()
    } else if let Some((id, _, _)) = st.process_supervisor.active_model() {
        id
    } else {
        catalog_snap
            .models
            .iter()
            .find(|m| m.shard_state.is_complete())
            .map(|m| m.id.clone())
            .unwrap_or_default()
    };

    let active_entry: Option<&UnifiedModelEntry> = catalog_snap
        .models
        .iter()
        .find(|m| m.id.eq_ignore_ascii_case(&active_model_id));

    let (active_model_path, active_model_shard_state) = if let Some(entry) = active_entry {
        (entry.primary_path.clone(), entry.shard_state.clone())
    } else if !cfg.active_model.gguf_paths.is_empty() {
        let pbs: Vec<PathBuf> = cfg.active_model.gguf_paths.iter().map(PathBuf::from).collect();
        (
            cfg.active_model.gguf_paths[0].clone(),
            inspect_shard_paths_state(&pbs),
        )
    } else if let Some((_, primary, shards)) = st.process_supervisor.active_model() {
        let pbs: Vec<PathBuf> = if shards.is_empty() {
            vec![PathBuf::from(&primary)]
        } else {
            shards.iter().map(PathBuf::from).collect()
        };
        (primary, inspect_shard_paths_state(&pbs))
    } else {
        (String::new(), GgufShardSetState::default())
    };

    let allow_ll = crate::config::allows_wired_link_local(&cfg);
    let raw_lan_ips = lan_policy::get_local_cluster_ips(
        cfg.cluster.transport_mode,
        cfg.cluster.preferred_nic_name.as_deref(),
    );
    let lan_ips = lan_policy::filter_advertisable_peer_ips(&raw_lan_ips, allow_ll);

    let cluster_status = st.build_cluster_status();
    let gpu = profiler::query_nvidia_smi();
    let (ram_total_mb, ram_free_mb) = profiler::probe_total_and_free_ram_mb();
    let (physical_cores, _) = profiler::probe_local_cpu_core_counts();
    let control_port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());

    ControlPlaneSnapshot {
        state_version: st.event_hub.current_version(),
        daemon_epoch: st.process_supervisor.daemon_epoch(),
        generated_utc: Utc::now(),
        local_utc_offset_sec: local_utc_offset_sec(),
        machine_name: live_os_machine_name(),
        connectivity_role: role,
        owns_local_inference: role.owns_local_inference(),
        control_online: true,
        inference_readiness: readiness,
        readiness_detail: detail,
        active_model_id,
        active_model_path,
        active_model_shard_state,
        router_port,
        engine_port,
        control_port,
        engine_pid: st.process_supervisor.engine_pid(),
        router_pid: st.process_supervisor.router_pid(),
        rpc_pid: st.process_supervisor.rpc_pid(),
        forced_cpu_track: st.process_supervisor.forced_cpu_track(),
        consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
        catalog_version: catalog_snap.catalog_version,
        model_dirs: catalog_snap.model_dirs,
        models: catalog_snap.models,
        active_downloads: downloads,
        cluster_peers: cluster_status.peers,
        lan_ips,
        gpu,
        ram_total_mb,
        ram_free_mb,
        physical_cores,
    }
}

/// Real 1-token `/v1/chat/completions` micro-probe against `router_base_url` (`max_tokens: 1`,
/// `stream: false`, timeout 15s). Returns `Ok(200)` ONLY on genuine HTTP 200 with non-empty `choices`.
pub async fn run_real_micro_probe(
    router_base_url: &str,
    model_id: &str,
    timeout: Duration,
) -> Result<u16, (u16, String)> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .timeout(timeout)
        .no_proxy()
        .build()
        .map_err(|e| (0, format!("http client build failed: {e}")))?;

    let url = format!("{}/v1/chat/completions", router_base_url.trim_end_matches('/'));
    let payload = json!({
        "model": if model_id.trim().is_empty() { "local" } else { model_id.trim() },
        "messages": [{"role": "user", "content": "ok"}],
        "max_tokens": 1,
        "temperature": 0.0,
        "stream": false
    });

    let resp = client
        .post(&url)
        .json(&payload)
        .send()
        .await
        .map_err(|e| (0, format!("micro-probe transport failure to {url}: {e}")))?;

    let status = resp.status().as_u16();
    let body_text = resp.text().await.unwrap_or_default();
    if status != 200 {
        return Err((
            status,
            format!(
                "micro-probe returned HTTP {status}: {}",
                body_text.chars().take(240).collect::<String>()
            ),
        ));
    }

    let parsed: Value = serde_json::from_str(&body_text).map_err(|e| {
        (
            502,
            format!("micro-probe returned invalid JSON ({e}): {}", body_text.chars().take(160).collect::<String>()),
        )
    })?;
    if parsed.get("error").is_some() {
        return Err((
            500,
            format!("micro-probe returned error payload: {}", parsed["error"]),
        ));
    }
    let has_choices = parsed
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    if !has_choices {
        return Err((502, "micro-probe HTTP 200 missing non-empty choices[]".to_string()));
    }
    Ok(200)
}

/// Resolved active model reference for `POST /oflo/engine/ensure` respawn.
#[derive(Debug, Clone)]
pub struct ResolvedEnsureModel {
    pub model_id: String,
    pub model_ref: Option<String>,
    pub catalog_entry: Option<UnifiedModelEntry>,
    pub shard_state: Option<GgufShardSetState>,
}

fn read_engine_config_model_paths(engine_dir: &std::path::Path) -> (Option<String>, Vec<String>) {
    let Ok(raw) = std::fs::read_to_string(engine_dir.join("engine-config.json")) else {
        return (None, Vec::new());
    };
    let Ok(val) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) else {
        return (None, Vec::new());
    };
    let tag = val
        .get("modelTag")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let mut paths: Vec<String> = val
        .get("modelShardPaths")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty() && std::path::Path::new(s).is_file())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    if paths.is_empty() {
        if let Some(mp) = val
            .get("modelPath")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty() && std::path::Path::new(s).is_file())
        {
            paths.push(mp.to_string());
        }
    }
    (tag, paths)
}

fn lookup_model_by_id_or_path(
    st: &ClusterSupervisorState,
    needle: &str,
) -> Option<UnifiedModelEntry> {
    let trimmed = needle.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(entry) = st.catalog.find_model(trimmed, None, None) {
        return Some(entry);
    }
    let p = std::path::Path::new(trimmed);
    if p.is_file() {
        if let Some(parent) = p.parent() {
            return st.catalog.find_model(trimmed, None, Some(parent));
        }
    }
    None
}

/// Authoritatively resolves the active GGUF model for `POST /oflo/engine/ensure` across:
/// 1. Explicit `req.model_id` (catalog or direct GGUF path)
/// 2. Persisted `cfg.active_model` (`tag` + `gguf_paths`)
/// 3. In-memory supervisor selection recorded by `POST /oflo/models/use` & `desired_model_tag`
/// 4. Existing valid `modelPath`/`modelShardPaths` from `engine-config.json`
/// 5. First complete GGUF discovered in `modelDirs` (checking cache, then forcing a fresh rescan)
pub fn resolve_active_model_for_ensure(
    st: &ClusterSupervisorState,
    cfg: &OfloConfig,
    explicit_model_id: Option<&str>,
    engine_dir: &std::path::Path,
) -> ResolvedEnsureModel {
    let explicit = explicit_model_id
        .map(str::trim)
        .filter(|s| !s.is_empty());

    // 1. Explicit request model_id / path
    if let Some(needle) = explicit {
        if let Some(entry) = lookup_model_by_id_or_path(st, needle) {
            return ResolvedEnsureModel {
                model_id: entry.id.clone(),
                model_ref: Some(entry.primary_path.clone()),
                shard_state: Some(entry.shard_state.clone()),
                catalog_entry: Some(entry),
            };
        }
        let p = std::path::Path::new(needle);
        if p.is_file() {
            let ss = inspect_shard_paths_state(&[p.to_path_buf()]);
            return ResolvedEnsureModel {
                model_id: p
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(needle)
                    .to_string(),
                model_ref: Some(needle.to_string()),
                catalog_entry: None,
                shard_state: Some(ss),
            };
        }
    }

    // 2. Persisted `cfg.active_model` (tag + gguf_paths)
    let cfg_tag = cfg.active_model.tag.trim();
    if !cfg_tag.is_empty() {
        if let Some(entry) = lookup_model_by_id_or_path(st, cfg_tag) {
            return ResolvedEnsureModel {
                model_id: entry.id.clone(),
                model_ref: Some(entry.primary_path.clone()),
                shard_state: Some(entry.shard_state.clone()),
                catalog_entry: Some(entry),
            };
        }
    }
    if !cfg.active_model.gguf_paths.is_empty() {
        if let Some(first) = cfg.active_model.gguf_paths.first() {
            if let Some(entry) = lookup_model_by_id_or_path(st, first) {
                return ResolvedEnsureModel {
                    model_id: entry.id.clone(),
                    model_ref: Some(entry.primary_path.clone()),
                    shard_state: Some(entry.shard_state.clone()),
                    catalog_entry: Some(entry),
                };
            }
        }
        let pbs: Vec<PathBuf> = cfg
            .active_model
            .gguf_paths
            .iter()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .collect();
        if !pbs.is_empty() {
            let ss = inspect_shard_paths_state(&pbs);
            let primary = pbs[0].to_string_lossy().into_owned();
            let id = if !cfg_tag.is_empty() {
                cfg_tag.to_string()
            } else {
                pbs[0]
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("local-gguf")
                    .to_string()
            };
            return ResolvedEnsureModel {
                model_id: id,
                model_ref: Some(primary),
                catalog_entry: None,
                shard_state: Some(ss),
            };
        }
    }

    // 3. In-memory selection recorded by `POST /oflo/models/use` or `desired_model_tag`
    if let Some((mem_id, mem_primary, mem_shards)) = st.process_supervisor.active_model() {
        if let Some(entry) = lookup_model_by_id_or_path(st, &mem_id)
            .or_else(|| lookup_model_by_id_or_path(st, &mem_primary))
        {
            return ResolvedEnsureModel {
                model_id: entry.id.clone(),
                model_ref: Some(entry.primary_path.clone()),
                shard_state: Some(entry.shard_state.clone()),
                catalog_entry: Some(entry),
            };
        }
        let pbs: Vec<PathBuf> = if !mem_shards.is_empty() {
            mem_shards.iter().map(PathBuf::from).collect()
        } else if !mem_primary.trim().is_empty() {
            vec![PathBuf::from(&mem_primary)]
        } else {
            Vec::new()
        };
        if !pbs.is_empty() {
            let ss = inspect_shard_paths_state(&pbs);
            return ResolvedEnsureModel {
                model_id: mem_id,
                model_ref: Some(pbs[0].to_string_lossy().into_owned()),
                catalog_entry: None,
                shard_state: Some(ss),
            };
        }
    }
    if let Some(desired) = st
        .desired_model_tag
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .filter(|s| !s.trim().is_empty())
    {
        if let Some(entry) = lookup_model_by_id_or_path(st, &desired) {
            return ResolvedEnsureModel {
                model_id: entry.id.clone(),
                model_ref: Some(entry.primary_path.clone()),
                shard_state: Some(entry.shard_state.clone()),
                catalog_entry: Some(entry),
            };
        }
    }

    // 4. Fallback to valid modelPath / modelShardPaths already written in `engine-config.json`
    let (eng_tag, eng_paths) = read_engine_config_model_paths(engine_dir);
    if !eng_paths.is_empty() {
        if let Some(entry) = lookup_model_by_id_or_path(st, &eng_paths[0]) {
            return ResolvedEnsureModel {
                model_id: entry.id.clone(),
                model_ref: Some(entry.primary_path.clone()),
                shard_state: Some(entry.shard_state.clone()),
                catalog_entry: Some(entry),
            };
        }
        let pbs: Vec<PathBuf> = eng_paths.iter().map(PathBuf::from).collect();
        let ss = inspect_shard_paths_state(&pbs);
        let id = eng_tag.unwrap_or_else(|| {
            pbs[0]
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("local-gguf")
                .to_string()
        });
        return ResolvedEnsureModel {
            model_id: id,
            model_ref: Some(eng_paths[0].clone()),
            catalog_entry: None,
            shard_state: Some(ss),
        };
    }

    // 5. Catalog fallback (cached snapshot first, then one fresh rescan so newly configured dirs work)
    let first_complete = st
        .catalog
        .snapshot(false)
        .models
        .into_iter()
        .find(|m| m.shard_state.is_complete())
        .or_else(|| {
            st.catalog
                .rescan(None, None)
                .models
                .into_iter()
                .find(|m| m.shard_state.is_complete())
        });
    if let Some(entry) = first_complete {
        return ResolvedEnsureModel {
            model_id: entry.id.clone(),
            model_ref: Some(entry.primary_path.clone()),
            shard_state: Some(entry.shard_state.clone()),
            catalog_entry: Some(entry),
        };
    }

    let fallback_id = explicit
        .map(ToString::to_string)
        .or_else(|| (!cfg_tag.is_empty()).then(|| cfg_tag.to_string()))
        .unwrap_or_default();
    ResolvedEnsureModel {
        model_id: fallback_id.clone(),
        model_ref: (!fallback_id.is_empty()).then_some(fallback_id),
        catalog_entry: None,
        shard_state: None,
    }
}

/// Real Micro-Probe Self-Heal (`POST :11438/oflo/engine/ensure`):
/// - Works in `Standalone`, `LanHost`, AND `ClusterServer`.
/// - Refuses to crash-loop on `IncompleteShards` (returns HTTP 422 `INCOMPLETE_SHARDS`).
/// - Refuses to stomp active LoRA training (returns HTTP 409 `TRAINING_LOCKED`).
/// - Runs real 1-token `/v1/chat/completions` micro-probe (`max_tokens: 1`, 15s timeout).
/// - On HTTP 500 or transport failure:
///   1. Fences dead/expired RPC peers on `ClusterServer`.
///   2. Escalates to `--force-track cpu` after 2 consecutive GPU init/inference faults.
///   3. Kills & respawns `oflo-engine :11436` + `jstack-router :11434` via Win32 Job Objects,
///      bumping `daemon_epoch`.
///   4. Re-runs the real 1-token micro-probe and returns `ok: true` ONLY if it returns HTTP 200!
pub async fn ensure_engine_with_self_heal(
    st: &Arc<ClusterSupervisorState>,
    req: EngineEnsureRequest,
) -> (StatusCode, EngineEnsureResponse) {
    let _gate = st.process_supervisor.ensure_gate.lock().await;
    let cfg = st.config_store.load();
    let role = cfg.effective_connectivity_role();
    let cur_epoch = st.process_supervisor.daemon_epoch();

    if !role.owns_local_inference() {
        return (
            StatusCode::BAD_REQUEST,
            EngineEnsureResponse {
                ok: false,
                recovered: false,
                micro_probe_ok: false,
                micro_probe_status: 0,
                daemon_epoch: cur_epoch,
                readiness: InferenceReadiness::Stopped,
                forced_cpu_track: st.process_supervisor.forced_cpu_track(),
                consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                code: Some("ROLE_DELEGATES_INFERENCE".into()),
                message: format!(
                    "Role '{}' delegates inference to paired remote server; local engine self-heal is not applicable.",
                    role.display_label()
                ),
                shard_state: None,
                fenced_peers: Vec::new(),
            },
        );
    }

    // 0. Respect LoRA training lock
    let train_lock = st.evaluate_training_lock();
    if train_lock.active_locked {
        st.process_supervisor
            .set_readiness(InferenceReadiness::TrainingLocked, &train_lock.reason);
        emit_readiness_event(st, InferenceReadiness::TrainingLocked, &train_lock.reason);
        return (
            StatusCode::CONFLICT,
            EngineEnsureResponse {
                ok: false,
                recovered: false,
                micro_probe_ok: false,
                micro_probe_status: 0,
                daemon_epoch: cur_epoch,
                readiness: InferenceReadiness::TrainingLocked,
                forced_cpu_track: st.process_supervisor.forced_cpu_track(),
                consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                code: Some("TRAINING_LOCKED".into()),
                message: format!("Local GPU reserved by active training: {}", train_lock.reason),
                shard_state: None,
                fenced_peers: Vec::new(),
            },
        );
    }

    // 1. Validate active model shard completeness BEFORE any spawn/recovery (never crash-loop!)
    let engine_dir = st.config_store.resolve_engine_dir();
    let resolved_model =
        resolve_active_model_for_ensure(st, &cfg, req.model_id.as_deref(), &engine_dir);
    let target_model_id = resolved_model.model_id.clone();
    let catalog_entry = resolved_model.catalog_entry.clone();
    let shard_state_opt = resolved_model.shard_state.clone();

    if let Some(ref ss) = shard_state_opt {
        if !ss.is_complete() {
            let msg = format!(
                "Cannot start or heal engine: {}",
                ss.diagnostic_summary()
            );
            st.process_supervisor
                .set_readiness(InferenceReadiness::Degraded, &msg);
            emit_readiness_event(st, InferenceReadiness::Degraded, &msg);
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                EngineEnsureResponse {
                    ok: false,
                    recovered: false,
                    micro_probe_ok: false,
                    micro_probe_status: 422,
                    daemon_epoch: cur_epoch,
                    readiness: InferenceReadiness::Degraded,
                    forced_cpu_track: st.process_supervisor.forced_cpu_track(),
                    consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                    code: Some("INCOMPLETE_SHARDS".into()),
                    message: msg,
                    shard_state: Some(ss.clone()),
                    fenced_peers: Vec::new(),
                },
            );
        }
    }

    let (_, effective_router_port) = resolve_effective_engine_and_router_ports(&engine_dir);
    let probe_base_url = st
        .process_supervisor
        .micro_probe_url_override
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_else(|| format!("http://127.0.0.1:{effective_router_port}"));
    let probe_timeout = Duration::from_secs(
        req.timeout_secs
            .unwrap_or(DEFAULT_MICRO_PROBE_TIMEOUT_SECS)
            .clamp(2, 60),
    );
    let probe_model = catalog_entry
        .as_ref()
        .map(|e| e.id.clone())
        .unwrap_or_else(|| target_model_id.clone());

    // 2. Run initial real 1-token micro-probe unless force_restart / force_cpu was explicitly requested
    let initial_failure: Option<(u16, String)> = if req.force_restart || req.force_cpu {
        Some((0, "forced restart requested".to_string()))
    } else if req.run_micro_probe {
        match run_real_micro_probe(&probe_base_url, &probe_model, probe_timeout).await {
            Ok(200) => {
                st.process_supervisor
                    .consecutive_gpu_faults
                    .store(0, Ordering::SeqCst);
                st.process_supervisor
                    .set_readiness(InferenceReadiness::Ready, "1-token micro-probe healthy");
                emit_readiness_event(st, InferenceReadiness::Ready, "1-token micro-probe healthy");
                return (
                    StatusCode::OK,
                    EngineEnsureResponse {
                        ok: true,
                        recovered: false,
                        micro_probe_ok: true,
                        micro_probe_status: 200,
                        daemon_epoch: cur_epoch,
                        readiness: InferenceReadiness::Ready,
                        forced_cpu_track: st.process_supervisor.forced_cpu_track(),
                        consecutive_gpu_faults: 0,
                        code: None,
                        message: "Inference engine verified healthy via 1-token micro-probe.".into(),
                        shard_state: shard_state_opt,
                        fenced_peers: Vec::new(),
                    },
                );
            }
            Ok(code) => Some((code, format!("unexpected micro-probe status {code}"))),
            Err(e) => Some(e),
        }
    } else {
        None
    };

    // 2b. Never kill/respawn an engine that is actively being reconfigured by the Cluster
    // InferenceOrchestratorActor or is already alive & loading weights (HTTP 503).
    if !req.force_restart && !req.force_cpu {
        let orch_busy = st
            .inference_orchestrator
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|h| {
                let ph = h.snapshot().orchestrator_phase;
                ph.eq_ignore_ascii_case("reconfiguring") || ph.eq_ignore_ascii_case("draining")
            });
        if orch_busy {
            let msg = "Cluster inference topology is already starting/reconfiguring; waiting cleanly without interrupting.";
            st.process_supervisor
                .set_readiness(InferenceReadiness::Loading, msg);
            emit_readiness_event(st, InferenceReadiness::Loading, msg);
            return (
                StatusCode::OK,
                EngineEnsureResponse {
                    ok: true,
                    recovered: false,
                    micro_probe_ok: false,
                    micro_probe_status: 503,
                    daemon_epoch: cur_epoch,
                    readiness: InferenceReadiness::Loading,
                    forced_cpu_track: st.process_supervisor.forced_cpu_track(),
                    consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                    code: Some("RECONFIGURING_IN_PROGRESS".into()),
                    message: msg.into(),
                    shard_state: shard_state_opt,
                    fenced_peers: Vec::new(),
                },
            );
        }

        let (effective_engine_port, _) = resolve_effective_engine_and_router_ports(&engine_dir);
        let has_probe_override = st
            .process_supervisor
            .micro_probe_url_override
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();
        // Guard against killing a live engine that is either loading weights (503) or
        // busy serving an active user prompt on its slot(s) (micro-probe timeout: 0/408/504).
        if !has_probe_override
            && initial_failure
                .as_ref()
                .is_some_and(|(code, _)| matches!(*code, 0 | 408 | 502 | 503 | 504))
        {
            let eng_health_url = format!("http://127.0.0.1:{effective_engine_port}/health");
            let eng_health_status = match reqwest::Client::builder()
                .timeout(Duration::from_secs(2))
                .build()
            {
                Ok(c) => match c.get(&eng_health_url).send().await {
                    Ok(r) => Some(r.status()),
                    Err(_) => None,
                },
                Err(_) => None,
            };
            if let Some(status) = eng_health_status {
                if status.is_success() {
                    let msg = "Inference engine /health is HTTP 200 (busy serving an active request); avoiding disruptive restart.";
                    st.process_supervisor
                        .set_readiness(InferenceReadiness::Ready, msg);
                    emit_readiness_event(st, InferenceReadiness::Ready, msg);
                    return (
                        StatusCode::OK,
                        EngineEnsureResponse {
                            ok: true,
                            recovered: false,
                            micro_probe_ok: true,
                            micro_probe_status: 200,
                            daemon_epoch: cur_epoch,
                            readiness: InferenceReadiness::Ready,
                            forced_cpu_track: st.process_supervisor.forced_cpu_track(),
                            consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                            code: Some("ENGINE_BUSY_HEALTHY".into()),
                            message: msg.into(),
                            shard_state: shard_state_opt,
                            fenced_peers: Vec::new(),
                        },
                    );
                }
                if status == StatusCode::SERVICE_UNAVAILABLE {
                    let msg = "Inference engine is alive and still loading model weights; avoiding redundant restart.";
                    st.process_supervisor
                        .set_readiness(InferenceReadiness::Loading, msg);
                    emit_readiness_event(st, InferenceReadiness::Loading, msg);
                    return (
                        StatusCode::OK,
                        EngineEnsureResponse {
                            ok: true,
                            recovered: false,
                            micro_probe_ok: false,
                            micro_probe_status: 503,
                            daemon_epoch: cur_epoch,
                            readiness: InferenceReadiness::Loading,
                            forced_cpu_track: st.process_supervisor.forced_cpu_track(),
                            consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                            code: Some("ENGINE_LOADING".into()),
                            message: msg.into(),
                            shard_state: shard_state_opt,
                            fenced_peers: Vec::new(),
                        },
                    );
                }
            }
        }
    }

    // 3. Recovery path: micro-probe failed (HTTP 500, transport error, timeout) or forceRestart=true
    st.process_supervisor
        .set_readiness(InferenceReadiness::Loading, "Self-Heal restarting inference stack...");
    emit_readiness_event(
        st,
        InferenceReadiness::Loading,
        "Self-Heal restarting inference stack...",
    );

    // 3a. On ClusterServer: fence dead/expired RPC workers before respawning `oflo-engine`
    let mut fenced_peers: Vec<String> = Vec::new();
    if role == ConnectivityRole::ClusterServer {
        let now = Utc::now();
        let expired = st.lease_registry.reap_expired(now);
        for node_id in expired {
            fenced_peers.push(node_id);
        }
        // Also fence any non-local active worker that is in Error/Offline phase so it cannot poison respawn.
        for rec in st.lease_registry.active_leases(now) {
            if rec.node_id != st.node_id
                && matches!(
                    rec.capability.worker_phase,
                    crate::cluster::models::WorkerPhase::Error
                )
            {
                let _ = st.lease_registry.release_lease(
                    &rec.node_id,
                    None,
                    "self_heal_fenced_error_worker",
                    now,
                );
                if !fenced_peers.contains(&rec.node_id) {
                    fenced_peers.push(rec.node_id);
                }
            }
        }
        if !fenced_peers.is_empty() {
            let _ = st.lease_registry.advance_epoch();
        }
    }

    // 3b. Escalate to `--force-track cpu` ONLY after 2 consecutive verified local GPU faults
    // (never escalate to CPU merely because a cluster RPC peer was fenced or engine returned 503).
    let is_transient_503 = initial_failure.as_ref().is_some_and(|(code, _)| *code == 503);
    let skipped_fault_bump_for_fence = !fenced_peers.is_empty() && !is_transient_503;
    let prev_faults = if req.force_cpu {
        GPU_FAULT_CPU_ESCALATION_THRESHOLD
    } else if !st.process_supervisor.forced_cpu_track()
        && !is_transient_503
        && fenced_peers.is_empty()
    {
        st.process_supervisor
            .consecutive_gpu_faults
            .fetch_add(1, Ordering::SeqCst)
            + 1
    } else {
        st.process_supervisor.consecutive_gpu_faults()
    };
    let use_cpu_track = req.force_cpu
        || st.process_supervisor.forced_cpu_track()
        || prev_faults >= GPU_FAULT_CPU_ESCALATION_THRESHOLD;
    if use_cpu_track {
        st.process_supervisor
            .forced_cpu_track
            .store(true, Ordering::SeqCst);
    }

    // 3c. Kill & respawn `oflo-engine :11436` + `jstack-router :11434` via Job Object, bumping daemon_epoch
    let next_epoch = st.process_supervisor.bump_daemon_epoch();
    let respawn_hook = st
        .process_supervisor
        .respawn_hook_override
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    let respawn_res = if let Some(hook) = respawn_hook {
        hook(use_cpu_track, next_epoch).await
    } else {
        respawn_inference_stack_via_job_object(
            st,
            &cfg,
            catalog_entry.as_ref(),
            resolved_model.model_ref.as_deref(),
            &target_model_id,
            use_cpu_track,
            next_epoch,
            !fenced_peers.is_empty(),
        )
        .await
    };

    if let Err(err) = respawn_res {
        let msg = format!(
            "Self-Heal respawn failed (prior failure: {}): {err}",
            initial_failure
                .as_ref()
                .map(|(_, m)| m.as_str())
                .unwrap_or("none")
        );
        st.process_supervisor
            .set_readiness(InferenceReadiness::Degraded, &msg);
        emit_readiness_event(st, InferenceReadiness::Degraded, &msg);
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            EngineEnsureResponse {
                ok: false,
                recovered: false,
                micro_probe_ok: false,
                micro_probe_status: initial_failure.map(|(c, _)| c).unwrap_or(503),
                daemon_epoch: next_epoch,
                readiness: InferenceReadiness::Degraded,
                forced_cpu_track: use_cpu_track,
                consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                code: Some("RESPAWN_FAILED".into()),
                message: msg,
                shard_state: shard_state_opt,
                fenced_peers,
            },
        );
    }

    // 4. Post-recovery verification: return `ok: true` ONLY if the post-recovery 1-token micro-probe passes!
    match run_real_micro_probe(&probe_base_url, &probe_model, probe_timeout).await {
        Ok(200) => {
            if !use_cpu_track {
                st.process_supervisor
                    .consecutive_gpu_faults
                    .store(0, Ordering::SeqCst);
            }
            let msg = if use_cpu_track {
                "Self-Heal recovered inference on --force-track cpu (post-recovery 1-token micro-probe HTTP 200)."
                    .to_string()
            } else {
                "Self-Heal recovered inference stack (post-recovery 1-token micro-probe HTTP 200)."
                    .to_string()
            };
            st.process_supervisor
                .set_readiness(InferenceReadiness::Ready, &msg);
            emit_readiness_event(st, InferenceReadiness::Ready, &msg);
            (
                StatusCode::OK,
                EngineEnsureResponse {
                    ok: true,
                    recovered: true,
                    micro_probe_ok: true,
                    micro_probe_status: 200,
                    daemon_epoch: next_epoch,
                    readiness: InferenceReadiness::Ready,
                    forced_cpu_track: use_cpu_track,
                    consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                    code: None,
                    message: msg,
                    shard_state: shard_state_opt,
                    fenced_peers,
                },
            )
        }
        Ok(code) => {
            let msg = format!(
                "Self-Heal restarted stack (epoch {next_epoch}), but post-recovery micro-probe returned HTTP {code}."
            );
            st.process_supervisor
                .set_readiness(InferenceReadiness::Degraded, &msg);
            emit_readiness_event(st, InferenceReadiness::Degraded, &msg);
            (
                StatusCode::SERVICE_UNAVAILABLE,
                EngineEnsureResponse {
                    ok: false,
                    recovered: false,
                    micro_probe_ok: false,
                    micro_probe_status: code,
                    daemon_epoch: next_epoch,
                    readiness: InferenceReadiness::Degraded,
                    forced_cpu_track: use_cpu_track,
                    consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                    code: Some("POST_RECOVERY_PROBE_FAILED".into()),
                    message: msg,
                    shard_state: shard_state_opt,
                    fenced_peers,
                },
            )
        }
        Err((code, err)) => {
            if skipped_fault_bump_for_fence
                && !use_cpu_track
                && code == 500
                && !st.process_supervisor.forced_cpu_track()
            {
                // Even after fencing the dead RPC peer, the local engine still returned HTTP 500:
                // record this as 1 verified local GPU fault so a subsequent local 500 can escalate.
                st.process_supervisor
                    .consecutive_gpu_faults
                    .fetch_add(1, Ordering::SeqCst);
            }
            let msg = format!(
                "Self-Heal restarted stack (epoch {next_epoch}), but post-recovery micro-probe failed: {err}"
            );
            st.process_supervisor
                .set_readiness(InferenceReadiness::Degraded, &msg);
            emit_readiness_event(st, InferenceReadiness::Degraded, &msg);
            (
                StatusCode::SERVICE_UNAVAILABLE,
                EngineEnsureResponse {
                    ok: false,
                    recovered: false,
                    micro_probe_ok: false,
                    micro_probe_status: code,
                    daemon_epoch: next_epoch,
                    readiness: InferenceReadiness::Degraded,
                    forced_cpu_track: use_cpu_track,
                    consecutive_gpu_faults: st.process_supervisor.consecutive_gpu_faults(),
                    code: Some("POST_RECOVERY_PROBE_FAILED".into()),
                    message: msg,
                    shard_state: shard_state_opt,
                    fenced_peers,
                },
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn respawn_inference_stack_via_job_object(
    st: &Arc<ClusterSupervisorState>,
    cfg: &OfloConfig,
    catalog_entry: Option<&UnifiedModelEntry>,
    resolved_model_ref: Option<&str>,
    target_model_id: &str,
    force_cpu_track: bool,
    daemon_epoch: u64,
    strip_rpc_peers: bool,
) -> Result<(u32, u32), String> {
    let state_dir = st.config_store.state_dir().to_path_buf();
    let engine_dir = st.config_store.resolve_engine_dir();
    let repo_root = st.config_store.resolve_repo_root();

    let model_ref = resolved_model_ref
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            catalog_entry
                .map(|e| e.primary_path.as_str())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| cfg.active_model.gguf_paths.first().map(String::as_str))
        .or((!target_model_id.is_empty()).then_some(target_model_id))
        .ok_or_else(|| "No active complete GGUF model configured to launch oflo-engine.".to_string())?;

    let opts = EnginePlanOptions {
        engine_dir_override: Some(engine_dir.clone()),
        repo_root_override: Some(repo_root.clone()),
        dry_run: false,
        ..EnginePlanOptions::default()
    };
    let mut plan = build_engine_plan_with_options(cfg, model_ref, None, &st.catalog, &opts)?;

    if force_cpu_track {
        if let Some(obj) = plan.engine_config.as_object_mut() {
            obj.insert("forceTrack".into(), json!("cpu"));
        }
    }
    if strip_rpc_peers {
        if let Some(obj) = plan.engine_config.as_object_mut() {
            obj.remove("rpcEndpoints");
        }
    }
    let _ = engine::write_engine_config_with_backup(&plan.engine_config_path, &plan.engine_config);

    let engine_exe = resolve_oflo_engine_exe(&engine_dir).ok_or_else(|| {
        format!(
            "oflo-engine executable not found under {} or rust/bin",
            engine_dir.display()
        )
    })?;
    let router_exe = engine::resolve_binary("jstack-router", &state_dir, &engine_dir, Some(&repo_root))
        .ok_or_else(|| "jstack-router executable not found".to_string())?;

    // Terminate previous Job Object children cleanly before respawning
    st.process_supervisor.stop_inference_children();
    tokio::time::sleep(Duration::from_millis(300)).await;

    let engine_guard = spawn_oflo_engine_with_job(
        &state_dir,
        &engine_exe,
        &plan.engine_config,
        DEFAULT_ENGINE_HOST,
        plan.engine_port,
        &plan.primary_model_path,
    )?;
    let engine_pid = engine_guard.pid();
    st.process_supervisor.attach_engine_child(engine_guard);

    // Spawn `jstack-router` IMMEDIATELY in hold-queue mode BEFORE waiting for `oflo-engine /health`
    // so remote cluster clients never see "Remote inference router offline" (ECONNREFUSED) during load!
    let router_guard = spawn_jstack_router_with_job(
        &state_dir,
        &router_exe,
        &plan.engine_config_path,
        &plan.router_host,
        plan.router_port,
        DEFAULT_ENGINE_HOST,
        plan.engine_port,
        daemon_epoch,
    )?;
    let router_pid = router_guard.pid();
    st.process_supervisor.attach_router_child(router_guard);

    let router_health_url = format!("http://127.0.0.1:{}/v1/health", plan.router_port);
    let r_healthy = engine::wait_for_health_or_exit(
        &router_health_url,
        Some(router_pid),
        Duration::from_secs(15),
    )
    .await?;
    if !r_healthy {
        st.process_supervisor.stop_inference_children();
        return Err(format!(
            "jstack-router (PID {router_pid}) failed /v1/health at {router_health_url} within 15s"
        ));
    }

    let router_reconf_url = format!(
        "http://127.0.0.1:{}/internal/cluster/reconfiguring",
        plan.router_port
    );
    if let Ok(cli) = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        let _ = cli
            .post(&router_reconf_url)
            .json(&json!({ "rpcReconfiguring": true, "holdTimeoutMs": 95_000_u64 }))
            .send()
            .await;
    }

    let engine_health_url = format!("http://127.0.0.1:{}/health", plan.engine_port);
    let healthy = engine::wait_for_health_or_exit(
        &engine_health_url,
        Some(engine_pid),
        Duration::from_secs(90),
    )
    .await?;
    if let Ok(cli) = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
    {
        let _ = cli
            .post(&router_reconf_url)
            .json(&json!({ "rpcReconfiguring": false, "holdTimeoutMs": 95_000_u64 }))
            .send()
            .await;
    }
    if !healthy {
        st.process_supervisor.stop_inference_children();
        return Err(format!(
            "oflo-engine (PID {engine_pid}) failed /health at {engine_health_url} within 90s"
        ));
    }

    Ok((engine_pid, router_pid))
}

pub fn emit_readiness_event(
    st: &ClusterSupervisorState,
    readiness: InferenceReadiness,
    detail: &str,
) {
    let ver = st.event_hub.next_version();
    st.event_hub.publish(ControlPlaneEvent::ReadinessChanged {
        state_version: ver,
        daemon_epoch: st.process_supervisor.daemon_epoch(),
        inference_readiness: readiness,
        readiness_detail: detail.to_string(),
        forced_cpu_track: st.process_supervisor.forced_cpu_track(),
    });
}

// ============================================================================
// Per-Connection LanAddressPolicy Middleware (Rejects 100.64/10 + WAN with 403)
// ============================================================================

pub async fn lan_address_policy_middleware(
    State(st): State<Arc<ClusterSupervisorState>>,
    req: Request,
    next: Next,
) -> Response {
    // `/pair/claim` enforces its own LAN-permissive `LanAddressPolicy` so a Standalone node
    // can still be paired on a private LAN before switching roles.
    if req.uri().path() == "/pair/claim" {
        return next.run(req).await;
    }
    if let Some(ConnectInfo(addr)) = req.extensions().get::<ConnectInfo<SocketAddr>>() {
        let cfg = st.config_store.load();
        let role = cfg.effective_connectivity_role();
        let policy = if role.binds_lan() {
            LanAddressPolicy {
                allow_lan_peers: true,
                allow_wired_link_local: crate::config::allows_wired_link_local(&cfg)
                    || st.has_physical_wired_link_local_nic(),
            }
        } else {
            // Standalone accepts loopback only; LAN/Tailscale/WAN peers get 403 even if reachable.
            LanAddressPolicy::loopback_only()
        };
        if let Err(resp) = policy.check_http_peer(addr.ip()) {
            let norm = lan_policy::normalize_ip(addr.ip());
            if !role.binds_lan() && lan_policy::is_rfc1918_lan(norm) {
                return (
                    StatusCode::FORBIDDEN,
                    Json(json!({
                        "ok": false,
                        "error": "remote_node_standalone_mode",
                        "detail": format!(
                            "This Oflo node is in {} (loopback-only) mode and does not accept LAN peers. Switch it to LAN Host or Cluster Server to enable LAN connectivity.",
                            role.display_label()
                        )
                    })),
                )
                    .into_response();
            }
            return resp;
        }
    }
    next.run(req).await
}

fn check_control_plane_auth(
    st: &ClusterSupervisorState,
    remote: SocketAddr,
    headers: &HeaderMap,
) -> Result<(), Response> {
    let cfg = st.config_store.load();
    let role = cfg.effective_connectivity_role();
    let policy = if role.binds_lan() {
        LanAddressPolicy {
            allow_lan_peers: true,
            allow_wired_link_local: crate::config::allows_wired_link_local(&cfg)
                || st.has_physical_wired_link_local_nic(),
        }
    } else {
        LanAddressPolicy::loopback_only()
    };
    let expected = st.config_store.load_secrets().host_auth_token;
    lan_policy::check_policy_oflo_auth(policy, remote.ip(), headers, Some(expected.as_str()))
}

// ============================================================================
// Axum Handlers Mounted on `:11438`
// ============================================================================

/// Native `/pair/claim` handler on `:11438` so pairing works directly against the authoritative
/// Rust daemon without requiring legacy `lan_server.rs`.
pub async fn handle_pair_claim(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    Json(req): Json<crate::models::PairClaimRequest>,
) -> Response {
    let cfg = st.config_store.load();
    let allow_ll = crate::config::allows_wired_link_local(&cfg)
        || st.has_physical_wired_link_local_nic();
    let policy = LanAddressPolicy {
        allow_lan_peers: true,
        allow_wired_link_local: allow_ll,
    };
    if let Err(resp) = policy.check_http_peer(addr.ip()) {
        return resp;
    }
    let bound_port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());
    let result = st.pairing.claim_pin(
        addr.ip(),
        &req.pin,
        &req.client_name,
        DEFAULT_ROUTER_PORT,
        bound_port,
    );
    match result.outcome {
        crate::lan_pairing::PairClaimOutcome::Success => {
            if let Some(payload) = result.response {
                Json(payload).into_response()
            } else {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({ "ok": false, "error": "missing_claim_payload" })),
                )
                    .into_response()
            }
        }
        _ => {
            let status = StatusCode::from_u16(result.status_code).unwrap_or(StatusCode::UNAUTHORIZED);
            (status, Json(json!({ "ok": false, "error": result.error }))).into_response()
        }
    }
}

pub async fn handle_oflo_info(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
) -> Response {
    let cfg = st.config_store.load();
    let allow_ll = crate::config::allows_wired_link_local(&cfg)
        || st.has_physical_wired_link_local_nic();
    let policy = LanAddressPolicy {
        allow_lan_peers: true,
        allow_wired_link_local: allow_ll,
    };
    if let Err(resp) = policy.check_http_peer(addr.ip()) {
        return resp;
    }
    let raw_ips = lan_policy::get_local_cluster_ips(
        cfg.cluster.transport_mode,
        cfg.cluster.preferred_nic_name.as_deref(),
    );
    let lan_ips = lan_policy::filter_advertisable_peer_ips(&raw_ips, allow_ll);
    let gpu = profiler::query_nvidia_smi();
    let bound_port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());
    let info = crate::models::OfloHostInfo {
        app: "Oflo".to_string(),
        host_name: live_os_machine_name(),
        role: cfg.role,
        lan_ips,
        router_port: DEFAULT_ROUTER_PORT,
        monitor_port: bound_port,
        gpu_name: gpu.name,
        vram_total_mb: gpu.vram_total_mb,
        active_model: cfg.active_model.tag,
        slots: cfg.slots.resolved_count,
        pairing_open: st.pairing.is_pairing_open(),
        config_version: cfg.config_version,
    };
    Json(info).into_response()
}

pub async fn handle_routing_get(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let cfg = st.config_store.load();
    Json(cfg.routing).into_response()
}

pub async fn handle_routing_post(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let mut cfg = st.config_store.load();
    if let Some(raw_mode) = body.get("mode").and_then(Value::as_str) {
        let Some(parsed) = crate::models::RoutingMode::parse_loose(raw_mode) else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": format!("Invalid routing mode '{raw_mode}'") })),
            )
                .into_response();
        };
        cfg.routing.mode = parsed;
    }
    if let Some(v) = body.get("autoEscalateOnFailure").and_then(Value::as_bool) {
        cfg.routing.auto_escalate_on_failure = v;
    }
    if let Some(v) = body.get("maxLocalRetries").and_then(Value::as_u64) {
        cfg.routing.max_local_retries = (v as u8).clamp(1, 5);
    }
    if let Some(v) = body.get("zeroLlmAlwaysOn").and_then(Value::as_bool) {
        cfg.routing.zero_llm_always_on = v;
    }
    if let Some(v) = body.get("safeKvPercent").and_then(Value::as_u64) {
        cfg.routing.safe_kv_percent = (v as u8).clamp(50, 95);
    }
    match st.config_store.save(cfg, true) {
        Ok(res) => {
            let ver = st.event_hub.next_version();
            st.event_hub.publish(ControlPlaneEvent::ConfigUpdated {
                state_version: ver,
                connectivity_role: res.config.effective_connectivity_role(),
                active_model_id: res.config.active_model.tag.clone(),
            });
            Json(crate::models::OfloRoutingConfigResponse {
                ok: true,
                message: "Routing configuration updated.".to_string(),
                routing: res.config.routing.clone(),
                config: Some(res.config),
            })
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn handle_training_config_post(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    Json(training): Json<crate::models::TrainingSelectionConfig>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let mut cfg = st.config_store.load();
    cfg.training = training;
    match st.config_store.save(cfg, true) {
        Ok(res) => Json(crate::models::OfloTrainingConfigResponse {
            ok: true,
            message: "Training configuration updated.".to_string(),
            config: Some(res.config),
        })
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

pub async fn handle_control_snapshot(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let snap = build_control_plane_snapshot(&st);
    Json(snap).into_response()
}

pub async fn handle_control_events_sse(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }

    let last_event_id: Option<u64> = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());

    // Subscribe BEFORE building initial snapshot / replay so zero live events are lost between them!
    let rx = st.event_hub.subscribe();
    let initial_events: Vec<ControlPlaneEvent> = match last_event_id {
        Some(id) if id > 0 => match st.event_hub.replay_since(id) {
            Some(missed) if !missed.is_empty() => missed,
            Some(_) => Vec::new(),
            None => {
                // Client is behind the ring buffer: push full fresh snapshot immediately!
                vec![ControlPlaneEvent::Snapshot {
                    snapshot: Box::new(build_control_plane_snapshot(&st)),
                }]
            }
        },
        _ => vec![ControlPlaneEvent::Snapshot {
            snapshot: Box::new(build_control_plane_snapshot(&st)),
        }],
    };

    let init_stream = stream::iter(initial_events.into_iter().map(|ev| Ok::<_, Infallible>(to_sse_event(&ev))));
    let st_live = Arc::clone(&st);
    let live_stream = stream::unfold((rx, st_live), |(mut rx, st_inner)| async move {
        match rx.recv().await {
            Ok(ev) => Some((Ok::<_, Infallible>(to_sse_event(&ev)), (rx, st_inner))),
            Err(broadcast::error::RecvError::Lagged(_)) => {
                let snap = ControlPlaneEvent::Snapshot {
                    snapshot: Box::new(build_control_plane_snapshot(&st_inner)),
                };
                Some((Ok::<_, Infallible>(to_sse_event(&snap)), (rx, st_inner)))
            }
            Err(broadcast::error::RecvError::Closed) => None,
        }
    });

    let combined: Pin<Box<dyn Stream<Item = Result<SseEvent, Infallible>> + Send>> =
        Box::pin(futures_util::StreamExt::chain(init_stream, live_stream));

    Sse::new(combined)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keepalive"),
        )
        .into_response()
}

fn to_sse_event(ev: &ControlPlaneEvent) -> SseEvent {
    let payload = serde_json::to_string(ev).unwrap_or_else(|_| "{}".to_string());
    SseEvent::default()
        .id(ev.state_version().to_string())
        .event(ev.sse_event_name())
        .data(payload)
}

#[derive(Debug, Deserialize, Default)]
pub struct ModelsQuery {
    #[serde(default)]
    pub refresh: Option<String>,
}

pub async fn handle_models_list(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    Query(q): Query<ModelsQuery>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let force = q
        .refresh
        .as_deref()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
    let snap = st.catalog.snapshot(force);
    Json(snap).into_response()
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct ModelsScanBody {
    #[serde(default, alias = "dirs", alias = "model_dirs")]
    model_dirs: Option<Vec<String>>,
}

pub async fn handle_models_scan(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    if !body.is_empty() {
        if let Ok(req) = serde_json::from_slice::<ModelsScanBody>(&body) {
            if let Some(dirs) = req.model_dirs.filter(|d| !d.is_empty()) {
                let mut cfg = st.config_store.load();
                let mut changed = false;
                for raw in dirs {
                    let trimmed = raw.trim();
                    if !trimmed.is_empty()
                        && !cfg
                            .model_dirs
                            .iter()
                            .any(|existing| existing.eq_ignore_ascii_case(trimmed))
                    {
                        cfg.model_dirs.push(trimmed.to_string());
                        changed = true;
                    }
                }
                if changed {
                    let _ = st.config_store.save(cfg, false);
                    let _ = st.catalog.start_watcher();
                }
            }
        }
    }
    let snap = st.catalog.rescan(None, None);
    Json(snap).into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSelectRequest {
    #[serde(
        default,
        alias = "tag",
        alias = "model",
        alias = "modelId",
        alias = "model_id"
    )]
    pub id: String,
    #[serde(
        default,
        alias = "modelPath",
        alias = "primaryPath",
        alias = "ggufPath",
        alias = "model_path"
    )]
    pub path: Option<String>,
    #[serde(default, alias = "restart_engine")]
    pub restart_engine: Option<bool>,
    #[serde(default)]
    pub strata_mode: Option<crate::strata::StrataMode>,
    #[serde(default)]
    pub slot_mode: Option<crate::models::SlotAllocationMode>,
    #[serde(default)]
    pub manual_slots: Option<i32>,
    #[serde(default)]
    pub kv_cache_type: Option<String>,
    #[serde(default)]
    pub context_mode: Option<crate::models::ContextWindowMode>,
    #[serde(default)]
    pub manual_context_tokens: Option<i32>,
}

pub async fn handle_models_select(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    Json(req): Json<ModelSelectRequest>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let needle = if !req.id.trim().is_empty() {
        req.id.trim()
    } else if let Some(ref p) = req.path {
        p.trim()
    } else {
        ""
    };
    if needle.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "model id or path is required" })),
        )
            .into_response();
    }

    let mut discovered_extra_dir: Option<String> = None;
    let entry = st.catalog.find_model(needle, None, None).or_else(|| {
        let p = std::path::Path::new(needle);
        if p.is_file() {
            if let Some(parent) = p.parent() {
                discovered_extra_dir = Some(parent.to_string_lossy().into_owned());
                return st.catalog.find_model(needle, None, Some(parent));
            }
        }
        None
    });
    let Some(model) = entry else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "code": "MODEL_NOT_FOUND", "error": format!("Model '{needle}' not found in GGUF catalog.") })),
        )
            .into_response();
    };

    if !model.shard_state.is_complete() {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "ok": false,
                "code": "INCOMPLETE_SHARDS",
                "error": model.shard_state.diagnostic_summary(),
                "shardState": model.shard_state,
            })),
        )
            .into_response();
    }

    let shard_paths = if model.shard_paths.is_empty() && !model.primary_path.trim().is_empty() {
        vec![model.primary_path.clone()]
    } else {
        model.shard_paths.clone()
    };

    let mut cfg = st.config_store.load();
    if let Some(ref extra_dir) = discovered_extra_dir {
        if !extra_dir.trim().is_empty()
            && !cfg
                .model_dirs
                .iter()
                .any(|d| d.eq_ignore_ascii_case(extra_dir.trim()))
        {
            cfg.model_dirs.push(extra_dir.clone());
        }
    }
    cfg.active_model = crate::models::ActiveModelSelection {
        tag: model.id.clone(),
        digest: String::new(),
        family: model.family.clone(),
        param_size: if model.param_billions > 0.0 {
            format!("{:.1}B", model.param_billions).replace(".0B", "B")
        } else {
            "unknown".to_string()
        },
        quant: model.quant.clone(),
        size_bytes: model.total_bytes as i64,
        native_context_length: model.context_length,
        gguf_paths: shard_paths.clone(),
        capabilities: model.to_legacy_descriptor().capabilities,
        engine_mode: engine::ENGINE_MODE_OFLO_ENGINE.to_string(),
        gguf: model.gguf.clone(),
    };
    if let Some(sm) = req.strata_mode {
        cfg.strata_mode = sm;
    }
    if let Some(mode) = req.slot_mode {
        cfg.slots.mode = mode;
    }
    if let Some(n) = req.manual_slots {
        cfg.slots.manual_count = n.clamp(1, 8);
    }
    if let Some(ref kv) = req.kv_cache_type {
        cfg.slots.kv_cache_type = kv.clone();
    }
    if let Some(cm) = req.context_mode {
        cfg.slots.context_mode = cm;
    }
    if req.manual_context_tokens.is_some() {
        cfg.slots.manual_context_tokens = req.manual_context_tokens;
    }

    let role = cfg.effective_connectivity_role();
    if let Err(e) = st.config_store.save(cfg.clone(), true) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": format!("Failed saving config: {e}") })),
        )
            .into_response();
    }

    // Keep supervisor in-memory state strictly synchronized with persisted `active_model`.
    st.process_supervisor
        .set_active_model(model.id.clone(), model.primary_path.clone(), shard_paths);
    *st.desired_model_tag
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = Some(model.id.clone());
    if discovered_extra_dir.is_some() {
        let _ = st.catalog.start_watcher();
        let _ = st.catalog.rescan(None, None);
    }

    // Reset GPU fault escalation counter when user selects a fresh model
    st.process_supervisor
        .consecutive_gpu_faults
        .store(0, Ordering::SeqCst);
    st.process_supervisor
        .forced_cpu_track
        .store(false, Ordering::SeqCst);

    let ver = st.event_hub.next_version();
    st.event_hub.publish(ControlPlaneEvent::ConfigUpdated {
        state_version: ver,
        connectivity_role: role,
        active_model_id: model.id.clone(),
    });

    if req.restart_engine.unwrap_or(false) && role.owns_local_inference() {
        let (code, ensure_resp) = ensure_engine_with_self_heal(
            &st,
            EngineEnsureRequest {
                run_micro_probe: true,
                force_restart: true,
                force_cpu: false,
                model_id: Some(model.id.clone()),
                timeout_secs: None,
            },
        )
        .await;
        return (
            code,
            Json(json!({
                "ok": ensure_resp.ok,
                "activeModelId": model.id,
                "ensure": ensure_resp,
            })),
        )
            .into_response();
    }

    Json(json!({
        "ok": true,
        "activeModelId": model.id,
        "primaryPath": model.primary_path,
        "shardState": model.shard_state,
        "stateVersion": ver,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelDirsUpdateRequest {
    pub model_dirs: Vec<String>,
}

pub async fn handle_models_dirs_update(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    Json(req): Json<ModelDirsUpdateRequest>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let mut cfg = st.config_store.load();
    cfg.model_dirs = req.model_dirs;
    let role = cfg.effective_connectivity_role();
    if let Err(e) = st.config_store.save(cfg.clone(), true) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response();
    }
    let _ = st.catalog.start_watcher();
    let snap = st.catalog.rescan(None, None);
    let ver = st.event_hub.next_version();
    st.event_hub.publish(ControlPlaneEvent::ConfigUpdated {
        state_version: ver,
        connectivity_role: role,
        active_model_id: cfg.active_model.tag,
    });
    Json(snap).into_response()
}

pub async fn handle_hf_inspect(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    Json(req): Json<HfRepoInspectRequest>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let res = st.hf_downloads.inspect(&req).await;
    let code = if res.ok {
        StatusCode::OK
    } else {
        StatusCode::BAD_GATEWAY
    };
    (code, Json(res)).into_response()
}

pub async fn handle_hf_download_start(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    Json(req): Json<HfDownloadRequest>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    match st.hf_downloads.start_download(req).await {
        Ok(progress) => (StatusCode::ACCEPTED, Json(progress)).into_response(),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": err })),
        )
            .into_response(),
    }
}

pub async fn handle_hf_downloads_list(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let list = st.hf_downloads.list_downloads();
    Json(json!({ "ok": true, "downloads": list })).into_response()
}

pub async fn handle_hf_download_cancel(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    AxPath(job_id): AxPath<String>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    match st.hf_downloads.cancel_download(&job_id) {
        Ok(prog) => Json(json!({ "ok": true, "download": prog })).into_response(),
        Err(err) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": err })),
        )
            .into_response(),
    }
}

pub async fn handle_engine_ensure(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    body: Option<Json<EngineEnsureRequest>>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let req = body.map(|b| b.0).unwrap_or_default();
    let (code, resp) = ensure_engine_with_self_heal(&st, req).await;
    (code, Json(resp)).into_response()
}

pub async fn handle_config_get(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }
    let cfg = st.config_store.load();
    Json(cfg).into_response()
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfigPatchRequest {
    #[serde(default)]
    pub connectivity_role: Option<ConnectivityRole>,
    #[serde(default)]
    pub model_dirs: Option<Vec<String>>,
    #[serde(default)]
    pub strata_mode: Option<crate::strata::StrataMode>,
    #[serde(default)]
    pub routing: Option<crate::models::RoutingConfig>,
    #[serde(default)]
    pub slots: Option<crate::models::SlotConfig>,
    #[serde(default)]
    pub hf_token: Option<String>,
    #[serde(default)]
    pub config: Option<OfloConfig>,
}

pub async fn handle_config_post(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<ClusterSupervisorState>>,
    headers: HeaderMap,
    Json(req): Json<ConfigPatchRequest>,
) -> Response {
    if let Err(resp) = check_control_plane_auth(&st, addr, &headers) {
        return resp;
    }

    if let Some(ref raw_tok) = req.hf_token {
        let mut sec = st.config_store.load_secrets();
        sec.hf_token = raw_tok.trim().to_string();
        let _ = st.config_store.save_secrets(&sec);
    }

    let mut cfg = req.config.unwrap_or_else(|| st.config_store.load());
    if let Some(cr) = req.connectivity_role {
        cfg.set_connectivity_role(cr);
    }
    let mut dirs_changed = false;
    if let Some(dirs) = req.model_dirs {
        cfg.model_dirs = dirs;
        dirs_changed = true;
    }
    if let Some(sm) = req.strata_mode {
        cfg.strata_mode = sm;
    }
    if let Some(routing) = req.routing {
        cfg.routing = routing;
    }
    if let Some(slots) = req.slots {
        cfg.slots = slots;
    }

    match st.config_store.save(cfg, true) {
        Ok(res) => {
            if dirs_changed {
                let _ = st.catalog.start_watcher();
                let _ = st.catalog.rescan(None, None);
            }
            let ver = st.event_hub.next_version();
            st.event_hub.publish(ControlPlaneEvent::ConfigUpdated {
                state_version: ver,
                connectivity_role: res.config.effective_connectivity_role(),
                active_model_id: res.config.active_model.tag.clone(),
            });
            Json(json!({
                "ok": true,
                "changed": res.changed,
                "stateVersion": ver,
                "config": res.config,
                "modelDirs": resolve_configured_model_dirs(&res.config)
                    .into_iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect::<Vec<_>>(),
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::{ClusterNodeCapability, WireLinkClass, WorkerPhase};
    use crate::cluster::supervisor::start_cluster_daemon;
    use crate::config::OfloConfigStore;
    use crate::gguf_catalog::write_test_gguf;
    use crate::lan_pairing::LanPairingManager;
    use crate::server_mode::ServerModeController;
    use axum::routing::post;
    use axum::Router;
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::atomic::AtomicUsize;
    use tempfile::TempDir;

    fn make_test_state(tmp: &TempDir, role: ConnectivityRole) -> Arc<ClusterSupervisorState> {
        let state_dir = tmp.path().join("state");
        let models_dir = tmp.path().join("models");
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::create_dir_all(&models_dir).unwrap();
        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.set_connectivity_role(role);
        cfg.model_dirs = vec![models_dir.to_string_lossy().into_owned()];
        store.save(cfg, false).unwrap();
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&store)));
        let sm = Arc::new(ServerModeController::new(None, None));
        Arc::new(ClusterSupervisorState::new(store, pairing, sm))
    }

    #[tokio::test]
    async fn self_heal_returns_422_on_incomplete_shards_without_respawning() {
        let tmp = TempDir::new().unwrap();
        let st = make_test_state(&tmp, ConnectivityRole::Standalone);
        let models_dir = tmp.path().join("models");

        // Write 2 of 4 shards (incomplete!)
        for idx in 1u16..=2 {
            write_test_gguf(
                &models_dir.join(format!("BigModel-IQ1_S-{idx:05}-of-00004.gguf")),
                "deepseek2",
                Some(idx - 1),
                Some(4),
                &[(&format!("blk.{idx}.attn_q.weight"), &[128, 128])],
            );
        }
        st.catalog.rescan(Some(16_384), None);

        let mut cfg = st.config_store.load();
        cfg.active_model.tag = "BigModel-IQ1_S".into();
        st.config_store.save(cfg, false).unwrap();

        let respawn_calls = Arc::new(AtomicUsize::new(0));
        let rc = Arc::clone(&respawn_calls);
        *st.process_supervisor.respawn_hook_override.lock().unwrap() = Some(Arc::new(move |_, _| {
            rc.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { Ok((111, 222)) })
        }));

        let (code, resp) = ensure_engine_with_self_heal(&st, EngineEnsureRequest::default()).await;
        assert_eq!(code, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(!resp.ok);
        assert_eq!(resp.code.as_deref(), Some("INCOMPLETE_SHARDS"));
        assert_eq!(
            respawn_calls.load(Ordering::SeqCst),
            0,
            "incomplete shards must NEVER trigger engine respawn crash-loop"
        );
    }

    #[tokio::test]
    async fn self_heal_catches_http_500_fences_dead_rpc_escalates_cpu_and_verifies_post_probe() {
        let tmp = TempDir::new().unwrap();
        let st = make_test_state(&tmp, ConnectivityRole::ClusterServer);
        let models_dir = tmp.path().join("models");
        write_test_gguf(
            &models_dir.join("HealthyDense-Q4_K_M.gguf"),
            "llama",
            None,
            None,
            &[("blk.0.attn_q.weight", &[256, 256])],
        );
        st.catalog.rescan(Some(16_384), None);
        let mut cfg = st.config_store.load();
        cfg.active_model.tag = "HealthyDense-Q4_K_M".into();
        st.config_store.save(cfg, false).unwrap();

        // Register a dead/Error RPC worker peer on ClusterServer
        let mut bad_cap = ClusterNodeCapability {
            node_id: "worker-dead-1".into(),
            host_name: "worker-1".into(),
            role: "host".into(),
            preferred_ip: "192.168.1.55".into(),
            link_class: WireLinkClass::EthernetSwitch,
            online: true,
            contribute_hardware: true,
            worker_phase: WorkerPhase::Error,
            ..Default::default()
        };
        bad_cap.vram_total_mb = 16_384;
        st.lease_registry
            .upsert_heartbeat(Utc::now(), bad_cap, None, None)
            .unwrap();

        // Mock /v1/chat/completions: returns 500 on calls 1, 2, 3; then 200 on call 4 (after CPU escalation!)
        let probe_calls = Arc::new(AtomicUsize::new(0));
        let pc = Arc::clone(&probe_calls);
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let pc = Arc::clone(&pc);
                async move {
                    let n = pc.fetch_add(1, Ordering::SeqCst) + 1;
                    if n <= 3 {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({ "error": "OFLO_ERR_INTERNAL: GPU fault" })),
                        )
                    } else {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "probe-ok",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]
                            })),
                        )
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        *st.process_supervisor.micro_probe_url_override.lock().unwrap() =
            Some(format!("http://{mock_addr}"));
        let seen_cpu_flags = Arc::new(Mutex::new(Vec::<bool>::new()));
        let sf = Arc::clone(&seen_cpu_flags);
        *st.process_supervisor.respawn_hook_override.lock().unwrap() =
            Some(Arc::new(move |force_cpu, _epoch| {
                sf.lock().unwrap().push(force_cpu);
                Box::pin(async { Ok((1001, 1002)) })
            }));

        // Attempt 1: probe #1=500 -> fences worker-dead-1 -> respawn(cpu=false) -> probe #2=500 -> returns ok=false (503)!
        let (code1, resp1) = ensure_engine_with_self_heal(&st, EngineEnsureRequest::default()).await;
        assert_eq!(code1, StatusCode::SERVICE_UNAVAILABLE);
        assert!(!resp1.ok, "must NEVER claim ok=true when post-recovery probe fails");
        assert!(!resp1.forced_cpu_track);
        assert!(resp1.fenced_peers.contains(&"worker-dead-1".to_string()));
        assert_eq!(resp1.consecutive_gpu_faults, 1);

        // Attempt 2: probe #3=500 -> 2nd consecutive GPU fault -> escalates respawn(cpu=true) -> probe #4=200 -> returns ok=true!
        let (code2, resp2) = ensure_engine_with_self_heal(&st, EngineEnsureRequest::default()).await;
        assert_eq!(code2, StatusCode::OK);
        assert!(resp2.ok);
        assert!(resp2.recovered);
        assert!(resp2.micro_probe_ok);
        assert!(resp2.forced_cpu_track, "must escalate to --force-track cpu on 2nd consecutive GPU fault");
        assert_eq!(*seen_cpu_flags.lock().unwrap(), vec![false, true]);
    }

    #[tokio::test]
    async fn control_plane_snapshot_and_sse_last_event_id_resync_over_http() {
        let tmp = TempDir::new().unwrap();
        let st = make_test_state(&tmp, ConnectivityRole::Standalone);
        let (addr, shutdown_tx, handle) =
            start_cluster_daemon(Arc::clone(&st), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();

        let http = reqwest::Client::new();
        let snap: ControlPlaneSnapshot = http
            .get(format!("http://{addr}/oflo/control/snapshot"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(snap.control_online);
        assert!(snap.owns_local_inference);
        assert_eq!(snap.connectivity_role, ConnectivityRole::Standalone);
        assert_ne!(snap.machine_name, "ServerPC");

        // Verify SSE /oflo/events emits initial snapshot with id & event headers
        let mut sse_resp = http
            .get(format!("http://{addr}/oflo/events"))
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), 200);
        let first_chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let text = String::from_utf8_lossy(&first_chunk);
        assert!(text.contains("event: snapshot"), "got SSE chunk: {text}");
        assert!(text.contains("id: "), "missing SSE id in: {text}");
        drop(sse_resp);

        // Publish a live event, then reconnect with Last-Event-ID = 1 and verify replay resync!
        let v_live = st.event_hub.next_version();
        st.event_hub.publish(ControlPlaneEvent::CatalogUpdated {
            state_version: v_live,
            catalog_version: 2,
            models: Vec::new(),
        });
        let mut sse_resync = http
            .get(format!("http://{addr}/oflo/events"))
            .header("Last-Event-ID", "1")
            .send()
            .await
            .unwrap();
        assert_eq!(sse_resync.status(), 200);
        let resync_chunk = tokio::time::timeout(Duration::from_secs(3), sse_resync.chunk())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let resync_text = String::from_utf8_lossy(&resync_chunk);
        assert!(
            resync_text.contains("event: catalog_updated"),
            "expected replayed catalog_updated event, got: {resync_text}"
        );
        drop(sse_resync);
        drop(http);

        let _ = shutdown_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(5), handle).await;
    }

    #[test]
    fn lan_address_policy_rejects_tailscale_and_wan_allows_rfc1918_and_wired_link_local() {
        let lan_pol = LanAddressPolicy::private_lan_and_direct_ethernet();
        assert!(lan_pol.permits_peer_ip("127.0.0.1".parse().unwrap()));
        assert!(lan_pol.permits_peer_ip("192.168.0.101".parse().unwrap()));
        assert!(lan_pol.permits_peer_ip("10.0.0.5".parse().unwrap()));
        assert!(lan_pol.permits_peer_ip("169.254.42.9".parse().unwrap()));
        assert!(!lan_pol.permits_peer_ip("100.64.1.2".parse().unwrap()));
        assert!(!lan_pol.permits_peer_ip("100.127.255.1".parse().unwrap()));
        assert!(!lan_pol.permits_peer_ip("8.8.8.8".parse().unwrap()));

        let lo_pol = LanAddressPolicy::loopback_only();
        assert!(lo_pol.permits_peer_ip("127.0.0.1".parse().unwrap()));
        assert!(!lo_pol.permits_peer_ip("192.168.0.101".parse().unwrap()));
        assert!(!lo_pol.permits_peer_ip("100.64.1.2".parse().unwrap()));
    }

    #[tokio::test]
    async fn models_use_persists_active_gguf_and_engine_ensure_resolves_after_kill() {
        let tmp = TempDir::new().unwrap();
        let st = make_test_state(&tmp, ConnectivityRole::Standalone);
        let models_dir = tmp.path().join("models");
        let gguf_path = models_dir.join("StandaloneTest-Q4_K_M.gguf");
        write_test_gguf(
            &gguf_path,
            "qwen2",
            None,
            None,
            &[("blk.0.attn_q.weight", &[256, 256])],
        );

        // Also place a second model OUTSIDE configured model_dirs to test direct modelPath selection.
        let external_dir = tmp.path().join("external-drop");
        let external_gguf = external_dir.join("ExternalDrop-Q4_K_M.gguf");
        write_test_gguf(
            &external_gguf,
            "llama",
            None,
            None,
            &[("blk.0.attn_q.weight", &[128, 128])],
        );

        let (addr, shutdown_tx, handle) =
            start_cluster_daemon(Arc::clone(&st), IpAddr::V4(Ipv4Addr::LOCALHOST), 0)
                .await
                .unwrap();

        // Mock router: first probe returns 503 (simulating killed oflo-engine.exe),
        // post-respawn probe returns 200 OK.
        let probe_calls = Arc::new(AtomicUsize::new(0));
        let pc = Arc::clone(&probe_calls);
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let pc = Arc::clone(&pc);
                async move {
                    let n = pc.fetch_add(1, Ordering::SeqCst) + 1;
                    if n % 2 == 1 {
                        (
                            StatusCode::SERVICE_UNAVAILABLE,
                            Json(json!({ "error": "engine connection refused" })),
                        )
                    } else {
                        (
                            StatusCode::OK,
                            Json(json!({
                                "id": "probe-recovered",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]
                            })),
                        )
                    }
                }
            }),
        );
        let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_app).await;
        });
        *st.process_supervisor.micro_probe_url_override.lock().unwrap() =
            Some(format!("http://{mock_addr}"));
        let respawn_epochs = Arc::new(Mutex::new(Vec::<u64>::new()));
        let re = Arc::clone(&respawn_epochs);
        *st.process_supervisor.respawn_hook_override.lock().unwrap() =
            Some(Arc::new(move |_force_cpu, epoch| {
                re.lock().unwrap().push(epoch);
                Box::pin(async { Ok((41001, 41002)) })
            }));

        let http = reqwest::Client::new();

        // 1. Scan models -> finds StandaloneTest-Q4_K_M
        let scan_resp: Value = http
            .post(format!("http://{addr}/oflo/models/scan"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let models_arr = scan_resp["models"].as_array().unwrap();
        assert_eq!(models_arr.len(), 1);
        assert_eq!(models_arr[0]["id"], "StandaloneTest-Q4_K_M");

        // 2. POST /oflo/models/use with restartEngine=false
        let use_resp: Value = http
            .post(format!("http://{addr}/oflo/models/use"))
            .json(&json!({ "id": "StandaloneTest-Q4_K_M", "restartEngine": false }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(use_resp["ok"], true);
        assert_eq!(use_resp["activeModelId"], "StandaloneTest-Q4_K_M");

        // 3. Verify resolver sees exact GGUF path on disk (never "No active complete GGUF model")
        let resolved = resolve_active_model_for_ensure(
            &st,
            &st.config_store.load(),
            None,
            &tmp.path().join("engine"),
        );
        assert_eq!(resolved.model_id, "StandaloneTest-Q4_K_M");
        assert_eq!(
            resolved.model_ref.as_deref(),
            Some(gguf_path.to_string_lossy().as_ref())
        );
        assert!(resolved.shard_state.as_ref().is_some_and(|s| s.is_complete()));

        // 4. Simulate killed oflo-engine.exe -> POST /oflo/engine/ensure { "runMicroProbe": true }
        let ensure_resp = http
            .post(format!("http://{addr}/oflo/engine/ensure"))
            .json(&json!({ "runMicroProbe": true }))
            .send()
            .await
            .unwrap();
        assert_eq!(ensure_resp.status(), 200);
        let ensure_json: EngineEnsureResponse = ensure_resp.json().await.unwrap();
        assert!(ensure_json.ok);
        assert!(ensure_json.recovered);
        assert!(ensure_json.micro_probe_ok);
        assert_eq!(ensure_json.daemon_epoch, 2);

        // 5. Direct modelPath selection outside configured modelDirs auto-registers dir and resolves cleanly
        let ext_use = http
            .post(format!("http://{addr}/oflo/models/use"))
            .json(&json!({ "modelPath": external_gguf.to_string_lossy(), "restartEngine": false }))
            .send()
            .await
            .unwrap();
        assert_eq!(ext_use.status(), 200);
        let resolved_ext = resolve_active_model_for_ensure(
            &st,
            &st.config_store.load(),
            None,
            &tmp.path().join("engine"),
        );
        assert_eq!(resolved_ext.model_id, "ExternalDrop-Q4_K_M");
        assert_eq!(
            resolved_ext.model_ref.as_deref(),
            Some(external_gguf.to_string_lossy().as_ref())
        );

        drop(http);
        let _ = shutdown_tx.send(());
        let _ = tokio::time::timeout(Duration::from_secs(5), handle).await;
    }

    #[test]
    fn tolerant_config_parse_preserves_connectivity_role_and_single_string_model_dirs() {
        let raw = r#"{
            "connectivityRole": "Standalone",
            "modelDirs": "C:\\Models\\SingleDir",
            "role": "Standalone"
        }"#;
        let parsed = crate::config::parse_oflo_config_tolerant(raw.as_bytes()).unwrap();
        assert_eq!(parsed.effective_connectivity_role(), ConnectivityRole::Standalone);
        assert_eq!(parsed.model_dirs, vec![r"C:\Models\SingleDir".to_string()]);
    }
}
