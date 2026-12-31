use crate::cluster::models::ContributingGpuNode;
use crate::cluster::profiler;
use crate::cluster::supervisor::{build_cluster_router, ClusterSupervisorState};
use crate::config::{write_atomic, OfloConfigStore};
use crate::lan_pairing::{constant_time_eq, LanPairingManager, PairClaimOutcome};
use crate::lan_policy;
use crate::models::{
    EngineApplyResult, GpuInfo, ModelPullState, OfloApplyModelRequest, OfloApplySlotsRequest,
    OfloConfig, OfloHostInfo, OfloModelPullRequest, OfloModelPullStartResponse, OfloModelsResponse,
    OfloRevokeResponse, OfloRoutingConfigResponse, OfloTrainingConfigResponse, OllamaModelInfo,
    PairClaimRequest, PauseForQueryState, RoutingMode, ServerModeActionRequest,
    ServerModeApplyRequest, ServerModeLevel, StatsSnapshot, TelemetryEvent,
    TrainingSelectionConfig, TrainingStatus,
};
use crate::ollama::OllamaCatalogService;
use crate::schedule::{ScheduleAction, ScheduleSupervisor};
use crate::server_mode::ServerModeController;
use crate::strata;
use crate::telemetry::TelemetryStore;
use crate::training_advisor::{self, TrainingAdvisorInput, TrainingAdvisorModelInfo};
use axum::extract::{ConnectInfo, Query, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, Duration, Local, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub const DEFAULT_LAN_PORT: u16 = 11435;
const MAX_SAMPLE_BODY_BYTES: usize = 64 * 1024;
const STALE_LOCK_GRACE_SECS: i64 = 15;
const LLAMA_CRASH_LOOP_WINDOW_SECS: i64 = 600;
const LLAMA_CRASH_LOOP_THRESHOLD: usize = 3;

#[derive(Debug, Clone)]
pub struct TrainingLockState {
    pub active_locked: bool,
    pub pid_alive: bool,
    pub live_pid: u32,
    pub paused_for_query: bool,
    pub reason: String,
}

#[derive(Debug, Default)]
pub struct InferenceWatchdogState {
    pub consecutive_failures: u32,
    pub recovery_attempt: u32,
    pub llama_failure_timestamps: VecDeque<DateTime<Utc>>,
    pub next_recovery_allowed_utc: Option<DateTime<Utc>>,
    pub last_action: String,
    pub failed_over_to_ollama: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchdogRecoveryDecision {
    Healthy,
    WaitMoreFailures,
    BackoffActive,
    RecoverEnsure,
    FailoverToOllama,
}

impl InferenceWatchdogState {
    pub fn compute_backoff_secs(attempt: u32) -> i64 {
        match attempt {
            0 | 1 => 10,
            2 => 30,
            _ => 60,
        }
    }

    pub fn tick(
        &mut self,
        engine_mode: &str,
        probe_healthy: bool,
        now: DateTime<Utc>,
    ) -> WatchdogRecoveryDecision {
        if probe_healthy {
            self.consecutive_failures = 0;
            self.recovery_attempt = 0;
            self.next_recovery_allowed_utc = None;
            return WatchdogRecoveryDecision::Healthy;
        }
        self.consecutive_failures += 1;
        if self.consecutive_failures < 2 {
            return WatchdogRecoveryDecision::WaitMoreFailures;
        }
        if self.next_recovery_allowed_utc.is_some_and(|next| now < next) {
            return WatchdogRecoveryDecision::BackoffActive;
        }

        self.recovery_attempt += 1;
        let backoff = Self::compute_backoff_secs(self.recovery_attempt);
        self.next_recovery_allowed_utc = Some(now + Duration::seconds(backoff));

        if engine_mode.eq_ignore_ascii_case("llama-server") {
            let cutoff = now - Duration::seconds(LLAMA_CRASH_LOOP_WINDOW_SECS);
            while let Some(&front) = self.llama_failure_timestamps.front() {
                if front < cutoff {
                    self.llama_failure_timestamps.pop_front();
                } else {
                    break;
                }
            }
            self.llama_failure_timestamps.push_back(now);
            if self.llama_failure_timestamps.len() >= LLAMA_CRASH_LOOP_THRESHOLD {
                self.llama_failure_timestamps.clear();
                self.failed_over_to_ollama = true;
                self.consecutive_failures = 0;
                self.last_action = "--engine ollama".to_string();
                return WatchdogRecoveryDecision::FailoverToOllama;
            }
        }

        self.last_action = "--ensure".to_string();
        WatchdogRecoveryDecision::RecoverEnsure
    }
}

pub struct LanServerState {
    pub store: Arc<TelemetryStore>,
    pub config_store: Arc<OfloConfigStore>,
    pub pairing: Arc<LanPairingManager>,
    pub catalog: Arc<OllamaCatalogService>,
    pub server_mode: Arc<ServerModeController>,
    pub cluster_supervisor: Arc<ClusterSupervisorState>,
    pub bound_port: Mutex<u16>,
    pub latest_gpu: Mutex<GpuInfo>,
    pub latest_models: Mutex<Vec<OllamaModelInfo>>,
    pub ollama_online: Mutex<bool>,
    pub launched_train_pid: Mutex<u32>,
    pub stale_lock_first_observed: Mutex<Option<DateTime<Utc>>>,
    pub watchdog: Mutex<InferenceWatchdogState>,
    pub schedule_supervisor: Mutex<ScheduleSupervisor>,
    pub training_state_dir_override: Option<PathBuf>,
    pub pid_alive_override: Option<Arc<dyn Fn(u32) -> bool + Send + Sync>>,
}

impl LanServerState {
    pub fn new(
        store: Arc<TelemetryStore>,
        config_store: Arc<OfloConfigStore>,
        pairing: Arc<LanPairingManager>,
        catalog: Arc<OllamaCatalogService>,
        server_mode: Arc<ServerModeController>,
    ) -> Self {
        let cluster_supervisor = Arc::new(ClusterSupervisorState::new(
            Arc::clone(&config_store),
            Arc::clone(&pairing),
            Arc::clone(&server_mode),
        ));
        Self {
            store,
            config_store,
            pairing,
            catalog,
            server_mode,
            cluster_supervisor,
            bound_port: Mutex::new(DEFAULT_LAN_PORT),
            latest_gpu: Mutex::new(GpuInfo::default()),
            latest_models: Mutex::new(Vec::new()),
            ollama_online: Mutex::new(false),
            launched_train_pid: Mutex::new(0),
            stale_lock_first_observed: Mutex::new(None),
            watchdog: Mutex::new(InferenceWatchdogState::default()),
            schedule_supervisor: Mutex::new(ScheduleSupervisor::new()),
            training_state_dir_override: None,
            pid_alive_override: None,
        }
    }

    pub fn effective_training_state_dir(&self) -> PathBuf {
        if let Some(ref ov) = self.training_state_dir_override {
            return ov.clone();
        }
        let cfg = self.config_store.load();
        self.config_store.resolve_training_dir(Some(&cfg)).join("state")
    }

    pub fn check_pid_alive(&self, pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        if let Some(ref f) = self.pid_alive_override {
            return f(pid);
        }
        is_process_alive(pid)
    }

    /// PID-verified stale lock reaper with 15s grace period.
    pub fn reap_stale_training_lock_if_dead(&self, now: DateTime<Utc>) -> bool {
        let state_dir = self.effective_training_state_dir();
        let run_lock_path = state_dir.join("run-lock.json");
        let status_path = state_dir.join("training-status.json");

        let lock_exists = run_lock_path.is_file();
        let lock_pid = if lock_exists {
            read_pid_from_json(&run_lock_path)
        } else {
            0
        };
        let status = read_training_status(&status_path);
        let status_active = matches!(
            status.state.to_ascii_lowercase().as_str(),
            "running" | "evaluating" | "training"
        );

        let mut first_obs = self
            .stale_lock_first_observed
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !lock_exists && !status_active {
            *first_obs = None;
            return false;
        }

        let launched_pid = *self
            .launched_train_pid
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let status_pid = status.pid.unwrap_or(0);
        if self.check_pid_alive(launched_pid)
            || self.check_pid_alive(lock_pid)
            || self.check_pid_alive(status_pid)
        {
            *first_obs = None;
            return false;
        }

        let observed = match *first_obs {
            Some(t) if now >= t => t,
            _ => {
                *first_obs = Some(now);
                return false;
            }
        };

        if now.signed_duration_since(observed).num_seconds() <= STALE_LOCK_GRACE_SECS {
            return false;
        }

        if lock_exists {
            let _ = fs::remove_file(&run_lock_path);
        }
        let mut recovered = status;
        recovered.state = "failed".to_string();
        recovered.stage = "recovered_stale_lock".to_string();
        recovered.stage_detail = format!(
            "Recovered stale training lock (dead PID {})",
            if lock_pid > 0 { lock_pid } else { status_pid }
        );
        recovered.pid = Some(0);
        recovered.updated_utc = now.to_rfc3339();
        if let Ok(json) = serde_json::to_string_pretty(&recovered) {
            let _ = write_atomic(&status_path, &(json + "\n"));
        }
        *self
            .launched_train_pid
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = 0;
        *first_obs = None;
        true
    }

    pub fn evaluate_training_lock_state(&self) -> TrainingLockState {
        let state_dir = self.effective_training_state_dir();
        let pause_exists = state_dir.join("pause-for-query.json").is_file();
        let launched = *self
            .launched_train_pid
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut live_pid = if self.check_pid_alive(launched) {
            launched
        } else {
            0
        };
        if live_pid == 0 {
            let lock_pid = read_pid_from_json(&state_dir.join("run-lock.json"));
            if self.check_pid_alive(lock_pid) {
                live_pid = lock_pid;
            }
        }
        let status = read_training_status(&state_dir.join("training-status.json"));
        if live_pid == 0
            && matches!(
                status.state.to_ascii_lowercase().as_str(),
                "running" | "evaluating" | "stopping" | "training"
            )
        {
            if let Some(sp) = status.pid {
                if self.check_pid_alive(sp) {
                    live_pid = sp;
                }
            }
        }

        let container_active = self.cluster_supervisor.is_container_training_active();
        let container_paused = self
            .cluster_supervisor
            .container_orchestrator
            .is_paused();
        if container_paused {
            return TrainingLockState {
                active_locked: false,
                pid_alive: false,
                live_pid: 0,
                paused_for_query: true,
                reason: "paused_for_query".to_string(),
            };
        }
        if live_pid == 0 && container_active {
            live_pid = std::process::id();
        }
        let pid_alive = live_pid > 0 || container_active;
        let paused_for_query = !pid_alive
            && (pause_exists || status.state.eq_ignore_ascii_case("paused_for_query"));
        let reason = if pid_alive {
            if pause_exists {
                "pausing_for_query"
            } else if container_active {
                "container_training_active"
            } else {
                "training_pid_alive"
            }
        } else if paused_for_query {
            "paused_for_query"
        } else {
            "unlocked"
        }
        .to_string();

        TrainingLockState {
            active_locked: pid_alive,
            pid_alive,
            live_pid,
            paused_for_query,
            reason,
        }
    }

    /// Evaluates the configurable **Training Schedule Window** supervisor tick!
    pub fn run_schedule_supervisor_tick(&self, now_local: NaiveDateTime) -> ScheduleAction {
        let cfg = self.config_store.load();
        if !cfg.role.is_host_or_standalone() {
            return ScheduleAction::Noop;
        }
        let lock_state = self.evaluate_training_lock_state();
        let query_busy = self.store.active_job_count() > 0;
        let mut sup = self
            .schedule_supervisor
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        sup.tick(&cfg.training.schedule, now_local, lock_state.pid_alive, query_busy)
    }

    /// Returns the effective total VRAM (MiB) used for model fit & slot calculations:
    /// on a Cluster Server, aggregates pooled contributing VRAM across Server + active OfloNode
    /// PCs + contributing Host PCs; otherwise uses local GPU VRAM (optionally probing when 0).
    pub fn effective_vram_total_mb(&self, cfg: &OfloConfig, fallback_probe: bool) -> i64 {
        let local_gpu = self
            .latest_gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if crate::config::is_cluster_server(cfg) {
            let pooled = self
                .cluster_supervisor
                .build_pooled_gpu_summary(&local_gpu, Utc::now())
                .0;
            if pooled.vram_total_mb > 0 {
                return pooled.vram_total_mb as i64;
            }
        }
        if local_gpu.vram_total_mb > 0 {
            local_gpu.vram_total_mb as i64
        } else if fallback_probe {
            profiler::probe_local_gpu_total_vram_mb()
        } else {
            0
        }
    }

    /// Builds `StatsSnapshot` and (on Cluster Server) `contributingNodes` atomically from a single
    /// `config_store.load()` and timestamped `build_pooled_gpu_summary` call so `gpu` and
    /// `contributingNodes` never drift across TTL edges.
    pub fn build_stats_snapshot_with_contributing(
        &self,
    ) -> (StatsSnapshot, Option<Vec<ContributingGpuNode>>) {
        let lock_state = self.evaluate_training_lock_state();
        let local_gpu = self
            .latest_gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let models = self
            .latest_models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let online = *self.ollama_online.lock().unwrap_or_else(|e| e.into_inner())
            || lock_state.active_locked;
        let cfg = self.config_store.load();
        let (gpu, contributing_opt) = if crate::config::is_cluster_server(&cfg) {
            let (pooled, nodes) = self
                .cluster_supervisor
                .build_pooled_gpu_summary(&local_gpu, Utc::now());
            (pooled, Some(nodes))
        } else {
            (local_gpu, None)
        };
        let mut snap = self
            .store
            .build_snapshot("oflo-host", &cfg.machine_name, online, gpu, models);
        snap.config_version = cfg.config_version;
        snap.max_slots = cfg.slots.resolved_count.clamp(1, 8);
        snap.active_locked = lock_state.active_locked;
        snap.pid_alive = lock_state.pid_alive;
        snap.paused_for_query = lock_state.paused_for_query;
        snap.training_status =
            read_training_status(&self.effective_training_state_dir().join("training-status.json"));
        snap.server_mode = Some(self.server_mode.read_status());
        snap.cluster = self
            .cluster_supervisor
            .telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        (snap, contributing_opt)
    }

    pub fn build_stats_snapshot(&self) -> StatsSnapshot {
        self.build_stats_snapshot_with_contributing().0
    }

    pub fn build_host_info(&self) -> OfloHostInfo {
        let cfg = self.config_store.load();
        let gpu = self
            .latest_gpu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let models = self
            .latest_models
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let port = *self.bound_port.lock().unwrap_or_else(|e| e.into_inner());
        let active_model = if !cfg.active_model.tag.trim().is_empty() {
            cfg.active_model.tag.clone()
        } else {
            models.first().map(|m| m.name.clone()).unwrap_or_default()
        };

        let lan_ips = if crate::config::allows_wired_link_local(&cfg) {
            let eff_mode = if cfg.cluster.transport_mode.allows_wired_link_local() {
                cfg.cluster.transport_mode
            } else {
                crate::cluster::models::ClusterTransportMode::Auto
            };
            lan_policy::get_local_cluster_ips(eff_mode, cfg.cluster.preferred_nic_name.as_deref())
        } else {
            lan_policy::get_local_lan_ips()
        };

        OfloHostInfo {
            app: "Oflo".to_string(),
            host_name: cfg.machine_name,
            role: cfg.role,
            lan_ips,
            router_port: 11434,
            monitor_port: port,
            gpu_name: gpu.name,
            vram_total_mb: gpu.vram_total_mb,
            active_model,
            slots: cfg.slots.resolved_count.clamp(1, 8),
            pairing_open: self.pairing.is_pairing_open(),
            config_version: cfg.config_version,
        }
    }
}

/// Builds the complete `axum` `:11435` LAN server router (including mounted `/oflo/cluster/*` routes).
pub fn build_lan_router(state: Arc<LanServerState>) -> Router {
    let cluster_router = build_cluster_router(Arc::clone(&state.cluster_supervisor));
    Router::new()
        .route("/", get(handle_stats))
        .route("/stats", get(handle_stats))
        .route("/oflo/info", get(handle_oflo_info))
        .route("/pair/start", post(handle_pair_start))
        .route("/pair/claim", post(handle_pair_claim))
        .route("/oflo/pair/revoke", post(handle_pair_revoke))
        .route("/oflo/config", get(handle_oflo_config))
        .route(
            "/oflo/routing",
            get(handle_oflo_get_routing).post(handle_oflo_set_routing),
        )
        .route("/oflo/models", get(handle_oflo_models))
        .route("/oflo/models/pull", post(handle_oflo_model_pull))
        .route("/oflo/models/pull-status", get(handle_oflo_pull_status))
        .route("/oflo/model", post(handle_oflo_apply_model))
        .route("/oflo/slots", post(handle_oflo_apply_slots))
        .route(
            "/oflo/strata/plan",
            get(handle_oflo_strata_plan_get).post(handle_oflo_strata_plan_post),
        )
        .route(
            "/api/oflo/strata/plan",
            get(handle_oflo_strata_plan_get).post(handle_oflo_strata_plan_post),
        )
        .route("/oflo/strata/mode", post(handle_oflo_strata_mode))
        .route("/api/oflo/strata/mode", post(handle_oflo_strata_mode))
        .route("/oflo/training/advisor", get(handle_oflo_training_advisor))
        .route("/oflo/training/config", post(handle_oflo_training_config))
        .route("/server-mode/status", get(handle_server_mode_status))
        .route("/server-mode/apply", post(handle_server_mode_apply))
        .route("/server-mode/action", post(handle_server_mode_action))
        .route("/train/start", post(handle_train_start))
        .route("/train/stop", post(handle_train_stop))
        .route("/train/pause-for-query", post(handle_train_pause_for_query))
        .route("/train/touch-query", post(handle_train_touch_query))
        .route("/train/resume", post(handle_train_resume))
        .route("/ingest/start", post(handle_ingest_start))
        .route("/ingest/tick", post(handle_ingest_tick))
        .route("/ingest/finish", post(handle_ingest_finish))
        .route("/ingest/sample", post(handle_ingest_sample))
        .with_state(state)
        .merge(cluster_router)
}

/// Starts the `axum` LAN server across explicit private/loopback bind IPs.
/// Returns `(bound_addrs, shutdown_tx, join_handle)`.
pub async fn start_lan_server_on_ips(
    state: Arc<LanServerState>,
    bind_ips: &[IpAddr],
    port: u16,
) -> std::io::Result<(
    Vec<SocketAddr>,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
)> {
    let mut listeners = Vec::new();
    let mut addrs = Vec::new();

    for &ip in bind_ips {
        match crate::cluster::slot_guard::bind_tuned_tcp_listener(
            SocketAddr::new(ip, port),
            Some(256 * 1024),
        ) {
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
        let l = crate::cluster::slot_guard::bind_tuned_tcp_listener(
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port),
            Some(256 * 1024),
        )?;
        addrs.push(l.local_addr()?);
        listeners.push(l);
    }

    if let Some(first) = addrs.first() {
        *state.bound_port.lock().unwrap_or_else(|e| e.into_inner()) = first.port();
    }

    let router = build_lan_router(state);
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let shutdown_notify = Arc::new(tokio::sync::Notify::new());
    let notify_driver = Arc::clone(&shutdown_notify);
    tokio::spawn(async move {
        let _ = rx.await;
        notify_driver.notify_waiters();
    });

    let handle = tokio::spawn(async move {
        let mut serve_handles = Vec::with_capacity(listeners.len());
        for listener in listeners {
            let app = router
                .clone()
                .into_make_service_with_connect_info::<SocketAddr>();
            let notify = Arc::clone(&shutdown_notify);
            serve_handles.push(tokio::spawn(async move {
                use axum::serve::ListenerExt;
                let tuned = listener.tap_io(|stream| {
                    let _ = stream.set_nodelay(true);
                });
                let _ = axum::serve(tuned, app)
                    .with_graceful_shutdown(async move {
                        notify.notified().await;
                    })
                    .await;
            }));
        }
        for h in serve_handles {
            let _ = h.await;
        }
    });

    Ok((addrs, tx, handle))
}

/// Starts the `axum` LAN server on explicit private LAN + loopback sockets resolved via
/// [`lan_policy::resolve_cluster_bind_ips`] (never `0.0.0.0`, excluding Tailscale/public NICs).
/// Passing `port == 0` binds an ephemeral loopback (`127.0.0.1:0`) listener for deterministic tests.
/// Returns `(bound_addr, shutdown_tx, join_handle)`.
pub async fn start_lan_server(
    state: Arc<LanServerState>,
    port: u16,
) -> std::io::Result<(
    SocketAddr,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<()>,
)> {
    let bind_ips = if port == 0 {
        vec![IpAddr::V4(Ipv4Addr::LOCALHOST)]
    } else {
        let cfg = state.config_store.load();
        lan_policy::resolve_cluster_bind_ips(
            cfg.cluster.transport_mode,
            cfg.cluster.preferred_nic_name.as_deref(),
        )
    };
    let (addrs, tx, handle) = start_lan_server_on_ips(state, &bind_ips, port).await?;
    let primary_addr = addrs
        .iter()
        .copied()
        .find(|a| lan_policy::is_loopback(a.ip()))
        .or_else(|| addrs.first().copied())
        .ok_or_else(|| std::io::Error::other("no LAN listener bound"))?;
    Ok((primary_addr, tx, handle))
}

// ============================================================================
// Authorization Helpers (Strict RFC1918 + Loopback + Bearer Token)
// ============================================================================

/// Extracts effective remote IP (honoring `X-Oflo-Test-Remote-Ip` ONLY in tests or explicit
/// override — Wait: in production we ONLY use `ConnectInfo<SocketAddr>` so clients can NEVER spoof!).
fn remote_ip_from_conn(conn: ConnectInfo<SocketAddr>) -> IpAddr {
    lan_policy::normalize_ip(conn.0.ip())
}

pub fn check_lan_boundary(remote_ip: IpAddr) -> Result<(), Response> {
    if !lan_policy::is_trusted_lan_or_loopback(remote_ip) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "ok": false, "error": "forbidden" })),
        )
            .into_response());
    }
    Ok(())
}

pub fn check_loopback_only(remote_ip: IpAddr) -> Result<(), Response> {
    if !lan_policy::is_loopback(remote_ip) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "ok": false, "error": "loopback_only" })),
        )
            .into_response());
    }
    Ok(())
}

fn verify_loopback_or_bearer(
    remote_ip: IpAddr,
    headers: &HeaderMap,
    expected_token: Option<&str>,
) -> Result<(), Response> {
    if lan_policy::is_loopback(remote_ip) {
        return Ok(());
    }
    let expected = expected_token.unwrap_or("").trim();
    if expected.len() < 24 {
        return Err((
            StatusCode::UNAUTHORIZED,
            Json(json!({ "ok": false, "error": "host_token_not_configured" })),
        )
            .into_response());
    }
    let provided = extract_bearer_token(headers).unwrap_or_default();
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

pub fn check_strict_oflo_auth(
    remote_ip: IpAddr,
    headers: &HeaderMap,
    expected_token: Option<&str>,
) -> Result<(), Response> {
    check_lan_boundary(remote_ip)?;
    verify_loopback_or_bearer(remote_ip, headers, expected_token)
}

fn extract_bearer_token(headers: &HeaderMap) -> Option<String> {
    if let Some(auth) = headers.get("authorization").and_then(|v| v.to_str().ok()) {
        if let Some(tok) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) {
            return Some(tok.trim().to_string());
        }
    }
    headers
        .get("x-local-aide-token")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
}

// ============================================================================
// Route Handlers
// ============================================================================

fn check_strict_oflo_or_cluster_auth(
    st: &LanServerState,
    remote_ip: IpAddr,
    headers: &HeaderMap,
    expected_token: Option<&str>,
) -> Result<(), Response> {
    check_lan_or_cluster_pairing_boundary(st, remote_ip)?;
    verify_loopback_or_bearer(remote_ip, headers, expected_token)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StatsResponseWithContributing<'a> {
    #[serde(flatten)]
    snapshot: &'a StatsSnapshot,
    contributing_nodes: &'a [ContributingGpuNode],
}

async fn handle_stats(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    if let Err(resp) =
        check_lan_or_cluster_pairing_boundary(&st, remote_ip_from_conn(ConnectInfo(addr)))
    {
        return resp;
    }
    let (snap, contributing_opt) = st.build_stats_snapshot_with_contributing();
    if let Some(ref contributing) = contributing_opt {
        return Json(StatsResponseWithContributing {
            snapshot: &snap,
            contributing_nodes: contributing,
        })
        .into_response();
    }
    Json(snap).into_response()
}

fn check_lan_or_cluster_pairing_boundary(st: &LanServerState, remote_ip: IpAddr) -> Result<(), Response> {
    let norm = lan_policy::normalize_ip(remote_ip);
    // Fail-fast BEFORE touching config_store or enumerating NICs for Tailscale CGNAT and public IPs!
    if lan_policy::is_tailscale_cgnat(norm) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "ok": false, "error": "forbidden" })),
        )
            .into_response());
    }
    if lan_policy::is_trusted_lan_or_loopback(norm) {
        return Ok(());
    }
    if !lan_policy::is_rfc3927_link_local(norm) {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "ok": false, "error": "forbidden" })),
        )
            .into_response());
    }
    let cfg = st.config_store.load();
    if crate::config::allows_wired_link_local(&cfg)
        && st.cluster_supervisor.has_physical_wired_link_local_nic()
        && lan_policy::is_trusted_cluster_lan_ip(norm, crate::cluster::models::LinkClass::WiredEthernet)
    {
        return Ok(());
    }
    Err((
        StatusCode::FORBIDDEN,
        Json(json!({ "ok": false, "error": "forbidden" })),
    )
        .into_response())
}

async fn handle_oflo_info(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    if let Err(resp) = check_lan_or_cluster_pairing_boundary(&st, remote_ip_from_conn(ConnectInfo(addr))) {
        return resp;
    }
    Json(st.build_host_info()).into_response()
}

async fn handle_pair_start(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    if let Err(resp) = check_loopback_only(remote_ip_from_conn(ConnectInfo(addr))) {
        return resp;
    }
    let port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());
    Json(st.pairing.start_pairing(11434, port)).into_response()
}

async fn handle_pair_claim(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<LanServerState>>,
    Json(req): Json<PairClaimRequest>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    if let Err(resp) = check_lan_or_cluster_pairing_boundary(&st, ip) {
        return resp;
    }
    let port = *st.bound_port.lock().unwrap_or_else(|e| e.into_inner());
    let claim = st
        .pairing
        .claim_pin(ip, &req.pin, &req.client_name, 11434, port);
    if claim.outcome == PairClaimOutcome::Success {
        if let Some(resp) = claim.response {
            return (StatusCode::OK, Json(resp)).into_response();
        }
    }
    let status = StatusCode::from_u16(claim.status_code).unwrap_or(StatusCode::UNAUTHORIZED);
    let mut response = (
        status,
        Json(json!({
            "ok": false,
            "error": claim.error,
            "outcome": format!("{:?}", claim.outcome),
            "retryAfterSeconds": claim.retry_after_seconds
        })),
    )
        .into_response();
    if let Some(retry) = claim.retry_after_seconds {
        if let Ok(val) = HeaderValue::from_str(&retry.to_string()) {
            response.headers_mut().insert("Retry-After", val);
        }
    }
    response
}

async fn handle_pair_revoke(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    if let Err(resp) = check_loopback_only(remote_ip_from_conn(ConnectInfo(addr))) {
        return resp;
    }
    let revoked = st.pairing.revoke_all_clients();
    Json(OfloRevokeResponse {
        ok: true,
        revoked_clients: revoked,
        token_rotated: true,
    })
    .into_response()
}

async fn handle_oflo_config(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    if !lan_policy::is_loopback(ip) {
        st.pairing.touch_client_last_seen(ip);
    }
    Json(st.config_store.load()).into_response()
}

async fn handle_oflo_get_routing(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    if !lan_policy::is_loopback(ip) {
        st.pairing.touch_client_last_seen(ip);
    }
    Json(st.config_store.load().routing).into_response()
}

async fn handle_oflo_set_routing(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    body: String,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    if !lan_policy::is_loopback(ip) {
        st.pairing.touch_client_last_seen(ip);
    }
    let Ok(val) = serde_json::from_str::<Value>(body.trim_start_matches('\u{feff}')) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Invalid JSON body for /oflo/routing" })),
        )
            .into_response();
    };
    let Some(obj) = val.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "Routing payload must be a JSON object" })),
        )
            .into_response();
    };

    let mut cfg = st.config_store.load();
    if let Some(mode_val) = obj.get("mode") {
        let Some(mode_str) = mode_val.as_str() else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "routing.mode must be a string (low | medium | aggressive)" })),
            )
                .into_response();
        };
        let Some(parsed_mode) = RoutingMode::parse_loose(mode_str) else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "ok": false,
                    "error": format!("Invalid routing mode '{mode_str}'. Expected 'low', 'medium', or 'aggressive'.")
                })),
            )
                .into_response();
        };
        cfg.routing.mode = parsed_mode;
    }
    if let Some(v) = obj.get("autoEscalateOnFailure").and_then(Value::as_bool) {
        cfg.routing.auto_escalate_on_failure = v;
    }
    if let Some(v) = obj.get("maxLocalRetries").and_then(Value::as_u64) {
        cfg.routing.max_local_retries = (v.min(255) as u8).clamp(1, 5);
    }
    if let Some(v) = obj.get("zeroLlmAlwaysOn").and_then(Value::as_bool) {
        cfg.routing.zero_llm_always_on = v;
    }

    match st.config_store.save(cfg, true) {
        Ok(saved) => Json(OfloRoutingConfigResponse {
            ok: true,
            message: if saved.changed {
                format!("Routing mode updated to '{}'.", saved.config.routing.mode)
            } else {
                format!("Routing mode unchanged ('{}').", saved.config.routing.mode)
            },
            routing: saved.config.routing.clone(),
            config: Some(saved.config),
        })
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Deserialize, Default)]
struct ModelsQuery {
    #[serde(default)]
    refresh: Option<String>,
}

async fn handle_oflo_models(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(query): Query<ModelsQuery>,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let force_refresh = query
        .refresh
        .as_deref()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let cfg = st.config_store.load();
    let vram_mb = st.effective_vram_total_mb(&cfg, false);
    let models = st
        .catalog
        .scan_installed_models_async(vram_mb, None, force_refresh)
        .await;
    let active_tag = cfg.active_model.tag;
    Json(OfloModelsResponse {
        models,
        active_model_tag: active_tag,
        gpu_vram_total_mb: vram_mb,
    })
    .into_response()
}

async fn handle_oflo_model_pull(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(req): Json<OfloModelPullRequest>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    match st.catalog.try_start_pull_model(&req.tag) {
        Ok(()) => Json(OfloModelPullStartResponse {
            ok: true,
            tag: req.tag.clone(),
            message: format!("Started pull for {}.", req.tag),
            state: Some(st.catalog.get_pull_state()),
        })
        .into_response(),
        Err(err) => {
            let status = if err.starts_with("Already pulling") {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            };
            (
                status,
                Json(OfloModelPullStartResponse {
                    ok: false,
                    tag: req.tag,
                    message: err,
                    state: Some(st.catalog.get_pull_state()),
                }),
            )
                .into_response()
        }
    }
}

async fn handle_oflo_pull_status(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let state: ModelPullState = st.catalog.get_pull_state();
    Json(state).into_response()
}

async fn handle_oflo_apply_model(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(req): Json<OfloApplyModelRequest>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let prev = st.config_store.load();
    let vram_mb = st.effective_vram_total_mb(&prev, true);
    let Some(found) = st.catalog.find_by_tag(&req.tag, vram_mb, None) else {
        return (
            StatusCode::NOT_FOUND,
            Json(EngineApplyResult {
                ok: false,
                message: format!("Model '{}' not found in local Ollama store.", req.tag),
                config: prev,
                rolled_back: false,
                error_detail: Some("model_not_found".to_string()),
            }),
        )
            .into_response();
    };
    let mode = req.slot_mode.unwrap_or(prev.slots.mode);
    let manual = req.manual_slots.unwrap_or(prev.slots.manual_count).clamp(1, 8);
    let kv = req
        .kv_cache_type
        .as_deref()
        .unwrap_or(&prev.slots.kv_cache_type);
    let context_mode = req.context_mode.unwrap_or(prev.slots.context_mode);
    let manual_ctx = if context_mode == crate::models::ContextWindowMode::Manual {
        req.manual_context_tokens
            .or(prev.slots.manual_context_tokens)
            .or(Some(prev.slots.kv_per_slot_tokens))
    } else {
        None
    };
    let computed_slots = strata::calculate_slots_with_context(
        found.size_bytes,
        found.gguf.as_ref(),
        vram_mb,
        0,
        profiler::probe_free_system_ram_mb(),
        mode,
        manual,
        kv,
        context_mode,
        manual_ctx,
    );
    let mut next = prev;
    next.active_model.tag = found.tag.clone();
    next.active_model.digest = found.digest;
    next.active_model.family = found.family;
    next.active_model.param_size = found.param_size;
    next.active_model.quant = found.quant;
    next.active_model.size_bytes = found.size_bytes;
    next.active_model.native_context_length = found.native_context_length;
    next.active_model.gguf_paths = found.shard_paths;
    next.active_model.capabilities = found.capabilities.clone();
    next.active_model.engine_mode = if found.capabilities.can_stage_for_llama_server {
        "llama-server".to_string()
    } else if req.allow_ollama_fallback {
        "ollama".to_string()
    } else {
        "llama-server".to_string()
    };
    next.active_model.gguf = found.gguf;
    next.slots = computed_slots;

    match st.config_store.save(next, true) {
        Ok(saved) => {
            st.cluster_supervisor.notify_inference_reconcile(
                crate::cluster::inference_orchestrator::TransitionReason::ModelChanged,
            );
            Json(EngineApplyResult {
                ok: true,
                message: format!(
                    "Applied {} ({} slots).",
                    saved.config.active_model.tag, saved.config.slots.resolved_count
                ),
                config: saved.config,
                rolled_back: false,
                error_detail: None,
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

async fn handle_oflo_apply_slots(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(req): Json<OfloApplySlotsRequest>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let prev = st.config_store.load();
    let vram_mb = st.effective_vram_total_mb(&prev, true);
    let manual = req.manual_count.unwrap_or(prev.slots.manual_count).clamp(1, 8);
    let kv = req
        .kv_cache_type
        .as_deref()
        .unwrap_or(&prev.slots.kv_cache_type);
    let context_mode = req.context_mode.unwrap_or(prev.slots.context_mode);
    let manual_ctx = if context_mode == crate::models::ContextWindowMode::Manual {
        req.manual_context_tokens
            .or(prev.slots.manual_context_tokens)
            .or(Some(prev.slots.kv_per_slot_tokens))
    } else {
        None
    };
    let computed = strata::calculate_slots_with_context(
        prev.active_model.size_bytes,
        prev.active_model.gguf.as_ref(),
        vram_mb,
        0,
        profiler::probe_free_system_ram_mb(),
        req.mode,
        manual,
        kv,
        context_mode,
        manual_ctx,
    );
    let mut next = prev;
    next.slots = computed;
    match st.config_store.save(next, true) {
        Ok(saved) => Json(EngineApplyResult {
            ok: true,
            message: format!("Updated slots to {}.", saved.config.slots.resolved_count),
            config: saved.config,
            rolled_back: false,
            error_detail: None,
        })
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct StrataPlanRequest {
    #[serde(default)]
    model_tag: Option<String>,
    #[serde(default)]
    size_bytes: Option<u64>,
    #[serde(default)]
    strata_mode: Option<String>,
    #[serde(default)]
    kv_cache_type: Option<String>,
    #[serde(default)]
    manual_slots: Option<i32>,
    #[serde(default)]
    manual_context_tokens: Option<i32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct StrataModeRequest {
    mode: String,
}

fn build_live_strata_plan_response(st: &LanServerState, req: &StrataPlanRequest) -> Value {
    let cfg = st.config_store.load();
    let mode = req
        .strata_mode
        .as_deref()
        .map(strata::StrataMode::parse_loose)
        .unwrap_or(cfg.strata_mode);
    let model_tag = req
        .model_tag
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| cfg.active_model.tag.trim())
        .to_string();

    let geom = if let Some(preset) = strata::preset_by_name(&model_tag) {
        preset
    } else if !cfg.active_model.gguf_paths.is_empty() && req.model_tag.is_none() {
        let paths: Vec<PathBuf> = cfg
            .active_model
            .gguf_paths
            .iter()
            .map(PathBuf::from)
            .collect();
        strata::from_gguf_paths(&model_tag, &cfg.active_model.digest, &paths).unwrap_or_else(|| {
            if let Some(ref hdr) = cfg.active_model.gguf {
                strata::from_gguf_header_and_bytes(
                    &model_tag,
                    &cfg.active_model.digest,
                    hdr,
                    req.size_bytes.or_else(|| (cfg.active_model.size_bytes > 0).then_some(cfg.active_model.size_bytes as u64)),
                )
            } else {
                strata::StrataModelGeometry {
                    model_id: model_tag.clone(),
                    total_model_bytes: req
                        .size_bytes
                        .unwrap_or_else(|| cfg.active_model.size_bytes.max(1024 * 1024 * 1024) as u64),
                    ..Default::default()
                }
            }
        })
    } else if let Some(ref hdr) = cfg.active_model.gguf {
        strata::from_gguf_header_and_bytes(
            &model_tag,
            &cfg.active_model.digest,
            hdr,
            req.size_bytes.or_else(|| (cfg.active_model.size_bytes > 0).then_some(cfg.active_model.size_bytes as u64)),
        )
    } else {
        let tot = req
            .size_bytes
            .unwrap_or_else(|| cfg.active_model.size_bytes.max(1024 * 1024 * 1024) as u64);
        strata::StrataModelGeometry {
            model_id: model_tag.clone(),
            total_layers: 32,
            dense_ffn_layer_count: 32,
            kv_layer_count: 32,
            native_context_length: cfg.active_model.native_context_length.max(4096) as u32,
            total_model_bytes: tot,
            dense_ffn_bytes: (tot * 66) / 100,
            dense_attn_shared_bytes: tot.saturating_sub((tot * 66) / 100),
            ..Default::default()
        }
    };

    let cluster_nodes = st.cluster_supervisor.collect_all_nodes();
    let topo_nodes: Vec<strata::TopologyNode> = if !cluster_nodes.is_empty() {
        cluster_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| strata::TopologyNode::from_hardware_profile(n, i == 0 || n.is_coordinator))
            .collect()
    } else {
        let vram_mb = st.effective_vram_total_mb(&cfg, true).max(0) as u64;
        let (ram_tot, ram_free) = profiler::probe_total_and_free_ram_mb();
        let drives = profiler::probe_fixed_storage_drives(true);
        vec![strata::TopologyNode {
            node_id: "local".to_string(),
            host_name: cfg.machine_name.clone(),
            lan_ip: "127.0.0.1".to_string(),
            role: if cfg.cluster.is_coordinator || cfg.cluster.node_mode.is_server() {
                crate::cluster::models::ClusterMachineRole::Server
            } else {
                crate::cluster::models::ClusterMachineRole::Host
            },
            is_local: true,
            is_online: true,
            is_headless_server: cfg.cluster.is_coordinator || cfg.cluster.node_mode.is_server(),
            contribute_hardware: true,
            gpus: if vram_mb > 0 {
                vec![crate::cluster::models::GpuDeviceSpec {
                    index: 0,
                    name: st
                        .latest_gpu
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .name
                        .clone(),
                    vram_total_mb: vram_mb,
                    vram_free_mb: vram_mb,
                    mem_bw_gbps: strata::lookup_gpu_bandwidth_gbps(
                        &st.latest_gpu.lock().unwrap_or_else(|e| e.into_inner()).name,
                    ),
                    ..Default::default()
                }]
            } else {
                Vec::new()
            },
            total_ram_mb: ram_tot.max(16_384),
            free_ram_mb: ram_free.max(8_192),
            drives,
            ..Default::default()
        }]
    };
    let topology = strata::ClusterTopology {
        cluster_epoch: st.cluster_supervisor.current_epoch(),
        transport_mode: cfg.cluster.transport_mode,
        drive_policy: cfg.cluster.fastest_drive_policy.clone(),
        nodes: topo_nodes,
    };
    let policy = strata::StrataSolvePolicy {
        strata_mode: mode,
        slot_mode: cfg.slots.mode,
        manual_slots: req.manual_slots.unwrap_or(cfg.slots.manual_count).clamp(1, 8),
        kv_cache_type: req
            .kv_cache_type
            .clone()
            .unwrap_or_else(|| cfg.slots.kv_cache_type.clone()),
        context_mode: cfg.slots.context_mode,
        manual_context_tokens: req.manual_context_tokens.or(cfg.slots.manual_context_tokens),
        allow_wifi_backbone_override: cfg.cluster.allow_wifi_backbone_override,
        os_is_windows: cfg!(windows),
    };
    let engine_dir = st.config_store.resolve_engine_dir();
    let exe = strata::resolve_strata_or_standard_exe(&engine_dir);
    let caps = strata::probe_binary_caps(&exe);
    let cal_store = strata::StrataCalibrationStore::load(st.config_store.state_dir());
    let model_hash = strata::calibration::fnv1a_hash_str(if !geom.model_digest.is_empty() {
        &geom.model_digest
    } else {
        &geom.model_id
    });
    let cal_entry = cal_store
        .entries
        .values()
        .find(|e| e.key.starts_with(&format!("{model_hash:016x}:")));
    let plan = strata::solve_topology_plan(&geom, &topology, &policy, &caps, cal_entry);
    let summary = plan.summary();
    json!({
        "ok": true,
        "strataMode": mode.as_str(),
        "summary": summary,
        "forecast": plan.forecast,
        "plan": plan,
    })
}

async fn handle_oflo_strata_plan_get(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    Json(build_live_strata_plan_response(&st, &StrataPlanRequest::default())).into_response()
}

async fn handle_oflo_strata_plan_post(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(req): Json<StrataPlanRequest>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    Json(build_live_strata_plan_response(&st, &req)).into_response()
}

async fn handle_oflo_strata_mode(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(req): Json<StrataModeRequest>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let next_mode = strata::StrataMode::parse_loose(&req.mode);
    let mut cfg = st.config_store.load();
    cfg.strata_mode = next_mode;
    match st.config_store.save(cfg, true) {
        Ok(saved) => Json(json!({
            "ok": true,
            "strataMode": saved.config.strata_mode.as_str(),
            "message": format!("Strata mode set to {}.", saved.config.strata_mode.as_str()),
        }))
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn handle_oflo_training_advisor(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let cfg = st.config_store.load();
    let vram_gb = st
        .latest_gpu
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .vram_total_mb as f64
        / 1024.0;
    let model = TrainingAdvisorModelInfo::from_active_model(
        Some(&cfg.active_model),
        Some(&cfg.training.base_model_tag),
    );
    let input = TrainingAdvisorInput {
        model,
        datasets: cfg.training.datasets.clone(),
        gpu_vram_gb: vram_gb,
        history: None,
    };
    let cat = training_advisor::TrainingPacksCatalog::load_from_repo(Some(
        &st.config_store.resolve_repo_root(),
    ));
    let rec = training_advisor::recommend(&input, Some(&cat));
    Json(rec).into_response()
}

async fn handle_oflo_training_config(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(tr): Json<TrainingSelectionConfig>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let mut cfg = st.config_store.load();
    cfg.training = tr;
    match st.config_store.save(cfg, true) {
        Ok(saved) => Json(OfloTrainingConfigResponse {
            ok: true,
            message: if saved.changed {
                "Training configuration saved.".to_string()
            } else {
                "Training configuration unchanged.".to_string()
            },
            config: Some(saved.config),
        })
        .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(OfloTrainingConfigResponse {
                ok: false,
                message: e.to_string(),
                config: None,
            }),
        )
            .into_response(),
    }
}

async fn handle_server_mode_status(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    if let Err(resp) = check_lan_or_cluster_pairing_boundary(&st, remote_ip_from_conn(ConnectInfo(addr))) {
        return resp;
    }
    let mut snap = st.server_mode.read_status();
    let gpu = st.latest_gpu.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if gpu.vram_total_mb > 0 {
        snap.gpu_vram_total_mb = gpu.vram_total_mb as f64;
        snap.gpu_vram_used_mb = gpu.vram_used_mb as f64;
        snap.gpu_vram_free_mb = (gpu.vram_total_mb - gpu.vram_used_mb).max(0) as f64;
        snap.gpu_temp_c = gpu.temp_c;
        snap.gpu_util_pct = gpu.utilization_pct as f64;
    }
    snap.paired_client_count = st.pairing.get_paired_clients().len() as i32;
    Json(snap).into_response()
}

async fn handle_server_mode_apply(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(req): Json<ServerModeApplyRequest>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }

    let level = if let Some(ref raw_lvl) = req.level {
        let Some(parsed) = ServerModeLevel::parse_strict(raw_lvl) else {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "ok": false, "error": "invalid server-mode level (expected low, medium, or aggressive)" })),
            )
                .into_response();
        };
        parsed
    } else if let Some(ref raw_prof) = req.profile {
        ServerModeLevel::parse_strict(raw_prof).unwrap_or(ServerModeLevel::Medium)
    } else if let Some(ref raw_act) = req.action {
        if raw_act.to_ascii_lowercase().contains("dedicated")
            || raw_act.to_ascii_lowercase().contains("aggressive")
        {
            ServerModeLevel::Aggressive
        } else if raw_act.to_ascii_lowercase().contains("low") {
            ServerModeLevel::Low
        } else {
            ServerModeLevel::Medium
        }
    } else {
        ServerModeLevel::Medium
    };

    let result = st.server_mode.execute_apply_level(level).await;
    if result.ok {
        let mut cfg = st.config_store.load();
        cfg.server_mode.level = level.as_str().to_string();
        let _ = st.config_store.save(cfg, false);
    }
    let status = if result.exit_code == 409 {
        StatusCode::CONFLICT
    } else if result.ok {
        StatusCode::OK
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    (status, Json(result)).into_response()
}

async fn handle_server_mode_action(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(req): Json<ServerModeActionRequest>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let Some(action) = ServerModeController::parse_action(&req.action) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "ok": false, "error": "invalid server-mode action" })),
        )
            .into_response();
    };
    let result = st.server_mode.execute_action(action).await;
    let status = if result.exit_code == 409 {
        StatusCode::CONFLICT
    } else if result.ok {
        StatusCode::OK
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    (status, Json(result)).into_response()
}

#[derive(Deserialize, Default)]
struct StopQuery {
    #[serde(default)]
    force: Option<String>,
}

#[derive(Deserialize, Default)]
struct TrainStartQuery {
    #[serde(default)]
    fresh: Option<String>,
    #[serde(default)]
    container: Option<String>,
}

async fn handle_train_start(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<TrainStartQuery>,
    State(st): State<Arc<LanServerState>>,
    body: String,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let lock = st.evaluate_training_lock_state();
    if lock.pid_alive || st.cluster_supervisor.is_container_training_active() {
        return (
            StatusCode::CONFLICT,
            Json(json!({ "ok": false, "error": "Training already running", "pid": lock.live_pid })),
        )
            .into_response();
    }

    let cfg = st.config_store.load();
    let mut plan_req = serde_json::from_str::<crate::cluster::models::ClusterTrainingPlanRequest>(
        body.trim_start_matches('\u{feff}'),
    )
    .unwrap_or_default();
    let fresh_flag = q
        .fresh
        .as_deref()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if fresh_flag {
        plan_req.fresh_session = Some(true);
    }
    let query_container = q
        .container
        .as_deref()
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let use_container = query_container
        .or(plan_req.container_engine)
        .unwrap_or(cfg.cluster.training.container_engine);

    let state_dir = st.effective_training_state_dir();
    let _ = fs::remove_file(state_dir.join("stop-requested.flag"));
    let _ = fs::remove_file(state_dir.join("pause-for-query.json"));

    if use_container {
        plan_req.container_engine = Some(true);
        return match st.cluster_supervisor.start_container_training(&plan_req).await {
            Ok(action) => {
                // Do NOT write std::process::id() into launched_train_pid: evaluate_training_lock_state()
                // already derives active state from cluster_supervisor.is_container_training_active(),
                // and storing our own PID would permanently lock training as alive even after exit/stop.
                Json(json!({
                    "ok": true,
                    "pid": 0,
                    "state": "running",
                    "containerEngine": true,
                    "message": action.message,
                    "status": action.status,
                    "plan": action.plan,
                }))
                .into_response()
            }
            Err((code, action)) => (
                code,
                Json(json!({
                    "ok": false,
                    "error": action.message,
                    "clusterError": action.message,
                    "containerEngine": true,
                    "status": action.status,
                    "plan": action.plan,
                })),
            )
                .into_response(),
        };
    }

    let train_dir = st.config_store.resolve_training_dir(Some(&cfg));
    let script = train_dir.join("run-training.ps1");
    if !script.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": format!("Training script not found: {}", script.display()) })),
        )
            .into_response();
    }

    let train_dir_str = train_dir.to_string_lossy().to_string();
    let mut cmd = std::process::Command::new("powershell.exe");
    cmd.args([
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-WindowStyle",
        "Hidden",
        "-File",
        &script.to_string_lossy(),
        "-BaseDir",
        &train_dir_str,
        "-Force",
        "-Continuous",
    ]);
    if cfg.role == crate::models::OfloRole::Cluster && cfg.cluster.training.enabled {
        let cluster_role = cfg.cluster.effective_node_mode().as_str();
        let sync_strategy = match cfg.cluster.training.sync_strategy {
            crate::cluster::models::ClusterTrainSyncStrategy::DiLoCo => "DiLoCo",
            crate::cluster::models::ClusterTrainSyncStrategy::SyncDdpGloo => "SyncDdpGloo",
        };
        let net_mode = match cfg.cluster.network_link_mode {
            crate::cluster::models::ClusterNetworkLinkMode::Lan => "Lan",
            crate::cluster::models::ClusterNetworkLinkMode::Ethernet => "Ethernet",
            crate::cluster::models::ClusterNetworkLinkMode::Wifi => "Wifi",
        };
        cmd.args([
            "-ClusterMode",
            "-ClusterRole",
            cluster_role,
            "-SyncStrategy",
            sync_strategy,
            "-SyncEverySteps",
            &cfg.cluster.training.sync_every_steps.to_string(),
            "-ClusterNetworkMode",
            net_mode,
        ]);
    }
    cmd.env("OFLO_TRAINING_DIR", &train_dir)
        .current_dir(&train_dir);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }

    match cmd.spawn() {
        Ok(child) => {
            let pid = child.id();
            *st.launched_train_pid.lock().unwrap_or_else(|e| e.into_inner()) = pid;
            Json(json!({ "ok": true, "pid": pid, "state": "running", "containerEngine": false })).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn handle_train_stop(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Query(q): Query<StopQuery>,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let state_dir = st.effective_training_state_dir();
    let _ = fs::remove_file(state_dir.join("pause-for-query.json"));
    let stop_flag = state_dir.join("stop-requested.flag");
    let _ = write_atomic(&stop_flag, &Utc::now().to_rfc3339());
    let force = q
        .force
        .as_deref()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

    let mut stopped_container = false;
    if st.cluster_supervisor.is_cluster_training_active() {
        let (was_active, _snap) = st
            .cluster_supervisor
            .stop_container_training(if force { "lan_train_stop_force" } else { "lan_train_stop" }, None)
            .await;
        stopped_container = was_active;
        *st.launched_train_pid.lock().unwrap_or_else(|e| e.into_inner()) = 0;
    } else {
        let mut guard = st.launched_train_pid.lock().unwrap_or_else(|e| e.into_inner());
        if *guard == std::process::id() {
            *guard = 0;
        }
    }

    let lock = st.evaluate_training_lock_state();
    Json(json!({
        "ok": true,
        "graceful": !force,
        "containerStopped": stopped_container,
        "state": if lock.pid_alive { "stopping" } else { "stopped" },
        "pid": lock.live_pid
    }))
    .into_response()
}

async fn handle_train_pause_for_query(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    body: String,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let parsed = serde_json::from_str::<Value>(&body).unwrap_or(Value::Null);
    let reason = parsed
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or("query")
        .to_string();
    let idle_secs = parsed
        .get("idleResumeSecs")
        .and_then(Value::as_i64)
        .unwrap_or(120)
        .clamp(1, 3600) as i32;

    let now_iso = Utc::now().to_rfc3339();
    let cfg = st.config_store.load();
    let in_sched = crate::schedule::is_within_window(&cfg.training.schedule, Local::now());
    let pause = PauseForQueryState {
        paused_at_utc: now_iso.clone(),
        last_touch_utc: now_iso.clone(),
        reason,
        idle_resume_secs: idle_secs,
        was_continuous: true,
        was_in_scheduled_window: in_sched,
    };
    let state_dir = st.effective_training_state_dir();
    if let Ok(json) = serde_json::to_string_pretty(&pause) {
        let _ = write_atomic(&state_dir.join("pause-for-query.json"), &(json + "\n"));
    }
    let container_active = st.cluster_supervisor.is_container_training_active();
    let lock = st.evaluate_training_lock_state();
    if container_active {
        // ContainerTrainOrchestrator's host-side pause-for-query.json watcher coordinates
        // pause + InferenceDrainGuard restore WITHOUT terminating the continuous run!
        st.cluster_supervisor
            .container_orchestrator
            .notify_pause_file_changed();
    } else if lock.pid_alive {
        let _ = write_atomic(&state_dir.join("stop-requested.flag"), &now_iso);
    }
    Json(json!({
        "ok": true,
        "pausing": lock.pid_alive || (container_active && !st.cluster_supervisor.container_orchestrator.is_paused()),
        "pausedForQuery": st.cluster_supervisor.container_orchestrator.is_paused() || !lock.pid_alive,
        "activeLocked": lock.active_locked,
        "pidAlive": lock.pid_alive,
        "idleResumeSecs": idle_secs,
        "lastTouchUtc": now_iso
    }))
    .into_response()
}

async fn handle_train_touch_query(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let now_iso = Utc::now().to_rfc3339();
    let pause_path = st.effective_training_state_dir().join("pause-for-query.json");
    if let Ok(raw) = fs::read_to_string(&pause_path) {
        if let Ok(mut p) = serde_json::from_str::<PauseForQueryState>(&raw) {
            p.last_touch_utc = now_iso.clone();
            if let Ok(json) = serde_json::to_string_pretty(&p) {
                let _ = write_atomic(&pause_path, &(json + "\n"));
            }
        }
    }
    Json(json!({ "ok": true, "lastTouchUtc": now_iso })).into_response()
}

async fn handle_train_resume(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    let state_dir = st.effective_training_state_dir();
    let _ = fs::remove_file(state_dir.join("pause-for-query.json"));
    let _ = fs::remove_file(state_dir.join("stop-requested.flag"));
    if st.cluster_supervisor.is_container_training_active() {
        st.cluster_supervisor
            .container_orchestrator
            .notify_pause_file_changed();
        return Json(json!({
            "ok": true,
            "resumed": true,
            "containerEngine": true,
            "state": st.cluster_supervisor.container_orchestrator.snapshot().state.as_str(),
        }))
        .into_response();
    }
    handle_train_start(
        ConnectInfo(addr),
        headers,
        Query(TrainStartQuery::default()),
        State(st),
        String::new(),
    )
    .await
}

async fn handle_ingest_start(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(ev): Json<TelemetryEvent>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    st.store.record_start(ev);
    Json(json!({ "ok": true })).into_response()
}

async fn handle_ingest_tick(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(ev): Json<TelemetryEvent>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    st.store.record_tick(ev);
    Json(json!({ "ok": true })).into_response()
}

async fn handle_ingest_finish(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    Json(ev): Json<TelemetryEvent>,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    st.store.record_finish(ev, true);
    Json(json!({ "ok": true })).into_response()
}

async fn handle_ingest_sample(
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    State(st): State<Arc<LanServerState>>,
    body: String,
) -> Response {
    let ip = remote_ip_from_conn(ConnectInfo(addr));
    let expected = st.pairing.get_expected_host_token();
    if let Err(resp) = check_strict_oflo_or_cluster_auth(&st, ip, &headers, expected.as_deref()) {
        return resp;
    }
    if body.len() > MAX_SAMPLE_BODY_BYTES {
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(json!({ "error": "sample exceeds 64KB limit" })),
        )
            .into_response();
    }
    let Ok(val @ Value::Object(_)) = serde_json::from_str::<Value>(&body) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "sample must be a valid JSON object" })),
        )
            .into_response();
    };
    let Ok(compact) = serde_json::to_string(&val) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "invalid sample serialization" })),
        )
            .into_response();
    };
    let inbox_path = st.config_store.state_dir().join("training-inbox.jsonl");
    if let Some(parent) = inbox_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&inbox_path) {
        let _ = writeln!(f, "{compact}");
    }
    Json(json!({ "ok": true })).into_response()
}

// ============================================================================
// Helpers
// ============================================================================

fn read_pid_from_json(path: &PathBuf) -> u32 {
    let Ok(raw) = fs::read_to_string(path) else {
        return 0;
    };
    let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) else {
        return 0;
    };
    v.get("pid").and_then(Value::as_u64).unwrap_or(0) as u32
}

fn read_training_status(path: &PathBuf) -> TrainingStatus {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default()
}

pub fn is_process_alive(pid: u32) -> bool {
    crate::resilience::is_pid_alive(pid)
}

#[cfg(test)]
mod container_route_tests {
    use super::*;
    use crate::cluster::container_train::{
        ContainerLaunchSpec, ContainerProcessLauncher, NoopInferenceDrainHooks,
    };
    use crate::cluster::models::GpuDeviceSpec;
    use crate::cluster::supervisor::ZeroZombieChildGuard;
    use std::path::Path;
    use tempfile::TempDir;

    struct NoopLauncher;
    impl ContainerProcessLauncher for NoopLauncher {
        fn launch(
            &self,
            _spec: &ContainerLaunchSpec,
            _log_file: &Path,
        ) -> Result<Option<ZeroZombieChildGuard>, String> {
            Ok(None)
        }
        fn cleanup_container(&self, _name: &str) {}
    }

    #[tokio::test]
    async fn lan_server_train_start_and_stop_route_cleanly_to_container_orchestrator() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let cfg_store = Arc::new(OfloConfigStore::new(
            &state_dir,
            Some(tmp.path().to_path_buf()),
        ));
        let mut cfg = cfg_store.load();
        cfg.training_dir = tmp.path().join("training").to_string_lossy().into_owned();
        cfg.cluster.training.container_engine = true;
        cfg.cluster.training.trainer_backend = "unsloth".to_string();
        cfg_store.save(cfg, false).unwrap();

        let tel_store = Arc::new(TelemetryStore::new(&state_dir, None));
        let pairing = Arc::new(LanPairingManager::new(Arc::clone(&cfg_store)));
        let catalog = Arc::new(OllamaCatalogService::new(Arc::clone(&cfg_store)));
        let sm = Arc::new(ServerModeController::new(None, Some(state_dir)));
        let lan_state = Arc::new(LanServerState::new(
            tel_store,
            cfg_store,
            pairing,
            catalog,
            sm,
        ));
        {
            let mut local = lan_state.cluster_supervisor.local_profile.lock().unwrap();
            local.gpus = vec![GpuDeviceSpec {
                index: 0,
                name: "RTX 5080".into(),
                vram_total_mb: 16_384,
                vram_free_mb: 15_000,
                mem_bw_gbps: 960.0,
                compute_tflops_fp16: 120.0,
                pcie_gen: 5,
                pcie_lanes: 16,
                bw_provenance: "measured".into(),
            }];
        }
        lan_state
            .cluster_supervisor
            .container_orchestrator
            .set_drain_hooks(Arc::new(NoopInferenceDrainHooks));
        lan_state
            .cluster_supervisor
            .container_orchestrator
            .set_launcher(Arc::new(NoopLauncher));

        let (addr, tx, handle) = start_lan_server(Arc::clone(&lan_state), 0).await.unwrap();
        let client = reqwest::Client::new();
        let base = format!("http://127.0.0.1:{}", addr.port());

        let start_val: Value = client
            .post(format!("{base}/train/start?fresh=1"))
            .json(&json!({
                "baseModel": "Qwen/Qwen2.5-7B-Instruct",
                "method": "sft",
                "trainerBackend": "unsloth"
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(start_val["ok"], true, "start failed: {start_val}");
        assert_eq!(start_val["containerEngine"], true);
        assert!(lan_state.cluster_supervisor.is_container_training_active());
        assert!(lan_state.evaluate_training_lock_state().active_locked);

        // Pause-for-query must NOT write stop-requested.flag when continuous container training is active,
        // and must release the training lock so live inference immediately reclaims the GPU!
        let pause_val: Value = client
            .post(format!("{base}/train/pause-for-query"))
            .json(&json!({ "reason": "user_query_test", "idleResumeSecs": 60 }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(pause_val["ok"], true);
        assert!(
            !lan_state
                .effective_training_state_dir()
                .join("stop-requested.flag")
                .exists(),
            "pause-for-query must not kill continuous container run via stop-requested.flag"
        );
        let pause_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while std::time::Instant::now() < pause_deadline {
            if lan_state
                .cluster_supervisor
                .container_orchestrator
                .is_paused()
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(lan_state
            .cluster_supervisor
            .container_orchestrator
            .is_paused());
        let paused_lock = lan_state.evaluate_training_lock_state();
        assert!(!paused_lock.active_locked);
        assert!(paused_lock.paused_for_query);

        // Resume clears pause-for-query.json and unpauses cleanly without 409 Conflict
        let resume_val: Value = client
            .post(format!("{base}/train/resume"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resume_val["ok"], true);
        assert_eq!(resume_val["resumed"], true);
        let resume_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while std::time::Instant::now() < resume_deadline {
            if !lan_state
                .cluster_supervisor
                .container_orchestrator
                .is_paused()
            {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(!lan_state
            .cluster_supervisor
            .container_orchestrator
            .is_paused());
        assert!(lan_state.evaluate_training_lock_state().active_locked);

        let stop_val: Value = client
            .post(format!("{base}/train/stop"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(stop_val["ok"], true);
        assert_eq!(stop_val["containerStopped"], true);
        assert!(!lan_state.cluster_supervisor.is_container_training_active());

        let _ = tx.send(());
        let _ = handle.await;
    }

    #[test]
    fn boundary_fail_fast_rejects_tailscale_and_public_ips_and_allows_private_lan() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let cfg_store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let st = LanServerState::new(
            Arc::new(TelemetryStore::new(&state_dir, None)),
            Arc::clone(&cfg_store),
            Arc::new(LanPairingManager::new(Arc::clone(&cfg_store))),
            Arc::new(OllamaCatalogService::new(Arc::clone(&cfg_store))),
            Arc::new(ServerModeController::new(None, Some(state_dir))),
        );

        assert!(check_lan_or_cluster_pairing_boundary(&st, "127.0.0.1".parse().unwrap()).is_ok());
        assert!(check_lan_or_cluster_pairing_boundary(&st, "192.168.1.50".parse().unwrap()).is_ok());
        assert!(check_lan_or_cluster_pairing_boundary(&st, "100.64.12.34".parse().unwrap()).is_err());
        assert!(check_lan_or_cluster_pairing_boundary(&st, "100.127.255.1".parse().unwrap()).is_err());
        assert!(check_lan_or_cluster_pairing_boundary(&st, "8.8.8.8".parse().unwrap()).is_err());
    }

    #[test]
    fn host_mode_direct_ethernet_169_254_boundary_allows_wired_and_blocks_tailscale_public_wifi() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let cfg_store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = cfg_store.load();
        cfg.role = crate::models::OfloRole::Host;
        cfg.network_link_mode = crate::cluster::models::ClusterNetworkLinkMode::Ethernet;
        cfg_store.save(cfg, false).unwrap();

        let mut st = LanServerState::new(
            Arc::new(TelemetryStore::new(&state_dir, None)),
            Arc::clone(&cfg_store),
            Arc::new(LanPairingManager::new(Arc::clone(&cfg_store))),
            Arc::new(OllamaCatalogService::new(Arc::clone(&cfg_store))),
            Arc::new(ServerModeController::new(None, Some(state_dir))),
        );
        let ll_peer: IpAddr = "169.254.42.11".parse().unwrap();
        let ts_peer: IpAddr = "100.64.0.1".parse().unwrap();
        let pub_peer: IpAddr = "8.8.8.8".parse().unwrap();

        // Physical wired link-local NIC present -> Host mode MUST allow 169.254.x.x
        Arc::get_mut(&mut st.cluster_supervisor)
            .unwrap()
            .wired_link_local_nic_override = Some(true);
        assert!(check_lan_or_cluster_pairing_boundary(&st, ll_peer).is_ok());
        // Tailscale and public IPs stay strictly rejected even in Host + Ethernet Direct mode
        assert!(check_lan_or_cluster_pairing_boundary(&st, ts_peer).is_err());
        assert!(check_lan_or_cluster_pairing_boundary(&st, pub_peer).is_err());

        // Without a physical wired link-local NIC -> 169.254.x.x is rejected
        Arc::get_mut(&mut st.cluster_supervisor)
            .unwrap()
            .wired_link_local_nic_override = Some(false);
        assert!(check_lan_or_cluster_pairing_boundary(&st, ll_peer).is_err());

        // Switch Host to WifiLan -> 169.254.x.x rejected even if wired NIC override is true
        Arc::get_mut(&mut st.cluster_supervisor)
            .unwrap()
            .wired_link_local_nic_override = Some(true);
        let mut wifi_cfg = cfg_store.load();
        wifi_cfg.network_link_mode = crate::cluster::models::ClusterNetworkLinkMode::Wifi;
        cfg_store.save(wifi_cfg, false).unwrap();
        assert!(check_lan_or_cluster_pairing_boundary(&st, ll_peer).is_err());
    }
}
