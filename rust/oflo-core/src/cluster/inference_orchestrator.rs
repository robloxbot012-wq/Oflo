//! Dedicated typed state-machine actor for live Cluster Mode inference orchestration.
//!
//! Isolates all inference topology reconciliation, draining, PID-only `llama-server` reload,
//! out-of-band RPC peer monitoring, speculative draft auto-demotion, and training preemption
//! out of `supervisor.rs` into a single-writer actor whose state transitions are enforced by
//! the Rust type system.

use crate::cluster::compute_planner::{
    plan_inference_pool_with_options, InferencePoolOptions, InferencePoolPlan,
};
use crate::cluster::models::{
    DraftHelperAssignment, InferencePoolMode, NodeActivitySummary, PipelineInferenceStage,
    RouterBackendsPushPayload, WireLinkClass, WorkUnitSpec,
};
use crate::engine::{
    compute_rpc_load_timeout, reconfigure_rpc_pool_atomic_with_options, RpcPoolReconfigureOptions,
    RpcPoolReconfigureOutcome,
};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Bounded auto-drain grace window while waiting for in-flight inference streams to finish.
pub const DEFAULT_DRAIN_GRACE_MS: u64 = 6_000;
/// Polling cadence against `GET /internal/cluster/pool-stats` during `Draining`.
pub const DRAIN_POLL_INTERVAL_MS: u64 = 150;
/// Base wait for remote workers to transition into `WorkerPhase::RpcServing` after assignment.
/// Production dynamically scales via [`compute_rpc_worker_ready_timeout`] (`30s + 1s/GiB`, cap `180s`).
pub const DEFAULT_RPC_WORKER_READY_TIMEOUT_MS: u64 = 30_000;

/// Computes the dynamic `RpcServing` ready timeout: `30s + 1s/GiB`, capped at `180s`,
/// so large multi-shard models never false-timeout during worker load while small models fail fast.
pub fn compute_rpc_worker_ready_timeout(model_size_bytes: u64) -> Duration {
    const GIB: u64 = 1024 * 1024 * 1024;
    let gibs = model_size_bytes / GIB;
    let secs = 30u64.saturating_add(gibs).min(180);
    Duration::from_secs(secs)
}
/// Minimum speculative tokens before closed-loop acceptance-rate demotion can trigger.
pub const SPECULATIVE_DEMOTE_MIN_TOKENS: u64 = 200;
/// Acceptance rate floor below which `SpeculativeDraft` demotes to `ParallelSlots` without restart.
pub const SPECULATIVE_DEMOTE_ACCEPT_FLOOR: f64 = 0.25;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveTopology {
    pub pool_mode: InferencePoolMode,
    pub applied_fingerprint: String,
    pub device_order: Vec<String>,
    pub rpc_endpoints: Vec<String>,
    pub tensor_split: Vec<f64>,
    pub pipeline_stages: Vec<PipelineInferenceStage>,
    pub node_activities: Vec<NodeActivitySummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_assignment: Option<DraftHelperAssignment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_tok_per_sec: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_accept_rate: Option<f64>,
}

impl Default for ActiveTopology {
    fn default() -> Self {
        Self {
            pool_mode: InferencePoolMode::Solo,
            applied_fingerprint: String::new(),
            device_order: Vec::new(),
            rpc_endpoints: Vec::new(),
            tensor_split: Vec::new(),
            pipeline_stages: Vec::new(),
            node_activities: Vec::new(),
            draft_assignment: None,
            measured_tok_per_sec: None,
            speculative_accept_rate: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransitionReason {
    Startup,
    LeaseChanged,
    ConfigChanged,
    ModelChanged,
    PeerUnhealthy,
    DraftDemoted,
    TrainingResumed,
    PeriodicHealthCheck,
}

/// Explicit typed state machine preventing illegal combinations (e.g., running RPC reload
/// during active training, or losing the previous known-good rollback topology).
#[derive(Debug, Clone)]
pub enum OrchestratorState {
    Solo(ActiveTopology),
    WiredRpc(ActiveTopology),
    SpeculativeDraft(ActiveTopology),
    ParallelSlots(ActiveTopology),
    Hybrid(ActiveTopology),
    Draining {
        previous: Box<ActiveTopology>,
        target: Box<InferencePoolPlan>,
        started_at: Instant,
        deadline: Instant,
        reason: TransitionReason,
    },
    Reconfiguring {
        previous: Box<ActiveTopology>,
        target: Box<InferencePoolPlan>,
        started_at: Instant,
        reason: TransitionReason,
    },
    TrainingPaused {
        resume_hint_fingerprint: Option<String>,
        paused_at: DateTime<Utc>,
    },
}

impl OrchestratorState {
    pub fn phase_label(&self) -> &'static str {
        match self {
            Self::Solo(_) => "solo",
            Self::WiredRpc(_) => "wired_rpc",
            Self::SpeculativeDraft(_) => "speculative_draft",
            Self::ParallelSlots(_) => "parallel_slots",
            Self::Hybrid(_) => "hybrid",
            Self::Draining { .. } => "draining",
            Self::Reconfiguring { .. } => "reconfiguring",
            Self::TrainingPaused { .. } => "training_paused",
        }
    }

    pub fn pool_mode(&self) -> InferencePoolMode {
        match self {
            Self::Solo(_) => InferencePoolMode::Solo,
            Self::WiredRpc(_) => InferencePoolMode::WiredRpc,
            Self::SpeculativeDraft(_) => InferencePoolMode::SpeculativeDraft,
            Self::ParallelSlots(_) => InferencePoolMode::ParallelSlots,
            Self::Hybrid(_) => InferencePoolMode::Hybrid,
            Self::Draining { previous, .. } | Self::Reconfiguring { previous, .. } => {
                previous.pool_mode
            }
            Self::TrainingPaused { .. } => InferencePoolMode::Solo,
        }
    }

    pub fn active_topology(&self) -> Option<&ActiveTopology> {
        match self {
            Self::Solo(t)
            | Self::WiredRpc(t)
            | Self::SpeculativeDraft(t)
            | Self::ParallelSlots(t)
            | Self::Hybrid(t) => Some(t),
            Self::Draining { previous, .. } | Self::Reconfiguring { previous, .. } => {
                Some(previous)
            }
            Self::TrainingPaused { .. } => None,
        }
    }

    pub fn from_active(topo: ActiveTopology) -> Self {
        match topo.pool_mode {
            InferencePoolMode::Solo => Self::Solo(topo),
            InferencePoolMode::WiredRpc => Self::WiredRpc(topo),
            InferencePoolMode::SpeculativeDraft => Self::SpeculativeDraft(topo),
            InferencePoolMode::ParallelSlots => Self::ParallelSlots(topo),
            InferencePoolMode::Hybrid => Self::Hybrid(topo),
        }
    }
}

/// Read-only snapshot exposed on `GET /oflo/cluster/status` and consumed by WPF & CLI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct InferenceOrchestratorSnapshot {
    pub orchestrator_phase: String,
    pub pool_mode: InferencePoolMode,
    #[serde(default)]
    pub force_pipeline_pool: bool,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applied_topology_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

/// Events pushed from `ClusterSupervisorState` into the single-writer orchestrator actor.
#[derive(Debug, Clone)]
pub enum OrchestratorEvent {
    ReconcileRequested(TransitionReason),
    TrainingStarted,
    TrainingEnded,
    TelemetrySample {
        measured_tok_per_sec: Option<f64>,
        accepted_draft_tokens: u64,
        total_draft_tokens: u64,
    },
    Shutdown,
}

/// Checks whether an existing `engine-config.json` on disk still carries stale non-empty
/// `rpcEndpoints` from an earlier `WiredRpc` session so a cold-boot transition back to `Solo`
/// cleanly strips `--rpc` and relaunches fast local `CUDA0` inference.
fn engine_config_has_stale_rpc(state_dir: &std::path::Path, engine_dir: &std::path::Path) -> bool {
    let candidates = [
        engine_dir.join("engine-config.json"),
        state_dir.join("engine-config.json"),
    ];
    for path in candidates {
        if let Ok(raw) = std::fs::read_to_string(&path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                let has_rpc = match val.get("rpcEndpoints") {
                    Some(serde_json::Value::Array(arr)) => arr
                        .iter()
                        .any(|v| v.as_str().is_some_and(|s| !s.trim().is_empty())),
                    Some(serde_json::Value::String(s)) => !s.trim().is_empty(),
                    _ => false,
                };
                if has_rpc {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `true` iff transitioning from `prev` to `next` requires reloading the primary `oflo-engine`
/// (i.e. `--rpc`, `--device`, `--split-mode`, or `--tensor-split` changed).
/// Transitions between `Solo <-> ParallelSlots <-> SpeculativeDraft` return `false` for zero downtime.
pub fn requires_llama_server_restart(prev: &ActiveTopology, next: &InferencePoolPlan) -> bool {
    if prev.rpc_endpoints != next.rpc_endpoints {
        return true;
    }
    if prev.device_order != next.device_order {
        return true;
    }
    if prev.tensor_split.len() != next.tensor_split.len() {
        return true;
    }
    for (a, b) in prev.tensor_split.iter().zip(next.tensor_split.iter()) {
        if (a - b).abs() > 0.015 {
            return true;
        }
    }
    false
}

/// Zero-downtime restart predicate aware of embedded in-process Oflo v8 mode (`in-process-v8`).
///
/// Under `in_process_v8 == true`, attaching or detaching Elastic Draft Helpers or switching
/// between `Solo <-> SpeculativeDraft <-> ParallelSlots` flips `InProcessVerifyBackend` live
/// inside `jstack-router` with ZERO model kill+reload; only remote `oflo-rpc` stage endpoint
/// changes require re-binding stages.
pub fn requires_engine_restart_for_mode(
    prev: &ActiveTopology,
    next: &InferencePoolPlan,
    in_process_v8: bool,
) -> bool {
    if !in_process_v8 {
        return requires_llama_server_restart(prev, next);
    }
    prev.rpc_endpoints != next.rpc_endpoints
}

/// Builds a `/router/cluster/config` live-toggle payload for zero-downtime `InProcessVerifyBackend`
/// speculative mode flips inside `jstack-router`.
pub fn build_in_process_speculative_toggle_payload(
    cluster_epoch: u64,
    active: bool,
    helpers: &[serde_json::Value],
    initial_k: Option<usize>,
    max_k: Option<usize>,
) -> serde_json::Value {
    json!({
        "active": active,
        "clusterEpoch": cluster_epoch.max(1),
        "useInProcessVerifyBackend": true,
        "helpers": helpers,
        "initialK": initial_k.unwrap_or(5),
        "maxK": max_k.unwrap_or(10),
    })
}

/// Estimates link throughput (bytes/sec) from `WireLinkClass` for physics-scaled RPC load timeouts.
pub fn estimate_link_bytes_per_sec(link: WireLinkClass) -> u64 {
    match link {
        WireLinkClass::EthernetDirect => 250 * 1024 * 1024, // ~2.0–2.5 Gbps effective
        WireLinkClass::EthernetSwitch => 110 * 1024 * 1024, // ~1.0 Gbps effective
        WireLinkClass::LanWifi => 35 * 1024 * 1024,         // ~280–350 Mbps Wi-Fi effective
    }
}

/// Pure planning inputs collected from `ClusterSupervisorState` on each reconcile tick.
#[derive(Debug, Clone)]
pub struct ReconcileInput {
    pub cluster_epoch: u64,
    pub coordinator_ip: String,
    pub auth_token: String,
    pub primary_node: crate::cluster::models::ClusterNodeCapability,
    pub remote_workers: Vec<crate::cluster::models::ClusterNodeCapability>,
    pub model_tag: String,
    pub model_digest: String,
    pub model_gguf_mb: u64,
    pub kv_cache_mb: u64,
    pub primary_max_slots: u32,
    pub ctx_size: u32,
    pub options: InferencePoolOptions,
    pub training_active: bool,
    pub router_base_url: String,
    pub state_dir: PathBuf,
    pub engine_dir: PathBuf,
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Injectable I/O boundary so the entire state machine can be exhaustively verified in unit tests
/// without requiring live GPUs or spawning real OS processes.
pub trait OrchestratorRuntimeHooks: Send + Sync {
    fn collect_input(&self) -> ReconcileInput;
    fn is_training_active(&self) -> bool;
    fn assign_worker_units(&self, plan: &InferencePoolPlan);
    fn clear_inference_work_units(&self);
    fn workers_rpc_ready(&self, node_ids: &[String]) -> bool;
    fn workers_draft_ready(&self, _node_ids: &[String]) -> bool {
        true
    }
    fn set_router_reconfiguring(
        &self,
        router_base_url: String,
        reconfiguring: bool,
        hold_timeout_ms: u64,
    ) -> BoxFuture<'_, Result<(), String>>;
    fn query_router_active_slots(
        &self,
        router_base_url: String,
    ) -> BoxFuture<'_, Result<(usize, Option<f64>), String>>;
    fn push_router_backends(
        &self,
        router_base_url: String,
        payload: RouterBackendsPushPayload,
    ) -> BoxFuture<'_, Result<(), String>>;
    fn push_router_bridge_config(
        &self,
        router_base_url: String,
        draft: Option<DraftHelperAssignment>,
        cluster_epoch: u64,
        auth_token: String,
    ) -> BoxFuture<'_, Result<(), String>>;
    fn reload_llama_server(
        &self,
        state_dir: PathBuf,
        engine_dir: PathBuf,
        opts: RpcPoolReconfigureOptions,
    ) -> BoxFuture<'_, Result<RpcPoolReconfigureOutcome, String>>;
    fn start_verifyd_speculative(
        &self,
        _state_dir: PathBuf,
        _engine_dir: PathBuf,
        _verifyd_port: u16,
        _load_timeout: Duration,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn stop_verifyd_speculative(
        &self,
        _state_dir: PathBuf,
        _verifyd_port: u16,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    /// Deterministically releases all Strata VRAM/RAM/file-mapping buffers before scheduled training starts.
    fn drain_local_strata_for_training(
        &self,
        _state_dir: PathBuf,
        _engine_dir: PathBuf,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn verify_verifyd_healthy(&self, _verifyd_port: u16) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn verify_router_healthy(&self, _router_base_url: String) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn ensure_router_running(
        &self,
        _state_dir: PathBuf,
        _engine_dir: PathBuf,
        _router_base_url: String,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
    fn verify_engine_props_healthy(&self) -> BoxFuture<'_, Result<(), String>>;
}

/// Live HTTP + process implementation of `OrchestratorRuntimeHooks` used by `ClusterSupervisorState`.
pub struct LiveOrchestratorHooks<FCollect, FTrain, FAssign, FClear, FReady, FDraftReady> {
    pub collect_fn: FCollect,
    pub training_fn: FTrain,
    pub assign_fn: FAssign,
    pub clear_fn: FClear,
    pub rpc_ready_fn: FReady,
    pub draft_ready_fn: FDraftReady,
    pub http: reqwest::Client,
}

impl<FCollect, FTrain, FAssign, FClear, FReady, FDraftReady> OrchestratorRuntimeHooks
    for LiveOrchestratorHooks<FCollect, FTrain, FAssign, FClear, FReady, FDraftReady>
where
    FCollect: Fn() -> ReconcileInput + Send + Sync,
    FTrain: Fn() -> bool + Send + Sync,
    FAssign: Fn(&InferencePoolPlan) + Send + Sync,
    FClear: Fn() + Send + Sync,
    FReady: Fn(&[String]) -> bool + Send + Sync,
    FDraftReady: Fn(&[String]) -> bool + Send + Sync,
{
    fn collect_input(&self) -> ReconcileInput {
        (self.collect_fn)()
    }

    fn is_training_active(&self) -> bool {
        (self.training_fn)()
    }

    fn assign_worker_units(&self, plan: &InferencePoolPlan) {
        (self.assign_fn)(plan)
    }

    fn clear_inference_work_units(&self) {
        (self.clear_fn)()
    }

    fn workers_rpc_ready(&self, node_ids: &[String]) -> bool {
        (self.rpc_ready_fn)(node_ids)
    }

    fn workers_draft_ready(&self, node_ids: &[String]) -> bool {
        (self.draft_ready_fn)(node_ids)
    }

    fn set_router_reconfiguring(
        &self,
        router_base_url: String,
        reconfiguring: bool,
        hold_timeout_ms: u64,
    ) -> BoxFuture<'_, Result<(), String>> {
        let client = self.http.clone();
        Box::pin(async move {
            let base = router_base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Ok(());
            }
            let url = format!("{base}/internal/cluster/reconfiguring");
            let resp = client
                .post(&url)
                .json(&json!({
                    "rpcReconfiguring": reconfiguring,
                    "holdTimeoutMs": hold_timeout_ms
                }))
                .send()
                .await
                .map_err(|e| format!("POST {url} failed: {e}"))?;
            if resp.status().is_success() {
                Ok(())
            } else {
                Err(format!("POST {url} returned HTTP {}", resp.status()))
            }
        })
    }

    fn query_router_active_slots(
        &self,
        router_base_url: String,
    ) -> BoxFuture<'_, Result<(usize, Option<f64>), String>> {
        let client = self.http.clone();
        Box::pin(async move {
            let base = router_base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Ok((0, None));
            }
            let url = format!("{base}/internal/cluster/pool-stats");
            let resp = client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("GET {url} failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("GET {url} returned HTTP {}", resp.status()));
            }
            let val: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| format!("GET {url} invalid JSON: {e}"))?;
            let active = val
                .get("totalActiveSlots")
                .and_then(|v| v.as_u64())
                .unwrap_or_else(|| {
                    val.get("backends")
                        .and_then(|b| b.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.get("activeSlots").and_then(|v| v.as_u64()))
                                .sum()
                        })
                        .unwrap_or(0)
                }) as usize;
            let tps = val
                .get("measuredTokPerSec")
                .and_then(|v| v.as_f64())
                .filter(|&v| v > 0.0);
            Ok((active, tps))
        })
    }

    fn push_router_backends(
        &self,
        router_base_url: String,
        mut payload: RouterBackendsPushPayload,
    ) -> BoxFuture<'_, Result<(), String>> {
        // Gate remote SlotWorkers on live `SlotServing` readiness so jstack-router never routes
        // prompts to an unready or failed worker port (:11442).
        if !payload.workers.is_empty() {
            payload
                .workers
                .retain(|w| (self.draft_ready_fn)(std::slice::from_ref(&w.node_id)));
        }
        let client = self.http.clone();
        Box::pin(async move {
            let base = router_base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Ok(());
            }
            let url = format!("{base}/internal/cluster/backends");
            let resp = client
                .post(&url)
                .json(&payload)
                .send()
                .await
                .map_err(|e| format!("POST {url} failed: {e}"))?;
            if resp.status().is_success() {
                Ok(())
            } else {
                Err(format!("POST {url} returned HTTP {}", resp.status()))
            }
        })
    }

    fn push_router_bridge_config(
        &self,
        router_base_url: String,
        draft: Option<DraftHelperAssignment>,
        cluster_epoch: u64,
        auth_token: String,
    ) -> BoxFuture<'_, Result<(), String>> {
        let client = self.http.clone();
        Box::pin(async move {
            let base = router_base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Ok(());
            }
            let url = format!("{base}/router/cluster/config");
            let body = if let Some(d) = draft {
                let (ip, port) = parse_helper_ip_port(&d.helper_url)
                    .unwrap_or_else(|| ("127.0.0.1".to_string(), crate::cluster::models::DEFAULT_HELPER_DRAFT_PORT));
                let verifyd_port = crate::cluster::models::DEFAULT_VERIFYD_PORT;
                json!({
                    "active": true,
                    "clusterEpoch": cluster_epoch.max(1),
                    "verifydUrl": format!("http://127.0.0.1:{verifyd_port}"),
                    "activeBackboneNodes": 1,
                    "initialK": 5,
                    "maxK": 10,
                    "helpers": [{
                        "helperId": d.node_id,
                        "ip": ip,
                        "port": port,
                        "linkClass": if d.link_class.is_wired() { "wiredEthernet" } else { "wifi" },
                        "apiKey": auth_token
                    }]
                })
            } else {
                json!({
                    "active": false,
                    "clusterEpoch": cluster_epoch,
                    "helpers": []
                })
            };
            let resp = client
                .post(&url)
                .json(&body)
                .send()
                .await
                .map_err(|e| format!("POST {url} failed: {e}"))?;
            if resp.status().is_success() {
                Ok(())
            } else {
                Err(format!("POST {url} returned HTTP {}", resp.status()))
            }
        })
    }

    fn reload_llama_server(
        &self,
        state_dir: PathBuf,
        engine_dir: PathBuf,
        opts: RpcPoolReconfigureOptions,
    ) -> BoxFuture<'_, Result<RpcPoolReconfigureOutcome, String>> {
        Box::pin(async move {
            reconfigure_rpc_pool_atomic_with_options(&state_dir, &engine_dir, &opts).await
        })
    }

    fn start_verifyd_speculative(
        &self,
        state_dir: PathBuf,
        engine_dir: PathBuf,
        verifyd_port: u16,
        load_timeout: Duration,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            crate::engine::start_verifyd_for_speculative(
                &state_dir,
                &engine_dir,
                verifyd_port,
                load_timeout,
            )
            .await
        })
    }

    fn stop_verifyd_speculative(
        &self,
        state_dir: PathBuf,
        verifyd_port: u16,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            let _ = crate::engine::stop_verifyd_if_running(&state_dir, verifyd_port);
            Ok(())
        })
    }

    fn drain_local_strata_for_training(
        &self,
        state_dir: PathBuf,
        _engine_dir: PathBuf,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            let _ = crate::engine::stop_verifyd_if_running(
                &state_dir,
                crate::cluster::models::DEFAULT_VERIFYD_PORT,
            );
            let _ = crate::cluster::container_train::drain_local_inference_processes("local").await;
            Ok(())
        })
    }

    fn verify_verifyd_healthy(&self, verifyd_port: u16) -> BoxFuture<'_, Result<(), String>> {
        let client = self.http.clone();
        Box::pin(async move {
            let url = format!("http://127.0.0.1:{verifyd_port}/health");
            let resp = client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("GET {url} failed: {e}"))?;
            if !resp.status().is_success() {
                return Err(format!("GET {url} returned HTTP {}", resp.status()));
            }
            let val: serde_json::Value = resp
                .json()
                .await
                .map_err(|e| format!("GET {url} invalid JSON: {e}"))?;
            if val.get("available").and_then(|v| v.as_bool()).unwrap_or(false) {
                Ok(())
            } else {
                Err("oflo-verifyd reported available=false".to_string())
            }
        })
    }

    fn verify_router_healthy(&self, router_base_url: String) -> BoxFuture<'_, Result<(), String>> {
        let client = self.http.clone();
        Box::pin(async move {
            let base = router_base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Ok(());
            }
            let url = format!("{base}/internal/cluster/pool-stats");
            let resp = client
                .get(&url)
                .send()
                .await
                .map_err(|e| format!("GET {url} failed: {e}"))?;
            let ok = resp.status().is_success();
            let _ = resp.bytes().await;
            if ok {
                Ok(())
            } else {
                Err(format!("GET {url} returned non-2xx"))
            }
        })
    }

    fn ensure_router_running(
        &self,
        state_dir: PathBuf,
        engine_dir: PathBuf,
        router_base_url: String,
    ) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async move {
            let port = parse_helper_ip_port(&router_base_url)
                .map(|(_, p)| p)
                .unwrap_or(crate::engine::DEFAULT_ROUTER_PORT);
            let cfg_path = state_dir.join("engine-config.json");
            let effective_cfg = if cfg_path.is_file() {
                cfg_path
            } else {
                engine_dir.join("engine-config.json")
            };
            crate::engine::ensure_jstack_router_running_after_rpc_reload(
                &state_dir,
                &engine_dir,
                &effective_cfg,
                port,
            )
            .await;
            Ok(())
        })
    }

    fn verify_engine_props_healthy(&self) -> BoxFuture<'_, Result<(), String>> {
        let client = self.http.clone();
        Box::pin(async move {
            let resp = client
                .get("http://127.0.0.1:11436/health")
                .timeout(Duration::from_secs(3))
                .send()
                .await
                .map_err(|e| format!("GET /health failed: {e}"))?;
            let status = resp.status();
            let _ = resp.bytes().await;
            if status.is_success() {
                Ok(())
            } else {
                Err(format!("GET /health returned HTTP {}", status))
            }
        })
    }
}

/// Cloneable handle held by `ClusterSupervisorState` to send events and read snapshots lock-free.
#[derive(Clone)]
pub struct InferenceOrchestratorHandle {
    tx: mpsc::UnboundedSender<OrchestratorEvent>,
    snapshot: Arc<Mutex<InferenceOrchestratorSnapshot>>,
    draft_demoted: Arc<AtomicBool>,
}

impl InferenceOrchestratorHandle {
    pub fn request_reconcile(&self, reason: TransitionReason) {
        let _ = self.tx.send(OrchestratorEvent::ReconcileRequested(reason));
    }

    pub fn notify_training_started(&self) {
        let _ = self.tx.send(OrchestratorEvent::TrainingStarted);
    }

    pub fn notify_training_ended(&self) {
        let _ = self.tx.send(OrchestratorEvent::TrainingEnded);
    }

    pub fn record_telemetry(
        &self,
        measured_tok_per_sec: Option<f64>,
        accepted_draft_tokens: u64,
        total_draft_tokens: u64,
    ) {
        let _ = self.tx.send(OrchestratorEvent::TelemetrySample {
            measured_tok_per_sec,
            accepted_draft_tokens,
            total_draft_tokens,
        });
    }

    pub fn shutdown(&self) {
        let _ = self.tx.send(OrchestratorEvent::Shutdown);
    }

    pub fn is_draft_demoted(&self) -> bool {
        self.draft_demoted.load(Ordering::Acquire)
    }

    pub fn snapshot(&self) -> InferenceOrchestratorSnapshot {
        self.snapshot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// Cooldown before retrying an identical topology fingerprint after a failed `llama-server` reload,
/// preventing infinite crash/disconnect loops while allowing instant retry on explicit config/model change.
const FAILED_RELOAD_COOLDOWN: Duration = Duration::from_secs(45);
/// Base cooldown after an RPC pool launch fails before retrying RPC again; escalates exponentially
/// (120s -> 300s -> 600s -> 1800s cap) so flaky RPC peers NEVER cause a start/restart thrash loop.
const RPC_DEMOTE_COOLDOWN: Duration = Duration::from_secs(120);

#[inline]
fn rpc_demote_backoff(consecutive_failures: u32) -> Duration {
    match consecutive_failures {
        0 | 1 => RPC_DEMOTE_COOLDOWN,
        2 => Duration::from_secs(300),
        3 => Duration::from_secs(600),
        _ => Duration::from_secs(1800),
    }
}

/// Core single-writer actor driving `OrchestratorState`.
pub struct InferenceOrchestratorActor {
    state: OrchestratorState,
    hooks: Arc<dyn OrchestratorRuntimeHooks>,
    snapshot: Arc<Mutex<InferenceOrchestratorSnapshot>>,
    draft_demoted_flag: Arc<AtomicBool>,
    drain_grace: Duration,
    worker_ready_timeout: Duration,
    draft_demoted: bool,
    force_pipeline_pool: bool,
    last_error: Option<String>,
    last_failed_fingerprint: Option<String>,
    last_failed_at: Option<Instant>,
    rpc_demoted_until: Option<Instant>,
    consecutive_rpc_failures: u32,
    consecutive_health_failures: u32,
}

impl InferenceOrchestratorActor {
    pub fn spawn(
        hooks: Arc<dyn OrchestratorRuntimeHooks>,
        drain_grace: Duration,
        worker_ready_timeout: Duration,
    ) -> (InferenceOrchestratorHandle, tokio::task::JoinHandle<()>) {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let snapshot = Arc::new(Mutex::new(InferenceOrchestratorSnapshot {
            orchestrator_phase: "solo".to_string(),
            pool_mode: InferencePoolMode::Solo,
            ..InferenceOrchestratorSnapshot::default()
        }));
        let draft_demoted_flag = Arc::new(AtomicBool::new(false));
        let handle = InferenceOrchestratorHandle {
            tx,
            snapshot: Arc::clone(&snapshot),
            draft_demoted: Arc::clone(&draft_demoted_flag),
        };
        let mut actor = Self {
            state: OrchestratorState::Solo(ActiveTopology::default()),
            hooks,
            snapshot,
            draft_demoted_flag,
            drain_grace,
            worker_ready_timeout,
            draft_demoted: false,
            force_pipeline_pool: false,
            last_error: None,
            last_failed_fingerprint: None,
            last_failed_at: None,
            rpc_demoted_until: None,
            consecutive_rpc_failures: 0,
            consecutive_health_failures: 0,
        };
        let join = tokio::spawn(async move {
            let mut health_tick = tokio::time::interval(Duration::from_secs(10));
            health_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            health_tick.tick().await; // skip immediate tick at t=0
            loop {
                tokio::select! {
                    ev_opt = rx.recv() => {
                        match ev_opt {
                            Some(OrchestratorEvent::Shutdown) | None => break,
                            Some(OrchestratorEvent::ReconcileRequested(mut best_reason)) => {
                                // Coalesce bursty ReconcileRequested events queued during reloads.
                                let mut deferred: Vec<OrchestratorEvent> = Vec::new();
                                let mut shutdown = false;
                                while let Ok(next) = rx.try_recv() {
                                    match next {
                                        OrchestratorEvent::Shutdown => {
                                            shutdown = true;
                                            break;
                                        }
                                        OrchestratorEvent::ReconcileRequested(r) => {
                                            if reconcile_reason_priority(&r) > reconcile_reason_priority(&best_reason) {
                                                best_reason = r;
                                            }
                                        }
                                        other => deferred.push(other),
                                    }
                                }
                                if shutdown {
                                    break;
                                }
                                actor.handle_event(OrchestratorEvent::ReconcileRequested(best_reason)).await;
                                for ev in deferred {
                                    actor.handle_event(ev).await;
                                }
                            }
                            Some(other) => actor.handle_event(other).await,
                        }
                    }
                    _ = health_tick.tick() => {
                        actor.handle_event(OrchestratorEvent::ReconcileRequested(
                            TransitionReason::PeriodicHealthCheck,
                        )).await;
                    }
                }
            }
        });
        (handle, join)
    }

    fn publish_snapshot(&self) {
        let topo = self.state.active_topology();
        let snap = InferenceOrchestratorSnapshot {
            orchestrator_phase: self.state.phase_label().to_string(),
            pool_mode: self.state.pool_mode(),
            force_pipeline_pool: self.force_pipeline_pool,
            device_order: topo.map(|t| t.device_order.clone()).unwrap_or_default(),
            tensor_split: topo.map(|t| t.tensor_split.clone()).unwrap_or_default(),
            pipeline_stages: topo.map(|t| t.pipeline_stages.clone()).unwrap_or_default(),
            node_activities: topo.map(|t| t.node_activities.clone()).unwrap_or_default(),
            measured_tok_per_sec: topo.and_then(|t| t.measured_tok_per_sec),
            speculative_accept_rate: topo.and_then(|t| t.speculative_accept_rate),
            applied_topology_fingerprint: topo
                .map(|t| t.applied_fingerprint.clone())
                .filter(|s| !s.is_empty()),
            last_error: self.last_error.clone(),
        };
        *self.snapshot.lock().unwrap_or_else(|e| e.into_inner()) = snap;
    }

    fn set_draft_demoted(&mut self, demoted: bool) {
        self.draft_demoted = demoted;
        self.draft_demoted_flag.store(demoted, Ordering::Release);
    }

    async fn enter_training_paused(&mut self) {
        let prev_was_spec = self
            .state
            .active_topology()
            .is_some_and(|t| t.draft_assignment.is_some());
        let hint = self
            .state
            .active_topology()
            .map(|t| t.applied_fingerprint.clone())
            .filter(|s| !s.is_empty());
        let inp = self.hooks.collect_input();
        if prev_was_spec {
            let _ = self
                .hooks
                .push_router_bridge_config(
                    inp.router_base_url.clone(),
                    None,
                    inp.cluster_epoch,
                    inp.auth_token.clone(),
                )
                .await;
            let _ = self
                .hooks
                .stop_verifyd_speculative(
                    inp.state_dir.clone(),
                    crate::cluster::models::DEFAULT_VERIFYD_PORT,
                )
                .await;
        }
        let _ = self
            .hooks
            .drain_local_strata_for_training(inp.state_dir.clone(), inp.engine_dir.clone())
            .await;
        self.hooks.clear_inference_work_units();
        self.state = OrchestratorState::TrainingPaused {
            resume_hint_fingerprint: hint,
            paused_at: Utc::now(),
        };
        self.last_error = None;
        self.publish_snapshot();
    }

    async fn handle_event(&mut self, event: OrchestratorEvent) {
        match event {
            OrchestratorEvent::TrainingStarted => {
                if !self.hooks.is_training_active() {
                    return;
                }
                self.enter_training_paused().await;
            }
            OrchestratorEvent::TrainingEnded => {
                if !self.hooks.is_training_active()
                    && matches!(self.state, OrchestratorState::TrainingPaused { .. })
                {
                    self.state = OrchestratorState::Solo(ActiveTopology::default());
                    self.publish_snapshot();
                    self.reconcile(TransitionReason::TrainingResumed).await;
                }
            }
            OrchestratorEvent::TelemetrySample {
                measured_tok_per_sec,
                accepted_draft_tokens,
                total_draft_tokens,
            } => {
                let mut should_demote = false;
                if let Some(prev) = self.state.active_topology().cloned() {
                    let mut next = prev;
                    if let Some(tps) = measured_tok_per_sec.filter(|v| v.is_finite() && *v > 0.0) {
                        next.measured_tok_per_sec = Some(match next.measured_tok_per_sec {
                            Some(old) => ((0.35 * tps + 0.65 * old) * 100.0).round() / 100.0,
                            None => (tps * 100.0).round() / 100.0,
                        });
                    }
                    if total_draft_tokens > 0 {
                        let rate = (accepted_draft_tokens as f64) / (total_draft_tokens as f64);
                        next.speculative_accept_rate = Some((rate * 1000.0).round() / 1000.0);
                        if total_draft_tokens >= SPECULATIVE_DEMOTE_MIN_TOKENS
                            && rate < SPECULATIVE_DEMOTE_ACCEPT_FLOOR
                            && matches!(
                                next.pool_mode,
                                InferencePoolMode::SpeculativeDraft | InferencePoolMode::Hybrid
                            )
                            && next.draft_assignment.is_some()
                        {
                            should_demote = true;
                        }
                    }
                    self.state = OrchestratorState::from_active(next);
                    self.publish_snapshot();
                }
                if should_demote && !self.draft_demoted {
                    self.set_draft_demoted(true);
                    self.reconcile(TransitionReason::DraftDemoted).await;
                }
            }
            OrchestratorEvent::ReconcileRequested(reason) => {
                self.reconcile(reason).await;
            }
            OrchestratorEvent::Shutdown => {}
        }
    }

    async fn reconcile(&mut self, reason: TransitionReason) {
        if self.hooks.is_training_active() {
            if !matches!(self.state, OrchestratorState::TrainingPaused { .. }) {
                self.enter_training_paused().await;
            }
            return;
        }

        if matches!(self.state, OrchestratorState::TrainingPaused { .. }) {
            self.state = OrchestratorState::Solo(ActiveTopology::default());
        }

        let input = self.hooks.collect_input();
        if input.training_active {
            self.enter_training_paused().await;
            return;
        }

        // Reset draft demotion, RPC demotion, and failed-reload cooldown when model or config explicitly changes.
        if matches!(reason, TransitionReason::ModelChanged | TransitionReason::ConfigChanged) {
            self.set_draft_demoted(false);
            self.last_failed_fingerprint = None;
            self.last_failed_at = None;
            self.rpc_demoted_until = None;
            self.consecutive_rpc_failures = 0;
        }
        self.force_pipeline_pool = input.options.force_pipeline_pool;

        let mut opts = input.options.clone();
        opts.draft_demoted = opts.draft_demoted || self.draft_demoted;

        // If RPC was recently demoted after a live reload failure, plan Solo Strata cleanly
        // so inference stays alive instead of crash-looping every 30s.
        let rpc_temporarily_demoted = self
            .rpc_demoted_until
            .is_some_and(|until| Instant::now() < until);
        let planning_workers = if rpc_temporarily_demoted {
            &[][..]
        } else {
            &input.remote_workers[..]
        };

        let plan = plan_inference_pool_with_options(
            input.cluster_epoch,
            &input.coordinator_ip,
            &input.auth_token,
            &input.primary_node,
            planning_workers,
            &input.model_tag,
            &input.model_digest,
            input.model_gguf_mb,
            input.kv_cache_mb,
            input.primary_max_slots,
            input.ctx_size,
            &opts,
        );

        let previous = self
            .state
            .active_topology()
            .cloned()
            .unwrap_or_default();

        // Self-healing liveness probe: detect a dead llama-server OR oflo-verifyd OR dead jstack-router
        // (e.g. after AutoUpdate restart or GPU crash) even when topology fingerprint is unchanged!
        let verifyd_port = crate::cluster::models::DEFAULT_VERIFYD_PORT;
        let health_probe_res = if previous.draft_assignment.is_some() {
            self.hooks.verify_verifyd_healthy(verifyd_port).await
        } else {
            self.hooks.verify_engine_props_healthy().await
        };
        let mut engine_healthy = health_probe_res.is_ok();
        if engine_healthy {
            self.consecutive_health_failures = 0;
        } else if matches!(reason, TransitionReason::PeriodicHealthCheck)
            && !previous.applied_fingerprint.is_empty()
        {
            let err_str = health_probe_res
                .as_ref()
                .err()
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();
            let definitely_dead = err_str.contains("connection refused")
                || err_str.contains("os error 10061")
                || err_str.contains("refused");
            let active_slots = self
                .hooks
                .query_router_active_slots(input.router_base_url.clone())
                .await
                .map(|(active, _)| active)
                .unwrap_or(0);
            self.consecutive_health_failures = self.consecutive_health_failures.saturating_add(1);
            // Never kill a busy engine mid-inference on a transient /health timeout!
            if !definitely_dead && (active_slots > 0 || self.consecutive_health_failures < 3) {
                engine_healthy = true;
            }
        }

        // Ensure jstack-router (:11434) is ALWAYS alive on startup/reconcile (even before
        // oflo-engine finishes loading) so clients never receive "Remote inference router offline".
        if self
            .hooks
            .verify_router_healthy(input.router_base_url.clone())
            .await
            .is_err()
        {
            let _ = self
                .hooks
                .ensure_router_running(
                    input.state_dir.clone(),
                    input.engine_dir.clone(),
                    input.router_base_url.clone(),
                )
                .await;
            if engine_healthy {
                let _ = self
                    .hooks
                    .push_router_backends(
                        input.router_base_url.clone(),
                        plan.router_payload.clone(),
                    )
                    .await;
                let _ = self
                    .hooks
                    .push_router_bridge_config(
                        input.router_base_url.clone(),
                        plan.draft_assignment.clone(),
                        input.cluster_epoch,
                        input.auth_token.clone(),
                    )
                    .await;
            }
        }

        // Idempotency check: identical topology fingerprint never triggers redundant reloads
        // as long as the active inference engine itself is alive.
        if engine_healthy
            && !previous.applied_fingerprint.is_empty()
            && previous.applied_fingerprint == plan.desired_topology_fingerprint
        {
            let mut updated = previous;
            updated.node_activities = plan.node_activities.clone();
            updated.pipeline_stages = plan.per_node_layers.clone();
            self.state = OrchestratorState::from_active(updated);
            self.publish_snapshot();
            return;
        }

        let stale_disk_rpc = previous.applied_fingerprint.is_empty()
            && plan.rpc_endpoints.is_empty()
            && engine_config_has_stale_rpc(&input.state_dir, &input.engine_dir);
        let spec_changed = previous.draft_assignment.is_some()
            && plan.draft_assignment.is_some()
            && (matches!(
                reason,
                TransitionReason::ModelChanged | TransitionReason::ConfigChanged
            ) || previous.applied_fingerprint != plan.desired_topology_fingerprint);
        let entering_speculative = plan.draft_assignment.is_some()
            && (previous.draft_assignment.is_none() || !engine_healthy || spec_changed);
        let leaving_speculative =
            previous.draft_assignment.is_some() && plan.draft_assignment.is_none();
        let need_restart = requires_llama_server_restart(&previous, &plan)
            || stale_disk_rpc
            || (!engine_healthy && plan.draft_assignment.is_none())
            || (reason == TransitionReason::ModelChanged && !plan.rpc_endpoints.is_empty());

        // Fast path for Solo <-> ParallelSlots <-> SpeculativeDraft transitions.
        if !need_restart {
            if entering_speculative {
                // Swap primary oflo-engine (:11436) -> oflo-verifyd (:11441) cleanly while
                // keeping jstack-router (:11434) alive with hold-queue buffering!
                let hold_timeout_ms = 45_000_u64;
                let _ = self
                    .hooks
                    .set_router_reconfiguring(input.router_base_url.clone(), true, hold_timeout_ms)
                    .await;
                let drain_deadline = Instant::now() + self.drain_grace;
                while Instant::now() < drain_deadline {
                    if self.hooks.is_training_active() {
                        let _ = self
                            .hooks
                            .set_router_reconfiguring(
                                input.router_base_url.clone(),
                                false,
                                hold_timeout_ms,
                            )
                            .await;
                        self.hooks.clear_inference_work_units();
                        self.state = OrchestratorState::TrainingPaused {
                            resume_hint_fingerprint: None,
                            paused_at: Utc::now(),
                        };
                        self.publish_snapshot();
                        return;
                    }
                    match self
                        .hooks
                        .query_router_active_slots(input.router_base_url.clone())
                        .await
                    {
                        Ok((0, _)) | Err(_) => break,
                        Ok(_) => tokio::time::sleep(Duration::from_millis(DRAIN_POLL_INTERVAL_MS)).await,
                    }
                }
                if self.hooks.is_training_active() {
                    let _ = self
                        .hooks
                        .set_router_reconfiguring(
                            input.router_base_url.clone(),
                            false,
                            hold_timeout_ms,
                        )
                        .await;
                    self.hooks.clear_inference_work_units();
                    self.state = OrchestratorState::TrainingPaused {
                        resume_hint_fingerprint: None,
                        paused_at: Utc::now(),
                    };
                    self.publish_snapshot();
                    return;
                }
                self.hooks.assign_worker_units(&plan);
                let draft_node_ids: Vec<String> = plan
                    .assignments
                    .iter()
                    .filter(|a| matches!(a.work_unit, WorkUnitSpec::DraftHelper { .. }))
                    .map(|a| a.node_id.clone())
                    .collect();
                if !draft_node_ids.is_empty() {
                    let ready_deadline = Instant::now() + self.worker_ready_timeout;
                    while Instant::now() < ready_deadline {
                        if self.hooks.is_training_active() {
                            let _ = self
                                .hooks
                                .set_router_reconfiguring(
                                    input.router_base_url.clone(),
                                    false,
                                    hold_timeout_ms,
                                )
                                .await;
                            self.hooks.clear_inference_work_units();
                            self.state = OrchestratorState::TrainingPaused {
                                resume_hint_fingerprint: None,
                                paused_at: Utc::now(),
                            };
                            self.publish_snapshot();
                            return;
                        }
                        if self.hooks.workers_draft_ready(&draft_node_ids) {
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(150)).await;
                    }
                }
                let start_res = self
                    .hooks
                    .start_verifyd_speculative(
                        input.state_dir.clone(),
                        input.engine_dir.clone(),
                        verifyd_port,
                        Duration::from_secs(60),
                    )
                    .await;
                if let Err(err) = start_res {
                    // Self-heal: demote SpeculativeDraft cleanly, restore non-draft worker units,
                    // reload llama-server, and reconcile self.state to the restored topology!
                    self.last_error = Some(format!(
                        "oflo-verifyd startup failed (demoting to standard mode): {err}"
                    ));
                    self.set_draft_demoted(true);
                    let mut fallback_opts = input.options.clone();
                    fallback_opts.draft_demoted = true;
                    let fallback_plan = plan_inference_pool_with_options(
                        input.cluster_epoch,
                        &input.coordinator_ip,
                        &input.auth_token,
                        &input.primary_node,
                        &input.remote_workers,
                        &input.model_tag,
                        &input.model_digest,
                        input.model_gguf_mb,
                        input.kv_cache_mb,
                        input.primary_max_slots,
                        input.ctx_size,
                        &fallback_opts,
                    );
                    self.hooks.assign_worker_units(&fallback_plan);
                    let _ = self
                        .hooks
                        .push_router_bridge_config(
                            input.router_base_url.clone(),
                            None,
                            input.cluster_epoch,
                            input.auth_token.clone(),
                        )
                        .await;
                    let fallback_device_order = if fallback_plan.device_order.is_empty() {
                        vec!["CUDA0".to_string()]
                    } else {
                        fallback_plan.device_order.clone()
                    };
                    let reload_res = self
                        .hooks
                        .reload_llama_server(
                            input.state_dir.clone(),
                            input.engine_dir.clone(),
                            RpcPoolReconfigureOptions {
                                device_order: fallback_device_order,
                                rpc_endpoints: fallback_plan.rpc_endpoints.clone(),
                                tensor_split: if fallback_plan.tensor_split.is_empty() {
                                    None
                                } else {
                                    Some(fallback_plan.tensor_split.clone())
                                },
                                strata_plan: fallback_plan.strata_plan.clone(),
                                load_timeout: Duration::from_secs(60),
                                hold_timeout_ms,
                                router_reconfiguring_url: Some(input.router_base_url.clone()),
                            },
                        )
                        .await;
                    let _ = self
                        .hooks
                        .push_router_backends(
                            input.router_base_url.clone(),
                            fallback_plan.router_payload.clone(),
                        )
                        .await;
                    let _ = self
                        .hooks
                        .set_router_reconfiguring(
                            input.router_base_url.clone(),
                            false,
                            hold_timeout_ms,
                        )
                        .await;
                    match reload_res {
                        Ok(outcome) if outcome.ok => {
                            let restored_topo = ActiveTopology {
                                pool_mode: fallback_plan.pool_mode,
                                applied_fingerprint: fallback_plan
                                    .desired_topology_fingerprint
                                    .clone(),
                                device_order: fallback_plan.device_order.clone(),
                                rpc_endpoints: fallback_plan.rpc_endpoints.clone(),
                                tensor_split: fallback_plan.tensor_split.clone(),
                                pipeline_stages: fallback_plan.per_node_layers.clone(),
                                node_activities: fallback_plan.node_activities.clone(),
                                draft_assignment: None,
                                measured_tok_per_sec: previous.measured_tok_per_sec,
                                speculative_accept_rate: None,
                            };
                            self.state = OrchestratorState::from_active(restored_topo);
                        }
                        _ => {
                            let mut rolled_back = previous;
                            rolled_back.draft_assignment = None;
                            self.state = OrchestratorState::from_active(rolled_back);
                        }
                    }
                    self.publish_snapshot();
                    return;
                }
                let _ = self
                    .hooks
                    .push_router_backends(input.router_base_url.clone(), plan.router_payload.clone())
                    .await;
                let _ = self
                    .hooks
                    .push_router_bridge_config(
                        input.router_base_url.clone(),
                        plan.draft_assignment.clone(),
                        input.cluster_epoch,
                        input.auth_token.clone(),
                    )
                    .await;
                let _ = self
                    .hooks
                    .set_router_reconfiguring(input.router_base_url.clone(), false, hold_timeout_ms)
                    .await;
            } else {
                if leaving_speculative {
                    let _ = self
                        .hooks
                        .push_router_bridge_config(
                            input.router_base_url.clone(),
                            None,
                            input.cluster_epoch,
                            input.auth_token.clone(),
                        )
                        .await;
                    let _ = self
                        .hooks
                        .stop_verifyd_speculative(input.state_dir.clone(), verifyd_port)
                        .await;
                    // Restore llama-server (:11436) only if it is not already listening.
                    if self.hooks.verify_engine_props_healthy().await.is_err() {
                        let hold_timeout_ms = 45_000_u64;
                        let _ = self
                            .hooks
                            .set_router_reconfiguring(
                                input.router_base_url.clone(),
                                true,
                                hold_timeout_ms,
                            )
                            .await;
                        let reload_res = self
                            .hooks
                            .reload_llama_server(
                                input.state_dir.clone(),
                                input.engine_dir.clone(),
                                RpcPoolReconfigureOptions {
                                    device_order: plan.device_order.clone(),
                                    rpc_endpoints: plan.rpc_endpoints.clone(),
                                    tensor_split: None,
                                    strata_plan: plan.strata_plan.clone(),
                                    load_timeout: Duration::from_secs(60),
                                    hold_timeout_ms,
                                    router_reconfiguring_url: Some(input.router_base_url.clone()),
                                },
                            )
                            .await;
                        let _ = self
                            .hooks
                            .set_router_reconfiguring(
                                input.router_base_url.clone(),
                                false,
                                hold_timeout_ms,
                            )
                            .await;
                        match reload_res {
                            Ok(outcome) if outcome.ok => {}
                            Ok(outcome) => {
                                self.last_error = outcome.error_detail.or(Some(outcome.message));
                                self.last_failed_fingerprint =
                                    Some(plan.desired_topology_fingerprint.clone());
                                self.last_failed_at = Some(Instant::now());
                                let mut restored = previous;
                                restored.draft_assignment = None;
                                self.state = OrchestratorState::from_active(restored);
                                self.publish_snapshot();
                                return;
                            }
                            Err(err) => {
                                self.last_error = Some(err);
                                self.last_failed_fingerprint =
                                    Some(plan.desired_topology_fingerprint.clone());
                                self.last_failed_at = Some(Instant::now());
                                let mut restored = previous;
                                restored.draft_assignment = None;
                                self.state = OrchestratorState::from_active(restored);
                                self.publish_snapshot();
                                return;
                            }
                        }
                    }
                }
                self.hooks.assign_worker_units(&plan);
                let _ = self
                    .hooks
                    .push_router_backends(input.router_base_url.clone(), plan.router_payload.clone())
                    .await;
                let _ = self
                    .hooks
                    .push_router_bridge_config(
                        input.router_base_url.clone(),
                        plan.draft_assignment.clone(),
                        input.cluster_epoch,
                        input.auth_token.clone(),
                    )
                    .await;
            }
            let next_topo = ActiveTopology {
                pool_mode: plan.pool_mode,
                applied_fingerprint: plan.desired_topology_fingerprint.clone(),
                device_order: plan.device_order.clone(),
                rpc_endpoints: plan.rpc_endpoints.clone(),
                tensor_split: plan.tensor_split.clone(),
                pipeline_stages: plan.per_node_layers.clone(),
                node_activities: plan.node_activities.clone(),
                draft_assignment: plan.draft_assignment.clone(),
                measured_tok_per_sec: previous.measured_tok_per_sec,
                speculative_accept_rate: if plan.draft_assignment.is_some() {
                    previous.speculative_accept_rate
                } else {
                    None
                },
            };
            self.last_error = None;
            self.state = OrchestratorState::from_active(next_topo);
            self.publish_snapshot();
            return;
        }

        // Failure backoff guard: never loop-restart the same failing topology on heartbeats.
        if !matches!(reason, TransitionReason::ConfigChanged | TransitionReason::ModelChanged)
            && self
                .last_failed_fingerprint
                .as_deref()
                .is_some_and(|fp| fp == plan.desired_topology_fingerprint)
            && self
                .last_failed_at
                .is_some_and(|t| t.elapsed() < FAILED_RELOAD_COOLDOWN)
        {
            return;
        }

        // Full reload path:
        // Clear any stale error from an earlier attempt before starting this reload.
        self.last_error = None;
        // 1) Arm hold queue BEFORE draining (so continuous traffic cannot starve drain).
        let load_timeout = compute_rpc_load_timeout(
            plan.remote_rpc_bytes_estimate,
            estimate_link_bytes_per_sec(plan.slowest_rpc_link_class),
        );
        let hold_timeout_ms = (load_timeout.as_millis() as u64).clamp(15_000, 240_000);

        // 1) Dispatch WorkUnitSpec::RpcBackbone to target workers and await WorkerPhase::RpcServing
        // BEFORE freezing jstack-router hold queue or draining the primary server's healthy engine!
        self.hooks.assign_worker_units(&plan);
        let rpc_node_ids: Vec<String> = plan
            .assignments
            .iter()
            .filter(|a| matches!(a.work_unit, WorkUnitSpec::RpcBackbone { .. }))
            .map(|a| a.node_id.clone())
            .collect();
        if !rpc_node_ids.is_empty() {
            let model_bytes = plan
                .remote_rpc_bytes_estimate
                .max(input.model_gguf_mb.saturating_mul(1024 * 1024));
            let effective_ready_timeout = if self.worker_ready_timeout < Duration::from_secs(5) {
                // Respect tight explicit test timeouts (< 5s).
                self.worker_ready_timeout
            } else {
                compute_rpc_worker_ready_timeout(model_bytes).max(self.worker_ready_timeout)
            };
            let ready_deadline = Instant::now() + effective_ready_timeout;
            let mut all_rpc_ready = false;
            while Instant::now() < ready_deadline {
                if self.hooks.is_training_active() {
                    self.enter_training_paused().await;
                    return;
                }
                if self.hooks.workers_rpc_ready(&rpc_node_ids) {
                    all_rpc_ready = true;
                    break;
                }
                let rem = ready_deadline.saturating_duration_since(Instant::now());
                tokio::time::sleep(Duration::from_millis(50).min(rem)).await;
            }
            if !all_rpc_ready {
                let err_msg = format!(
                    "RPC worker(s) [{}] did not reach RpcServing within {}s; falling back to Solo Strata.",
                    rpc_node_ids.join(", "),
                    effective_ready_timeout.as_secs()
                );
                self.hooks.clear_inference_work_units();
                self.consecutive_rpc_failures = self.consecutive_rpc_failures.saturating_add(1);
                self.rpc_demoted_until =
                    Some(Instant::now() + rpc_demote_backoff(self.consecutive_rpc_failures));
                self.last_error = Some(err_msg);
                self.last_failed_fingerprint = Some(plan.desired_topology_fingerprint.clone());
                self.last_failed_at = Some(Instant::now());
                if !engine_healthy {
                    self.try_solo_strata_fallback(&input, &opts, &previous, hold_timeout_ms)
                        .await;
                } else {
                    self.state = OrchestratorState::from_active(previous);
                    self.publish_snapshot();
                }
                return;
            }
        }

        // 2) Arm jstack-router hold queue and drain active slots only when a healthy engine is running.
        let _ = self
            .hooks
            .set_router_reconfiguring(input.router_base_url.clone(), true, hold_timeout_ms)
            .await;

        let skip_drain = !engine_healthy
            || matches!(reason, TransitionReason::PeerUnhealthy)
            || (matches!(reason, TransitionReason::Startup) && previous.applied_fingerprint.is_empty());
        if !skip_drain {
            let started_at = Instant::now();
            let deadline = started_at + self.drain_grace;
            self.state = OrchestratorState::Draining {
                previous: Box::new(previous.clone()),
                target: Box::new(plan.clone()),
                started_at,
                deadline,
                reason: reason.clone(),
            };
            self.publish_snapshot();

            while Instant::now() < deadline {
                if self.hooks.is_training_active() {
                    let _ = self
                        .hooks
                        .set_router_reconfiguring(input.router_base_url.clone(), false, hold_timeout_ms)
                        .await;
                    self.hooks.clear_inference_work_units();
                    self.state = OrchestratorState::TrainingPaused {
                        resume_hint_fingerprint: None,
                        paused_at: Utc::now(),
                    };
                    self.publish_snapshot();
                    return;
                }
                match self
                    .hooks
                    .query_router_active_slots(input.router_base_url.clone())
                    .await
                {
                    Ok((0, _)) => break,
                    Ok((_, _)) => {
                        let rem = deadline.saturating_duration_since(Instant::now());
                        tokio::time::sleep(Duration::from_millis(30).min(rem)).await;
                    }
                    Err(_) => break,
                }
            }
        }

        if self.hooks.is_training_active() {
            let _ = self
                .hooks
                .set_router_reconfiguring(input.router_base_url.clone(), false, hold_timeout_ms)
                .await;
            self.enter_training_paused().await;
            return;
        }

        if leaving_speculative {
            let _ = self
                .hooks
                .push_router_bridge_config(
                    input.router_base_url.clone(),
                    None,
                    input.cluster_epoch,
                    input.auth_token.clone(),
                )
                .await;
            let _ = self
                .hooks
                .stop_verifyd_speculative(input.state_dir.clone(), verifyd_port)
                .await;
        }

        // 4) Enter Reconfiguring and reload ONLY llama-server (jstack-router stays alive on :11434).
        self.state = OrchestratorState::Reconfiguring {
            previous: Box::new(previous.clone()),
            target: Box::new(plan.clone()),
            started_at: Instant::now(),
            reason,
        };
        self.publish_snapshot();

        let mut active_plan = plan.clone();
        let mut reload_res = Err("unattempted".to_string());
        for oom_attempt in 0..=crate::strata::MAX_OOM_BACKOFF_STEP {
            let reconf_opts = RpcPoolReconfigureOptions {
                device_order: active_plan.device_order.clone(),
                rpc_endpoints: active_plan.rpc_endpoints.clone(),
                tensor_split: if active_plan.tensor_split.is_empty() {
                    None
                } else {
                    Some(active_plan.tensor_split.clone())
                },
                strata_plan: active_plan.strata_plan.clone(),
                load_timeout,
                hold_timeout_ms,
                // Orchestrator already owns the router hold-queue bracket (true before drain,
                // false strictly AFTER push_router_backends + push_router_bridge_config).
                router_reconfiguring_url: None,
            };
            reload_res = self
                .hooks
                .reload_llama_server(input.state_dir.clone(), input.engine_dir.clone(), reconf_opts)
                .await;

            let hit_oom = match &reload_res {
                Ok(outcome) if outcome.ok => false,
                Ok(outcome) => {
                    let msg = outcome
                        .error_detail
                        .as_deref()
                        .unwrap_or(&outcome.message);
                    msg.contains("[OOM_BACKOFF_STEP=") || crate::engine::is_cuda_oom_log_tail(msg)
                }
                Err(err) => {
                    err.contains("[OOM_BACKOFF_STEP=") || crate::engine::is_cuda_oom_log_tail(err)
                }
            };
            if hit_oom && oom_attempt < crate::strata::MAX_OOM_BACKOFF_STEP {
                // Reload newly persisted oom_backoff_step from strata-calibration.json and re-solve.
                active_plan = plan_inference_pool_with_options(
                    input.cluster_epoch,
                    &input.coordinator_ip,
                    &input.auth_token,
                    &input.primary_node,
                    planning_workers,
                    &input.model_tag,
                    &input.model_digest,
                    input.model_gguf_mb,
                    input.kv_cache_mb,
                    input.primary_max_slots,
                    input.ctx_size,
                    &opts,
                );
                continue;
            }
            break;
        }
        let plan = active_plan;

        match reload_res {
            Ok(outcome) if outcome.ok => {
                let _ = self
                    .hooks
                    .push_router_backends(input.router_base_url.clone(), plan.router_payload.clone())
                    .await;
                let _ = self
                    .hooks
                    .push_router_bridge_config(
                        input.router_base_url.clone(),
                        plan.draft_assignment.clone(),
                        input.cluster_epoch,
                        input.auth_token.clone(),
                    )
                    .await;
                let _ = self
                    .hooks
                    .set_router_reconfiguring(input.router_base_url.clone(), false, hold_timeout_ms)
                    .await;

                let next_topo = ActiveTopology {
                    pool_mode: plan.pool_mode,
                    applied_fingerprint: plan.desired_topology_fingerprint.clone(),
                    device_order: plan.device_order.clone(),
                    rpc_endpoints: plan.rpc_endpoints.clone(),
                    tensor_split: plan.tensor_split.clone(),
                    pipeline_stages: plan.per_node_layers.clone(),
                    node_activities: plan.node_activities.clone(),
                    draft_assignment: plan.draft_assignment.clone(),
                    measured_tok_per_sec: previous.measured_tok_per_sec,
                    speculative_accept_rate: if plan.draft_assignment.is_some() {
                        previous.speculative_accept_rate
                    } else {
                        None
                    },
                };
                self.last_error = None;
                self.last_failed_fingerprint = None;
                self.last_failed_at = None;
                self.consecutive_rpc_failures = 0;
                self.consecutive_health_failures = 0;
                self.state = OrchestratorState::from_active(next_topo);
            }
            Ok(outcome) => {
                self.hooks.clear_inference_work_units();
                let fail_msg = outcome.error_detail.or(Some(outcome.message));
                self.last_error = fail_msg;
                self.last_failed_fingerprint = Some(plan.desired_topology_fingerprint.clone());
                self.last_failed_at = Some(Instant::now());
                if !plan.rpc_endpoints.is_empty() {
                    self.consecutive_rpc_failures = self.consecutive_rpc_failures.saturating_add(1);
                    self.rpc_demoted_until =
                        Some(Instant::now() + rpc_demote_backoff(self.consecutive_rpc_failures));
                    let fallback_ok = self
                        .hooks
                        .verify_engine_props_healthy()
                        .await
                        .is_ok();
                    if !fallback_ok {
                        self.try_solo_strata_fallback(&input, &opts, &previous, hold_timeout_ms)
                            .await;
                        return;
                    }
                }
                let _ = self
                    .hooks
                    .set_router_reconfiguring(input.router_base_url.clone(), false, hold_timeout_ms)
                    .await;
                self.state = OrchestratorState::from_active(previous);
            }
            Err(err) => {
                self.hooks.clear_inference_work_units();
                self.last_error = Some(err);
                self.last_failed_fingerprint = Some(plan.desired_topology_fingerprint.clone());
                self.last_failed_at = Some(Instant::now());
                if !plan.rpc_endpoints.is_empty() {
                    self.consecutive_rpc_failures = self.consecutive_rpc_failures.saturating_add(1);
                    self.rpc_demoted_until =
                        Some(Instant::now() + rpc_demote_backoff(self.consecutive_rpc_failures));
                    let fallback_ok = self
                        .hooks
                        .verify_engine_props_healthy()
                        .await
                        .is_ok();
                    if !fallback_ok {
                        self.try_solo_strata_fallback(&input, &opts, &previous, hold_timeout_ms)
                            .await;
                        return;
                    }
                }
                let _ = self
                    .hooks
                    .set_router_reconfiguring(input.router_base_url.clone(), false, hold_timeout_ms)
                    .await;
                self.state = OrchestratorState::from_active(previous);
            }
        }
        self.publish_snapshot();
    }

    async fn try_solo_strata_fallback(
        &mut self,
        input: &ReconcileInput,
        opts: &InferencePoolOptions,
        previous: &ActiveTopology,
        hold_timeout_ms: u64,
    ) {
        let mut solo_opts = opts.clone();
        solo_opts.force_pipeline_pool = false;
        let solo_plan = plan_inference_pool_with_options(
            input.cluster_epoch,
            &input.coordinator_ip,
            &input.auth_token,
            &input.primary_node,
            &[],
            &input.model_tag,
            &input.model_digest,
            input.model_gguf_mb,
            input.kv_cache_mb,
            input.primary_max_slots,
            input.ctx_size,
            &solo_opts,
        );
        let solo_reconf = RpcPoolReconfigureOptions {
            device_order: solo_plan.device_order.clone(),
            rpc_endpoints: Vec::new(),
            tensor_split: None,
            strata_plan: solo_plan.strata_plan.clone(),
            load_timeout: Duration::from_secs(90),
            hold_timeout_ms,
            router_reconfiguring_url: None,
        };
        let solo_res = self
            .hooks
            .reload_llama_server(input.state_dir.clone(), input.engine_dir.clone(), solo_reconf)
            .await;
        match solo_res {
            Ok(o) if o.ok => {
                let _ = self
                    .hooks
                    .push_router_backends(
                        input.router_base_url.clone(),
                        solo_plan.router_payload.clone(),
                    )
                    .await;
                let _ = self
                    .hooks
                    .push_router_bridge_config(
                        input.router_base_url.clone(),
                        None,
                        input.cluster_epoch,
                        input.auth_token.clone(),
                    )
                    .await;
                let _ = self
                    .hooks
                    .set_router_reconfiguring(input.router_base_url.clone(), false, hold_timeout_ms)
                    .await;
                self.state = OrchestratorState::from_active(ActiveTopology {
                    pool_mode: InferencePoolMode::Solo,
                    applied_fingerprint: solo_plan.desired_topology_fingerprint.clone(),
                    device_order: solo_plan.device_order,
                    rpc_endpoints: Vec::new(),
                    tensor_split: Vec::new(),
                    pipeline_stages: solo_plan.per_node_layers,
                    node_activities: solo_plan.node_activities,
                    draft_assignment: None,
                    measured_tok_per_sec: previous.measured_tok_per_sec,
                    speculative_accept_rate: None,
                });
            }
            _ => {
                let _ = self
                    .hooks
                    .set_router_reconfiguring(input.router_base_url.clone(), false, hold_timeout_ms)
                    .await;
                self.state = OrchestratorState::from_active(previous.clone());
            }
        }
        self.publish_snapshot();
    }
}

fn reconcile_reason_priority(reason: &TransitionReason) -> u8 {
    match reason {
        TransitionReason::ModelChanged => 8,
        TransitionReason::ConfigChanged => 7,
        TransitionReason::PeerUnhealthy => 6,
        TransitionReason::DraftDemoted => 5,
        TransitionReason::TrainingResumed => 4,
        TransitionReason::LeaseChanged => 3,
        TransitionReason::Startup => 2,
        TransitionReason::PeriodicHealthCheck => 1,
    }
}

fn parse_helper_ip_port(raw_url: &str) -> Option<(String, u16)> {
    let trimmed = raw_url
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    let authority = trimmed.split('/').next()?.trim();
    if let Some((host, port_s)) = authority.rsplit_once(':') {
        let port = port_s.parse::<u16>().ok()?;
        let clean_host = host.trim_matches(|c| c == '[' || c == ']').to_string();
        if !clean_host.is_empty() {
            return Some((clean_host, port));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::{ClusterNodeCapability, DraftModelDescriptor, WorkerPhase};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct MockHooks {
        input: Mutex<ReconcileInput>,
        training: AtomicBool,
        active_slots: AtomicUsize,
        rpc_ready: AtomicBool,
        reload_should_fail: AtomicBool,
        verifyd_start_should_fail: AtomicBool,
        engine_props_healthy: AtomicBool,
        reload_calls: AtomicUsize,
        reconfig_log: Mutex<Vec<bool>>,
        assigned_modes: Mutex<Vec<InferencePoolMode>>,
        bridge_active_log: Mutex<Vec<bool>>,
    }

    impl MockHooks {
        fn new(input: ReconcileInput) -> Arc<Self> {
            Arc::new(Self {
                input: Mutex::new(input),
                training: AtomicBool::new(false),
                active_slots: AtomicUsize::new(0),
                rpc_ready: AtomicBool::new(true),
                reload_should_fail: AtomicBool::new(false),
                verifyd_start_should_fail: AtomicBool::new(false),
                engine_props_healthy: AtomicBool::new(true),
                reload_calls: AtomicUsize::new(0),
                reconfig_log: Mutex::new(Vec::new()),
                assigned_modes: Mutex::new(Vec::new()),
                bridge_active_log: Mutex::new(Vec::new()),
            })
        }
    }

    impl OrchestratorRuntimeHooks for MockHooks {
        fn collect_input(&self) -> ReconcileInput {
            self.input.lock().unwrap().clone()
        }
        fn is_training_active(&self) -> bool {
            self.training.load(Ordering::Acquire)
        }
        fn assign_worker_units(&self, plan: &InferencePoolPlan) {
            self.assigned_modes.lock().unwrap().push(plan.pool_mode);
        }
        fn clear_inference_work_units(&self) {}
        fn workers_rpc_ready(&self, _node_ids: &[String]) -> bool {
            self.rpc_ready.load(Ordering::Acquire)
        }
        fn set_router_reconfiguring(
            &self,
            _url: String,
            reconfiguring: bool,
            _hold_ms: u64,
        ) -> BoxFuture<'_, Result<(), String>> {
            self.reconfig_log.lock().unwrap().push(reconfiguring);
            Box::pin(async { Ok(()) })
        }
        fn query_router_active_slots(
            &self,
            _url: String,
        ) -> BoxFuture<'_, Result<(usize, Option<f64>), String>> {
            let n = self.active_slots.load(Ordering::Acquire);
            Box::pin(async move { Ok((n, Some(42.5))) })
        }
        fn push_router_backends(
            &self,
            _url: String,
            _payload: RouterBackendsPushPayload,
        ) -> BoxFuture<'_, Result<(), String>> {
            Box::pin(async { Ok(()) })
        }
        fn push_router_bridge_config(
            &self,
            _url: String,
            draft: Option<DraftHelperAssignment>,
            _epoch: u64,
            _auth_token: String,
        ) -> BoxFuture<'_, Result<(), String>> {
            self.bridge_active_log.lock().unwrap().push(draft.is_some());
            Box::pin(async { Ok(()) })
        }
        fn reload_llama_server(
            &self,
            _sd: PathBuf,
            _ed: PathBuf,
            opts: RpcPoolReconfigureOptions,
        ) -> BoxFuture<'_, Result<RpcPoolReconfigureOutcome, String>> {
            self.reload_calls.fetch_add(1, Ordering::AcqRel);
            let fail = self.reload_should_fail.load(Ordering::Acquire);
            Box::pin(async move {
                if fail {
                    Ok(RpcPoolReconfigureOutcome {
                        ok: false,
                        rolled_back: true,
                        rpc_endpoints: Vec::new(),
                        message: "simulated reload failure".to_string(),
                        error_detail: Some("health check failed".to_string()),
                    })
                } else {
                    Ok(RpcPoolReconfigureOutcome {
                        ok: true,
                        rolled_back: false,
                        rpc_endpoints: opts.rpc_endpoints,
                        message: "ok".to_string(),
                        error_detail: None,
                    })
                }
            })
        }
        fn start_verifyd_speculative(
            &self,
            _sd: PathBuf,
            _ed: PathBuf,
            _verifyd_port: u16,
            _load_timeout: Duration,
        ) -> BoxFuture<'_, Result<(), String>> {
            let fail = self.verifyd_start_should_fail.load(Ordering::Acquire);
            Box::pin(async move {
                if fail {
                    Err("simulated verifyd bind failure".to_string())
                } else {
                    Ok(())
                }
            })
        }
        fn verify_engine_props_healthy(&self) -> BoxFuture<'_, Result<(), String>> {
            let ok = self.engine_props_healthy.load(Ordering::Acquire);
            Box::pin(async move {
                if ok {
                    Ok(())
                } else {
                    Err("engine not listening".to_string())
                }
            })
        }
    }

    fn sample_input(model_gguf_mb: u64, worker_contribute: bool, wifi_worker: bool) -> ReconcileInput {
        let primary = ClusterNodeCapability {
            node_id: "server-1".into(),
            host_name: "SERVERPC".into(),
            role: "server".into(),
            contribute_hardware: true,
            online: true,
            gpu_name: "RTX PRO 4000 Blackwell".into(),
            vram_total_mb: 24576,
            vram_free_mb: 23000,
            gpu_bw_gbps: Some(672.0),
            link_class: WireLinkClass::EthernetSwitch,
            preferred_ip: "192.168.1.10".into(),
            llama_cpp_ready: true,
            rpc_server_ready: true,
            ..Default::default()
        };
        let worker = ClusterNodeCapability {
            node_id: "host-1".into(),
            host_name: "HOSTPC".into(),
            role: "host".into(),
            contribute_hardware: worker_contribute,
            online: true,
            gpu_name: "NVIDIA GeForce RTX 5080".into(),
            vram_total_mb: 16384,
            vram_free_mb: 14500,
            gpu_bw_gbps: Some(960.0),
            link_class: if wifi_worker {
                WireLinkClass::LanWifi
            } else {
                WireLinkClass::EthernetSwitch
            },
            preferred_ip: "192.168.1.20".into(),
            llama_cpp_ready: true,
            rpc_server_ready: true,
            worker_phase: WorkerPhase::RpcServing,
            ..Default::default()
        };
        ReconcileInput {
            cluster_epoch: 1,
            coordinator_ip: "192.168.1.10".into(),
            auth_token: "tok".into(),
            primary_node: primary,
            remote_workers: vec![worker],
            model_tag: "muse-glimmer-1.5:q8_0".into(),
            model_digest: "sha256-glimmer".into(),
            model_gguf_mb,
            kv_cache_mb: 2048,
            primary_max_slots: 4,
            ctx_size: 16384,
            options: InferencePoolOptions {
                model_layers: Some(52),
                ..Default::default()
            },
            training_active: false,
            router_base_url: "http://127.0.0.1:11434".into(),
            state_dir: PathBuf::from("."),
            engine_dir: PathBuf::from("."),
        }
    }

    #[tokio::test]
    async fn orchestrator_handles_oversized_wifi_pipeline_idempotency_contribute_toggle_and_training() {
        let hooks = MockHooks::new(sample_input(31_000, true, true));
        let (handle, join) = InferenceOrchestratorActor::spawn(
            hooks.clone(),
            Duration::from_millis(50),
            Duration::from_millis(50),
        );

        // 1. Oversized model with Wi-Fi contributing worker -> transitions to WiredRpc (1 reload).
        handle.request_reconcile(TransitionReason::Startup);
        tokio::time::sleep(Duration::from_millis(80)).await;
        let snap = handle.snapshot();
        assert_eq!(snap.orchestrator_phase, "wired_rpc");
        assert_eq!(snap.pool_mode, InferencePoolMode::WiredRpc);
        assert_eq!(snap.device_order, vec!["CUDA0", "RPC0"]);
        assert_eq!(snap.pipeline_stages.len(), 2);
        assert_eq!(snap.node_activities.len(), 2);
        assert_eq!(hooks.reload_calls.load(Ordering::Acquire), 1);

        // 2. Identical reconcile is idempotent (still 1 reload).
        handle.request_reconcile(TransitionReason::LeaseChanged);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(hooks.reload_calls.load(Ordering::Acquire), 1);

        // 3. Flip Contribute OFF -> reloads back to Solo cleanly.
        hooks.input.lock().unwrap().remote_workers[0].contribute_hardware = false;
        handle.request_reconcile(TransitionReason::ConfigChanged);
        tokio::time::sleep(Duration::from_millis(80)).await;
        let snap_off = handle.snapshot();
        assert_eq!(snap_off.orchestrator_phase, "solo");
        assert_eq!(snap_off.pool_mode, InferencePoolMode::Solo);
        assert_eq!(hooks.reload_calls.load(Ordering::Acquire), 2);
        assert!(hooks.reconfig_log.lock().unwrap().ends_with(&[false]));

        // 4. Training preemption enters TrainingPaused and ignores reconciles until TrainingEnded.
        hooks.training.store(true, Ordering::Release);
        handle.notify_training_started();
        handle.request_reconcile(TransitionReason::LeaseChanged);
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(handle.snapshot().orchestrator_phase, "training_paused");
        assert_eq!(hooks.reload_calls.load(Ordering::Acquire), 2);

        // 5. Training ends + Contribute ON -> automatically resumes WiredRpc.
        hooks.input.lock().unwrap().remote_workers[0].contribute_hardware = true;
        hooks.training.store(false, Ordering::Release);
        handle.notify_training_ended();
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(handle.snapshot().orchestrator_phase, "wired_rpc");
        assert_eq!(hooks.reload_calls.load(Ordering::Acquire), 3);

        handle.shutdown();
        let _ = join.await;
    }

    #[tokio::test]
    async fn orchestrator_zero_restart_speculative_draft_and_low_accept_auto_demotion() {
        let mut inp = sample_input(10_000, true, false);
        inp.remote_workers[0].available_draft_models.push(DraftModelDescriptor {
            tag: "dflash-2:q4".into(),
            digest: "sha256-draft".into(),
            path: "C:\\models\\dflash-2.gguf".into(),
            family: "muse".into(),
            size_mb: 1900,
        });
        let hooks = MockHooks::new(inp);
        let (handle, join) = InferenceOrchestratorActor::spawn(
            hooks.clone(),
            Duration::from_millis(50),
            Duration::from_millis(50),
        );

        handle.request_reconcile(TransitionReason::Startup);
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(handle.snapshot().pool_mode, InferencePoolMode::SpeculativeDraft);
        assert_eq!(hooks.reload_calls.load(Ordering::Acquire), 0);

        // Low acceptance rate (< 0.25 over >= 200 tokens) auto-demotes to ParallelSlots with 0 restarts!
        handle.record_telemetry(Some(52.0), 30, 220);
        tokio::time::sleep(Duration::from_millis(80)).await;
        let snap = handle.snapshot();
        assert_eq!(snap.pool_mode, InferencePoolMode::ParallelSlots);
        assert_eq!(hooks.reload_calls.load(Ordering::Acquire), 0);
        assert!(snap.measured_tok_per_sec.is_some());

        handle.shutdown();
        let _ = join.await;
    }

    #[tokio::test]
    async fn spurious_training_started_ignored_and_speculative_failures_recover_cleanly() {
        let mut inp = sample_input(10_000, true, false);
        inp.remote_workers[0].available_draft_models.push(DraftModelDescriptor {
            tag: "dflash-2:q4".into(),
            digest: "sha256-draft".into(),
            path: "C:\\models\\dflash-2.gguf".into(),
            family: "muse".into(),
            size_mb: 1900,
        });
        let hooks = MockHooks::new(inp.clone());
        let (handle, join) = InferenceOrchestratorActor::spawn(
            hooks.clone(),
            Duration::from_millis(50),
            Duration::from_millis(50),
        );

        handle.request_reconcile(TransitionReason::Startup);
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert_eq!(handle.snapshot().pool_mode, InferencePoolMode::SpeculativeDraft);

        // 1. Spurious TrainingStarted when training is NOT active must be ignored.
        handle.notify_training_started();
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(handle.snapshot().pool_mode, InferencePoolMode::SpeculativeDraft);
        assert_ne!(handle.snapshot().orchestrator_phase, "training_paused");

        // 2. Leaving speculative when llama-server needs reload must wrap with reconfiguring(true/false)
        // and surface reload failure instead of silently reporting success.
        hooks.engine_props_healthy.store(false, Ordering::Release);
        hooks.reload_should_fail.store(true, Ordering::Release);
        hooks.reconfig_log.lock().unwrap().clear();
        handle.record_telemetry(Some(40.0), 10, 220);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(handle.is_draft_demoted());
        assert_eq!(*hooks.reconfig_log.lock().unwrap(), vec![true, false]);
        assert!(handle.snapshot().last_error.is_some());

        handle.shutdown();
        let _ = join.await;

        // 3. Entering speculative when verifyd startup fails must demote, restore non-draft worker units,
        // and transition self.state cleanly to ParallelSlots.
        let hooks2 = MockHooks::new(inp);
        hooks2.verifyd_start_should_fail.store(true, Ordering::Release);
        let (handle2, join2) = InferenceOrchestratorActor::spawn(
            hooks2.clone(),
            Duration::from_millis(50),
            Duration::from_millis(50),
        );
        handle2.request_reconcile(TransitionReason::Startup);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(handle2.is_draft_demoted());
        assert_eq!(handle2.snapshot().pool_mode, InferencePoolMode::ParallelSlots);
        assert_eq!(
            hooks2.assigned_modes.lock().unwrap().last().copied(),
            Some(InferencePoolMode::ParallelSlots)
        );
        assert!(hooks2.reconfig_log.lock().unwrap().ends_with(&[false]));

        handle2.shutdown();
        let _ = join2.await;
    }

    #[test]
    fn parse_helper_ip_port_extracts_ipv4_and_port() {
        assert_eq!(
            parse_helper_ip_port("http://192.168.137.2:11440"),
            Some(("192.168.137.2".to_string(), 11440))
        );
        assert_eq!(
            parse_helper_ip_port("http://192.168.1.28:11440/"),
            Some(("192.168.1.28".to_string(), 11440))
        );
        assert_eq!(parse_helper_ip_port("invalid"), None);
    }

    #[test]
    fn rpc_demote_backoff_escalates_exponentially_to_prevent_restart_loops() {
        assert_eq!(rpc_demote_backoff(0), Duration::from_secs(120));
        assert_eq!(rpc_demote_backoff(1), Duration::from_secs(120));
        assert_eq!(rpc_demote_backoff(2), Duration::from_secs(300));
        assert_eq!(rpc_demote_backoff(3), Duration::from_secs(600));
        assert_eq!(rpc_demote_backoff(4), Duration::from_secs(1800));
        assert_eq!(rpc_demote_backoff(99), Duration::from_secs(1800));
    }
}
