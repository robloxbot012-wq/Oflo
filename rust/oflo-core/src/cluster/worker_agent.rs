use crate::cluster::halda::rank_drives_fastest_first;
use crate::cluster::model_relay::{
    download_file_resumable, extract_ustar_archive, ModelCacheManager, ModelManifest,
    TrainingBundleManifest,
};
use crate::cluster::models::{
    ClusterNodeCapability, HeartbeatDirective, LinkClass, StorageDriveProfile,
    WorkUnitSpec, WorkerPhase, DEFAULT_HEARTBEAT_INTERVAL_SEC, DEFAULT_LEASE_TTL_SEC,
    DEFAULT_MODEL_CACHE_CAP_GB, DEFAULT_RPC_BACKEND_PORT, DEFAULT_RPC_GUARD_PORT,
    DEFAULT_SLOT_GUARD_PORT,
};
use crate::cluster::profiler;
use crate::cluster::rpc_guard::{start_rpc_guard, RpcGuardConfig, RpcGuardHandle};
use crate::cluster::slot_guard::{start_slot_guard, SlotGuardConfig, SlotGuardHandle};
use crate::cluster::supervisor::ZeroZombieChildGuard;
use crate::engine::{resolve_llama_server_exe, resolve_rpc_server_exe};
use chrono::Utc;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

#[derive(Debug, Clone)]
pub struct WorkerAgentConfig {
    pub coordinator_url: String,
    pub auth_token: String,
    pub node_id: String,
    pub host_name: String,
    pub role: String,
    pub state_dir: PathBuf,
    pub engine_dir: PathBuf,
    pub bundle_source_dir: Option<PathBuf>,
    pub preferred_nic_name: Option<String>,
    pub slot_guard_port: u16,
    pub local_llama_port: u16,
    pub rpc_guard_port: u16,
    pub rpc_backend_port: u16,
    pub heartbeat_interval_sec: u64,
    pub lease_ttl_sec: u64,
    pub model_cache_cap_gb: u64,
    pub contribute_hardware: bool,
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
            auth_token,
            node_id,
            host_name,
            role,
            state_dir,
            engine_dir,
            bundle_source_dir: None,
            preferred_nic_name: None,
            slot_guard_port: DEFAULT_SLOT_GUARD_PORT,
            local_llama_port: 11436,
            rpc_guard_port: DEFAULT_RPC_GUARD_PORT,
            rpc_backend_port: DEFAULT_RPC_BACKEND_PORT,
            heartbeat_interval_sec: DEFAULT_HEARTBEAT_INTERVAL_SEC,
            lease_ttl_sec: DEFAULT_LEASE_TTL_SEC,
            model_cache_cap_gb: DEFAULT_MODEL_CACHE_CAP_GB,
            contribute_hardware: true,
        }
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
        if d.free_bytes >= min_bytes && !d.drive_root.trim().is_empty() {
            return PathBuf::from(&d.drive_root).join("OfloClusterWorker");
        }
    }
    fallback_dir.join("cluster-worker")
}

pub fn probe_worker_venv(workspace_root: &Path) -> (Option<PathBuf>, bool) {
    probe_worker_venv_with_extras(workspace_root, None)
}

pub fn probe_worker_venv_with_extras(
    workspace_root: &Path,
    bundle_source_dir: Option<&Path>,
) -> (Option<PathBuf>, bool) {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(env_py) = std::env::var("OFLO_TRAINING_PYTHON") {
        let p = PathBuf::from(env_py.trim());
        if !env_py.trim().is_empty() {
            candidates.push(p);
        }
    }
    candidates.push(workspace_root.join(".venv").join("Scripts").join("python.exe"));
    candidates.push(workspace_root.join("training").join(".venv").join("Scripts").join("python.exe"));
    candidates.push(workspace_root.join(".venv").join("bin").join("python"));
    if let Some(bdir) = bundle_source_dir {
        candidates.push(bdir.join(".venv").join("Scripts").join("python.exe"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            candidates.push(root.join("local-aide").join("training-staging").join(".venv").join("Scripts").join("python.exe"));
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE") {
        candidates.push(PathBuf::from(home).join("oflo").join("training").join(".venv").join("Scripts").join("python.exe"));
    }
    for py in candidates {
        if py.is_file() {
            let site_pkgs = py.parent().and_then(|p| p.parent()).map(|v| v.join("Lib").join("site-packages"));
            let has_torch = site_pkgs.as_ref().map(|sp| sp.join("torch").exists()).unwrap_or(true);
            // Allow bare workspace venvs in unit tests only when no external torch-ready venv exists;
            // skip bare non-workspace venvs that lack torch.
            let is_workspace_candidate = py.starts_with(workspace_root);
            if !has_torch && !is_workspace_candidate {
                continue;
            }
            let site_unsloth = site_pkgs.as_ref().map(|sp| sp.join("unsloth").exists()).unwrap_or(false);
            return (Some(py), site_unsloth);
        }
    }
    (None, false)
}

#[derive(Debug, Clone)]
pub struct WorkerRuntimeSnapshot {
    pub phase: WorkerPhase,
    pub worker_error: Option<String>,
    pub sync_progress_pct: Option<f64>,
    pub active_work_unit: WorkUnitSpec,
    pub workspace_root: PathBuf,
    pub training_venv_ready: bool,
    pub unsloth_available: bool,
    pub llama_cpp_ready: bool,
    pub synced_bundle_version: Option<String>,
}

#[derive(Default)]
struct ActiveWorkerHandles {
    slot_guard: Option<SlotGuardHandle>,
    rpc_guard: Option<RpcGuardHandle>,
    rpc_child: Option<ZeroZombieChildGuard>,
    python_child: Option<ZeroZombieChildGuard>,
    venv_bootstrap_child: Option<ZeroZombieChildGuard>,
}

pub struct WorkerAgent {
    config: Mutex<WorkerAgentConfig>,
    contribute_hardware: AtomicBool,
    phase: Mutex<WorkerPhase>,
    worker_error: Mutex<Option<String>>,
    sync_progress_pct: Mutex<Option<f64>>,
    active_work_unit: Mutex<WorkUnitSpec>,
    synced_bundle_version: Mutex<Option<String>>,
    workspace_root: PathBuf,
    model_cache: Arc<ModelCacheManager>,
    handles: tokio::sync::Mutex<ActiveWorkerHandles>,
    wake_notify: Arc<Notify>,
    http_client: reqwest::Client,
}

impl WorkerAgent {
    pub fn new(config: WorkerAgentConfig, wake_notify: Arc<Notify>) -> Self {
        let drives = profiler::probe_fixed_storage_drives(false);
        let workspace_root = select_worker_workspace_root(&drives, 25, &config.state_dir);
        let free_bytes = drives
            .iter()
            .find(|d| workspace_root.to_string_lossy().starts_with(&d.drive_root))
            .map(|d| d.free_bytes)
            .unwrap_or(0);
        let cap_bytes = ModelCacheManager::compute_effective_cap_bytes(
            config.model_cache_cap_gb,
            free_bytes,
        );
        let model_cache = Arc::new(ModelCacheManager::new(
            workspace_root.join("model-cache"),
            cap_bytes,
        ));
        let contribute = config.contribute_hardware;
        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            config: Mutex::new(config),
            contribute_hardware: AtomicBool::new(contribute),
            phase: Mutex::new(WorkerPhase::Idle),
            worker_error: Mutex::new(None),
            sync_progress_pct: Mutex::new(None),
            active_work_unit: Mutex::new(WorkUnitSpec::Standby),
            synced_bundle_version: Mutex::new(None),
            workspace_root,
            model_cache,
            handles: tokio::sync::Mutex::new(ActiveWorkerHandles::default()),
            wake_notify,
            http_client,
        }
    }

    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    pub fn wake_notify(&self) -> Arc<Notify> {
        Arc::clone(&self.wake_notify)
    }

    pub fn set_contribute_hardware(&self, contribute: bool) {
        self.contribute_hardware.store(contribute, Ordering::SeqCst);
        self.config.lock().unwrap_or_else(|e| e.into_inner()).contribute_hardware = contribute;
        self.wake_notify.notify_one();
    }

    pub fn set_phase(&self, phase: WorkerPhase, error: Option<String>) {
        *self.phase.lock().unwrap_or_else(|e| e.into_inner()) = phase;
        *self.worker_error.lock().unwrap_or_else(|e| e.into_inner()) = error;
    }

    pub fn snapshot(&self) -> WorkerRuntimeSnapshot {
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let (py, unsloth) = probe_worker_venv_with_extras(&self.workspace_root, cfg.bundle_source_dir.as_deref());
        let llama_ready = resolve_llama_server_exe(&cfg.engine_dir).is_file()
            || resolve_rpc_server_exe(&cfg.engine_dir).is_file();
        WorkerRuntimeSnapshot {
            phase: *self.phase.lock().unwrap_or_else(|e| e.into_inner()),
            worker_error: self.worker_error.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            sync_progress_pct: *self.sync_progress_pct.lock().unwrap_or_else(|e| e.into_inner()),
            active_work_unit: self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            workspace_root: self.workspace_root.clone(),
            training_venv_ready: py.is_some(),
            unsloth_available: unsloth,
            llama_cpp_ready: llama_ready,
            synced_bundle_version: self.synced_bundle_version.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        }
    }

    pub fn build_capability(&self) -> ClusterNodeCapability {
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let snap = self.snapshot();
        let mut cap = profiler::build_local_node_capability(
            &cfg.node_id,
            &cfg.host_name,
            &cfg.role,
            self.contribute_hardware.load(Ordering::SeqCst),
            cfg.preferred_nic_name.as_deref(),
            cfg.rpc_guard_port,
            cfg.slot_guard_port,
        );
        cap.fastest_drive_path = self.workspace_root.to_string_lossy().to_string();
        cap.cached_model_digests = self.model_cache.list_cached_digests();
        cap.training_venv_ready = snap.training_venv_ready;
        cap.unsloth_available = snap.unsloth_available;
        cap.llama_cpp_ready = snap.llama_cpp_ready;
        cap.worker_phase = snap.phase;
        cap.worker_error = snap.worker_error;
        cap.sync_progress_pct = snap.sync_progress_pct;
        cap.last_heartbeat_utc = Utc::now();
        cap
    }

    /// Stops every active GPU child / guard immediately (single-tenant VRAM release <= 2s).
    pub async fn stop_active_workload(&self) {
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
        *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()) = WorkUnitSpec::Standby;
    }

    /// Renews deadman timers on any running `slot_guard` or `rpc_guard`.
    pub async fn renew_active_guards(&self, ttl: Duration) {
        let h = self.handles.lock().await;
        if let Some(ref sg) = h.slot_guard {
            let _ = sg.renew_lease(ttl);
        }
        if let Some(ref rg) = h.rpc_guard {
            let _ = rg.renew_lease(ttl);
        }
    }

    /// Single-tenant WorkUnitSpec FSM transition: tears down any prior workload before starting
    /// the newly assigned workload so dual-workload VRAM collisions are impossible.
    pub async fn apply_directive(&self, directive: &HeartbeatDirective) {
        if !self.contribute_hardware.load(Ordering::SeqCst) {
            self.stop_active_workload().await;
            self.set_phase(WorkerPhase::Idle, None);
            return;
        }

        let current = self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let ttl = Duration::from_secs(directive.lease_ttl_sec.clamp(6, 15));
        if current == directive.work_unit {
            self.renew_active_guards(ttl).await;
            if matches!(current, WorkUnitSpec::Standby) {
                let cur_phase = *self.phase.lock().unwrap_or_else(|e| e.into_inner());
                if matches!(cur_phase, WorkerPhase::Idle | WorkerPhase::Probing | WorkerPhase::OfflineSolo) {
                    self.set_phase(WorkerPhase::Ready, None);
                }
            }
            return;
        }

        self.set_phase(WorkerPhase::Draining, None);
        self.stop_active_workload().await;

        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let next = directive.work_unit.clone();
        match &next {
            WorkUnitSpec::Standby => {
                self.set_phase(WorkerPhase::Ready, None);
            }
            WorkUnitSpec::RpcBackbone { rpc_guard_port, rpc_backend_port, coordinator_ip, .. } => {
                self.start_rpc_backbone_unit(&cfg, *rpc_guard_port, *rpc_backend_port, coordinator_ip, ttl).await;
            }
            WorkUnitSpec::SlotWorker { model_digest, slot_guard_port, local_llama_port, parallel_slots, ctx_size, gpu_layers, coordinator_ip, .. } => {
                self.start_slot_worker_unit(&cfg, model_digest, *slot_guard_port, *local_llama_port, *parallel_slots, *ctx_size, *gpu_layers, coordinator_ip, ttl).await;
            }
            WorkUnitSpec::TrainShard { session_id, round, .. } => {
                self.start_python_worker_unit(&cfg, session_id, *round, false).await;
            }
            WorkUnitSpec::TrainEvalOffload { session_id, round, .. } => {
                self.start_python_worker_unit(&cfg, session_id, *round, true).await;
            }
        }
        *self.active_work_unit.lock().unwrap_or_else(|e| e.into_inner()) = next;
    }

    async fn start_rpc_backbone_unit(
        &self, cfg: &WorkerAgentConfig, rpc_guard_port: u16, rpc_backend_port: u16,
        coordinator_ip: &str, ttl: Duration,
    ) {
        let coord_ip: IpAddr = match coordinator_ip.parse() {
            Ok(ip) => ip,
            Err(e) => { self.set_phase(WorkerPhase::Error, Some(format!("Invalid coordinator IP '{coordinator_ip}': {e}"))); return; }
        };
        let rpc_exe = resolve_rpc_server_exe(&cfg.engine_dir);
        if !rpc_exe.is_file() {
            self.set_phase(WorkerPhase::Error, Some(format!("ggml-rpc-server not found at {}", rpc_exe.display())));
            return;
        }
        let mut cmd = Command::new(&rpc_exe);
        cmd.args(["--host", "127.0.0.1", "--port", &rpc_backend_port.to_string()]);
        let child = match ZeroZombieChildGuard::spawn(cmd) {
            Ok(c) => c,
            Err(e) => { self.set_phase(WorkerPhase::Error, Some(format!("Failed spawning rpc-server: {e}"))); return; }
        };
        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), rpc_guard_port);
        let backend_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), rpc_backend_port);
        let rg = match start_rpc_guard(RpcGuardConfig {
            listen_addr: bind_addr, backend_addr, coordinator_ip: coord_ip,
            bind_link_class: LinkClass::WiredEthernet, lease_ttl: ttl, cluster_epoch: 1,
        }).await {
            Ok(g) => g,
            Err(e) => {
                let mut c = child; c.terminate_now();
                self.set_phase(WorkerPhase::Error, Some(format!("Failed starting rpc_guard :{rpc_guard_port}: {e}")));
                return;
            }
        };
        let mut h = self.handles.lock().await;
        h.rpc_child = Some(child);
        h.rpc_guard = Some(rg);
        self.set_phase(WorkerPhase::RpcServing, None);
    }

    #[allow(clippy::too_many_arguments)]
    async fn start_slot_worker_unit(
        &self, cfg: &WorkerAgentConfig, model_digest: &str, slot_guard_port: u16,
        local_llama_port: u16, parallel_slots: u32, ctx_size: u32, gpu_layers: i32,
        coordinator_ip: &str, ttl: Duration,
    ) {
        let coord_ip: IpAddr = match coordinator_ip.parse() {
            Ok(ip) => ip,
            Err(e) => { self.set_phase(WorkerPhase::Error, Some(format!("Invalid coordinator IP '{coordinator_ip}': {e}"))); return; }
        };
        let llama_exe = resolve_llama_server_exe(&cfg.engine_dir);
        if !llama_exe.is_file() {
            self.set_phase(WorkerPhase::Error, Some(format!("llama-server.exe not found at {}", llama_exe.display())));
            return;
        }
        let model_dir = self.model_cache.digest_dir(model_digest);
        let gguf_file = fs::read_dir(&model_dir).ok().and_then(|rd| {
            rd.flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        });
        let Some(model_path) = gguf_file else {
            self.set_phase(WorkerPhase::SyncingModel, Some(format!("Waiting for cached GGUF for digest '{model_digest}'")));
            return;
        };
        let mut cmd = Command::new(&llama_exe);
        cmd.args([
            "--host", "127.0.0.1", "--port", &local_llama_port.to_string(),
            "--model", &model_path.to_string_lossy(),
            "--no-webui", "--offline", "-ngl", &gpu_layers.to_string(),
            "-np", &parallel_slots.max(1).to_string(), "-c", &ctx_size.max(2048).to_string(), "--slots",
        ]);
        let child = match ZeroZombieChildGuard::spawn(cmd) {
            Ok(c) => c,
            Err(e) => { self.set_phase(WorkerPhase::Error, Some(format!("Failed spawning llama-server: {e}"))); return; }
        };
        let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), slot_guard_port);
        let backend_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), local_llama_port);
        match start_slot_guard(SlotGuardConfig {
            bind_addr, backend_addr, coordinator_ip: coord_ip,
            coordinator_link_class: LinkClass::WiredEthernet, auth_token: cfg.auth_token.clone(), lease_ttl: ttl,
        }).await {
            Ok(sg) => {
                sg.attach_child(child);
                self.handles.lock().await.slot_guard = Some(sg);
                self.set_phase(WorkerPhase::SlotServing, None);
            }
            Err(e) => {
                let mut c = child; c.terminate_now();
                self.set_phase(WorkerPhase::Error, Some(format!("Failed starting slot_guard :{slot_guard_port}: {e}")));
            }
        }
    }

    async fn start_python_worker_unit(
        &self, cfg: &WorkerAgentConfig, session_id: &str, round: u32, eval_offload_only: bool,
    ) {
        let scripts_dir = self.workspace_root.join("training");
        let runner = scripts_dir.join("cluster_worker_runner.py");
        if !runner.is_file() {
            self.set_phase(WorkerPhase::SyncingScripts, Some("Waiting for training-bundle script sync".to_string()));
            return;
        }
        let (py_opt, _) = probe_worker_venv_with_extras(&self.workspace_root, cfg.bundle_source_dir.as_deref());
        let python_exe = match py_opt {
            Some(p) => p,
            None => {
                self.maybe_spawn_venv_bootstrap(&scripts_dir).await;
                if eval_offload_only {
                    PathBuf::from("python")
                } else {
                    self.set_phase(
                        WorkerPhase::ProvisioningVenv,
                        Some("Bootstrapping Python .venv (Inference & Tier-3 EvalOffload remain available)".to_string()),
                    );
                    return;
                }
            }
        };
        let mut cmd = Command::new(&python_exe);
        cmd.arg(&runner)
            .args(["--coordinator-url", &cfg.coordinator_url])
            .args(["--node-id", &cfg.node_id])
            .args(["--session-id", session_id])
            .args(["--round", &round.to_string()])
            .args(["--workspace", &self.workspace_root.to_string_lossy()]);
        if eval_offload_only { cmd.arg("--eval-offload"); }
        if !cfg.auth_token.trim().is_empty() { cmd.env("OFLO_CLUSTER_TOKEN", cfg.auth_token.trim()); }
        match ZeroZombieChildGuard::spawn(cmd) {
            Ok(child) => {
                self.handles.lock().await.python_child = Some(child);
                self.set_phase(if eval_offload_only { WorkerPhase::EvalOffload } else { WorkerPhase::Training }, None);
            }
            Err(e) => self.set_phase(WorkerPhase::Error, Some(format!("Failed launching cluster_worker_runner.py: {e}"))),
        }
    }

    async fn maybe_spawn_venv_bootstrap(&self, scripts_dir: &Path) {
        let mut h = self.handles.lock().await;
        if let Some(ref mut child) = h.venv_bootstrap_child {
            if child.is_alive() { return; }
        }
        let venv_dir = self.workspace_root.join(".venv");
        let setup_ps1 = scripts_dir.join("setup-venv.ps1");
        let mut cmd = if setup_ps1.is_file() {
            let mut c = Command::new("powershell.exe");
            c.args([
                "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", &setup_ps1.to_string_lossy(),
                "-VenvDir", &venv_dir.to_string_lossy(),
            ]);
            c
        } else {
            let mut c = Command::new("python");
            c.args(["-m", "venv", &venv_dir.to_string_lossy()]);
            c
        };
        if scripts_dir.is_dir() { cmd.current_dir(scripts_dir); }
        if let Ok(child) = ZeroZombieChildGuard::spawn(cmd) {
            h.venv_bootstrap_child = Some(child);
        }
    }

    pub async fn sync_training_bundle_if_needed(&self, desired_version: Option<&str>) {
        let Some(ver) = desired_version.filter(|s| !s.trim().is_empty()) else { return; };
        if self.synced_bundle_version.lock().unwrap_or_else(|e| e.into_inner()).as_deref() == Some(ver) { return; }
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let base = cfg.coordinator_url.trim_end_matches('/');
        let mut req = self.http_client.get(format!("{base}/oflo/cluster/training-bundle/manifest"));
        if !cfg.auth_token.trim().is_empty() { req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim())); }
        let Ok(resp) = req.send().await else { return; };
        let Ok(manifest) = resp.json::<TrainingBundleManifest>().await else { return; };
        self.set_phase(WorkerPhase::SyncingScripts, None);
        let dest_tar = self.workspace_root.join("training-bundle.tar");
        match download_file_resumable(
            &self.http_client, &format!("{base}/oflo/cluster/training-bundle/archive"),
            &cfg.auth_token, &dest_tar, &manifest.version_sha256, manifest.byte_length, |_, _| {},
        ).await {
            Ok(_) => {
                if let Err(e) = extract_ustar_archive(&dest_tar, &self.workspace_root.join("training")) {
                    self.set_phase(WorkerPhase::Error, Some(format!("Failed extracting bundle: {e}")));
                } else {
                    *self.synced_bundle_version.lock().unwrap_or_else(|e| e.into_inner()) = Some(manifest.version_sha256);
                }
            }
            Err(e) => self.set_phase(WorkerPhase::Error, Some(format!("Bundle sync failed: {e}"))),
        }
    }

    pub async fn sync_model_if_needed(&self, desired_digest: Option<&str>) {
        let Some(digest) = desired_digest.filter(|s| !s.trim().is_empty()) else { return; };
        if self.model_cache.list_cached_digests().iter().any(|d| d == digest) {
            self.model_cache.touch(digest, Utc::now());
            return;
        }
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let base = cfg.coordinator_url.trim_end_matches('/');
        let mut req = self.http_client.get(format!("{base}/oflo/cluster/models/{digest}/manifest"));
        if !cfg.auth_token.trim().is_empty() { req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim())); }
        let Ok(resp) = req.send().await else { return; };
        let Ok(manifest) = resp.json::<ModelManifest>().await else { return; };
        self.set_phase(WorkerPhase::SyncingModel, None);
        let target_dir = self.model_cache.digest_dir(&manifest.digest);
        let mut acc_done = 0u64;
        for entry in &manifest.files {
            let dest = target_dir.join(entry.relative_path.replace('/', std::path::MAIN_SEPARATOR_STR));
            let url = format!("{base}/oflo/cluster/models/{}/files/{}", manifest.digest, entry.index);
            let total = manifest.total_bytes.max(1);
            let res = download_file_resumable(
                &self.http_client, &url, &cfg.auth_token, &dest, &entry.sha256, entry.byte_length,
                |done, _| {
                    let pct = (((acc_done + done) as f64 / total as f64) * 100.0).clamp(0.0, 100.0);
                    *self.sync_progress_pct.lock().unwrap_or_else(|e| e.into_inner()) = Some((pct * 10.0).round() / 10.0);
                },
            ).await;
            match res {
                Ok(n) => acc_done += n,
                Err(e) => {
                    *self.sync_progress_pct.lock().unwrap_or_else(|e| e.into_inner()) = None;
                    self.set_phase(WorkerPhase::Error, Some(format!("Model sync failed: {e}")));
                    return;
                }
            }
        }
        *self.sync_progress_pct.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let _ = self.model_cache.record_cached(&manifest.digest, &manifest.model_tag, manifest.total_bytes, Utc::now());
        self.set_phase(WorkerPhase::Ready, None);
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

    pub async fn send_heartbeat_once(&self) -> Result<HeartbeatDirective, String> {
        let cfg = self.config.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if !self.contribute_hardware.load(Ordering::SeqCst) {
            self.stop_active_workload().await;
            self.send_release_lease("contribute_hardware_disabled").await;
            self.set_phase(WorkerPhase::Idle, None);
            return Err("contribute_hardware_disabled".to_string());
        }
        let cap = self.build_capability();
        let url = format!("{}/oflo/cluster/heartbeat", cfg.coordinator_url.trim_end_matches('/'));
        let mut req = self.http_client.post(&url).json(&serde_json::json!({
            "leaseTtlSec": cfg.lease_ttl_sec.clamp(6, 15),
            "capability": cap,
        }));
        if !cfg.auth_token.trim().is_empty() {
            req = req.header("Authorization", format!("Bearer {}", cfg.auth_token.trim()));
        }
        let resp = req.send().await.map_err(|e| format!("Heartbeat unreachable: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("Heartbeat HTTP {}", resp.status()));
        }
        let directive = resp.json::<HeartbeatDirective>().await.map_err(|e| format!("Invalid directive JSON: {e}"))?;
        self.sync_training_bundle_if_needed(directive.training_bundle_version.as_deref()).await;
        self.sync_model_if_needed(directive.desired_model_digest.as_deref()).await;
        self.apply_directive(&directive).await;
        Ok(directive)
    }

    /// Runs the 3s pull-heartbeat + `<200ms` `/worker/wake` loop until `shutdown_rx` resolves.
    pub async fn run_loop(
        self: Arc<Self>,
        mut shutdown_rx: tokio::sync::oneshot::Receiver<()>,
    ) {
        let interval_sec = self.config.lock().unwrap_or_else(|e| e.into_inner()).heartbeat_interval_sec.clamp(1, 5);
        let mut ticker = tokio::time::interval(Duration::from_secs(interval_sec));
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    self.stop_active_workload().await;
                    self.send_release_lease("worker_shutdown").await;
                    break;
                }
                _ = ticker.tick() => {
                    if let Err(e) = self.send_heartbeat_once().await {
                        if e != "contribute_hardware_disabled" {
                            self.set_phase(WorkerPhase::OfflineSolo, Some(e));
                        }
                    }
                }
                _ = self.wake_notify.notified() => {
                    let _ = self.send_heartbeat_once().await;
                }
            }
        }
    }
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
mod tests {
    use super::*;
    use crate::cluster::models::{InferenceRole, LeaseState, StorageBusType, TrainingTier};
    use tempfile::tempdir;

    #[test]
    fn portable_workspace_picks_fastest_drive_without_hardcodes() {
        let tmp = tempdir().unwrap();
        let drives = vec![
            StorageDriveProfile {
                drive_root: "C:\\".into(),
                bus_type: StorageBusType::SataSsd,
                seq_read_mbps: 500.0,
                free_bytes: 200 * 1024 * 1024 * 1024,
                ..StorageDriveProfile::default()
            },
            StorageDriveProfile {
                drive_root: "E:\\".into(),
                bus_type: StorageBusType::Nvme,
                seq_read_mbps: 6800.0,
                free_bytes: 400 * 1024 * 1024 * 1024,
                ..StorageDriveProfile::default()
            },
        ];
        let picked = select_worker_workspace_root(&drives, 25, tmp.path());
        assert_eq!(picked, PathBuf::from("E:\\").join("OfloClusterWorker"));

        // Falls back cleanly when no drive has enough space
        let fallback = select_worker_workspace_root(&drives, 10_000, tmp.path());
        assert_eq!(fallback, tmp.path().join("cluster-worker"));
    }

    #[tokio::test]
    async fn worker_agent_transitions_cleanly_on_opt_out_and_standby() {
        let tmp = tempdir().unwrap();
        let cfg = WorkerAgentConfig::default_for_node(
            "http://127.0.0.1:11438".into(),
            "token-12345678901234567890123456".into(),
            "worker-test".into(),
            "TEST-HOST".into(),
            "host".into(),
            tmp.path().to_path_buf(),
            tmp.path().join("engine"),
        );
        let agent = WorkerAgent::new(cfg, Arc::new(Notify::new()));
        let dir = HeartbeatDirective {
            ok: true,
            cluster_epoch: 1,
            lease_state: LeaseState::Active,
            lease_ttl_sec: 12,
            expires_utc: Utc::now() + chrono::Duration::seconds(12),
            next_heartbeat_sec: 3,
            assigned_training_tier: TrainingTier::EvalOffload,
            assigned_inference_role: InferenceRole::Offline,
            work_unit_id: None,
            work_unit: WorkUnitSpec::Standby,
            training_bundle_version: None,
            desired_model_digest: None,
            desired_model_tag: None,
            message: "ok".into(),
        };
        agent.apply_directive(&dir).await;
        assert_eq!(agent.snapshot().phase, WorkerPhase::Ready);

        agent.set_contribute_hardware(false);
        agent.apply_directive(&dir).await;
        assert_eq!(agent.snapshot().phase, WorkerPhase::Idle);
        assert_eq!(agent.snapshot().active_work_unit, WorkUnitSpec::Standby);
    }
}
