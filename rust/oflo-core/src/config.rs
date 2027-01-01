use crate::cluster::models::{
    ClusterMachineRole, ClusterNetworkLinkMode, ClusterTransportMode, FastestDrivePolicy,
    DEFAULT_CLUSTER_DAEMON_PORT, DEFAULT_CLUSTER_LEASE_TTL_MS, DEFAULT_HELPER_DRAFT_PORT,
    DEFAULT_RPC_BACKEND_PORT, DEFAULT_RPC_GUARD_PORT, DEFAULT_VERIFYD_PORT,
};
use crate::dpapi;
use crate::lan_policy;
use crate::models::{
    ConfigSaveResult, EngineTargetMode, LanHostBinding, OfloConfig, OfloRole, OfloSecrets,
};
use crate::resilience::{self, CachedJsonFile};
use chrono::Utc;
use rand::RngCore;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// Single authoritative configuration store for Oflo (`oflo-config.json` + DPAPI `oflo-secrets.bin`).
///
/// Implements:
/// - **Bug 4 fix:** Canonical SHA-256 semantic hashing (`compute_semantic_hash`) so identical saves
///   return `changed = false` and never bump `config_version` or churn compatibility files.
/// - **Bug 1 fix (`LanRouteGuard`):** Preserves `last_known_lan_host`; when `role == Client` and
///   `lan_host.is_none()`, NEVER overwrites existing valid RFC1918 LAN routes in
///   `~/local-aide/config.json` or `jstack.local.json` and NEVER deletes `resolved-endpoint.json`.
/// - **Bug 2 fix (`resolve_engine_target_mode`):** Explicitly returns `EngineTargetMode::ClientUnpaired`
///   when `role == Client && lan_host.is_none()`.
/// - Client-safe remote merge (`merge_remote_host_config`) preserving Client-local settings.
type SecretsCacheEntry = (Option<(SystemTime, u64)>, OfloSecrets);
type ConfigMemCacheEntry = (Option<(SystemTime, u64)>, Arc<OfloConfig>);

struct CrossProcessLockGuard {
    lock_path: PathBuf,
}

impl Drop for CrossProcessLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

fn acquire_cross_process_lock(lock_path: &Path) -> Option<CrossProcessLockGuard> {
    if let Some(parent) = lock_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let deadline = Instant::now() + Duration::from_millis(600);
    loop {
        match fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(lock_path)
        {
            Ok(mut f) => {
                use std::io::Write;
                let _ = write!(f, "{}", std::process::id());
                return Some(CrossProcessLockGuard {
                    lock_path: lock_path.to_path_buf(),
                });
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if let Ok(meta) = fs::metadata(lock_path) {
                    if let Ok(modified) = meta.modified() {
                        if SystemTime::now()
                            .duration_since(modified)
                            .unwrap_or_default()
                            > Duration::from_secs(10)
                        {
                            let _ = fs::remove_file(lock_path);
                            continue;
                        }
                    }
                }
                if Instant::now() >= deadline {
                    return None;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => return None,
        }
    }
}

/// Outcome recorded when [`OfloConfigStore`] self-heals a corrupt `oflo-config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigRecoveryEvent {
    /// Corrupt primary file was quarantined to `oflo-config.json.corrupt.<ts>` and restored from `.bak`.
    RestoredFromBackup,
    /// Corrupt primary file was quarantined to `oflo-config.json.corrupt.<ts>` and replaced with clean defaults.
    ResetToCleanDefaults,
}

pub struct OfloConfigStore {
    gate: Mutex<()>,
    config_cache: CachedJsonFile<OfloConfig>,
    config_mem_cache: Mutex<Option<ConfigMemCacheEntry>>,
    secrets_cache: Mutex<Option<SecretsCacheEntry>>,
    last_recovery: Mutex<Option<ConfigRecoveryEvent>>,
    state_dir: PathBuf,
    config_path: PathBuf,
    config_lock_path: PathBuf,
    secrets_path: PathBuf,
    repo_root_override: Option<PathBuf>,
}

impl OfloConfigStore {
    pub fn new(state_dir: impl Into<PathBuf>, repo_root_override: Option<PathBuf>) -> Self {
        let state_dir = state_dir.into();
        let config_path = state_dir.join("oflo-config.json");
        let config_lock_path = state_dir.join("oflo-config.json.lock");
        let secrets_path = state_dir.join("oflo-secrets.bin");
        Self {
            gate: Mutex::new(()),
            config_cache: CachedJsonFile::new(&config_path),
            config_mem_cache: Mutex::new(None),
            secrets_cache: Mutex::new(None),
            last_recovery: Mutex::new(None),
            state_dir,
            config_path,
            config_lock_path,
            secrets_path,
            repo_root_override,
        }
    }

    /// Returns the most recent corrupt-config self-healing recovery event observed by this store.
    pub fn last_recovery_event(&self) -> Option<ConfigRecoveryEvent> {
        self.last_recovery
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn default_state_dir() -> PathBuf {
        if let Ok(env_dir) = std::env::var("LOCAL_AIDE_STATE_DIR") {
            let trimmed = env_dir.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("local-aide")
            .join("state")
    }

    pub fn state_dir(&self) -> &Path {
        &self.state_dir
    }

    pub fn config_path(&self) -> &Path {
        &self.config_path
    }

    pub fn secrets_path(&self) -> &Path {
        &self.secrets_path
    }

    pub fn resolve_repo_root(&self) -> PathBuf {
        if let Some(ref ov) = self.repo_root_override {
            if ov.is_dir() {
                return ov.clone();
            }
        }
        for key in ["OFLO_REPO_ROOT", "JSTACK_ROOT"] {
            if let Ok(v) = std::env::var(key) {
                let p = PathBuf::from(v.trim());
                if p.is_dir() {
                    return p;
                }
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            let mut cur = exe.parent();
            for _ in 0..8 {
                if let Some(dir) = cur {
                    if dir.join("harnesses.json").is_file() || dir.join("hosts.json").is_file() {
                        return dir.to_path_buf();
                    }
                    cur = dir.parent();
                } else {
                    break;
                }
            }
        }
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    pub fn resolve_default_models_dir(&self, cfg: Option<&OfloConfig>) -> PathBuf {
        if let Some(c) = cfg {
            if let Some(first) = c
                .model_dirs
                .iter()
                .map(|s| s.trim())
                .find(|s| !s.is_empty())
            {
                return PathBuf::from(first);
            }
        }
        crate::gguf_catalog::default_models_dir()
    }

    pub fn resolve_default_ollama_models_dir(&self, cfg: Option<&OfloConfig>) -> PathBuf {
        self.resolve_default_models_dir(cfg)
    }

    pub fn resolve_training_dir(&self, cfg: Option<&OfloConfig>) -> PathBuf {
        if let Some(c) = cfg {
            if !c.training_dir.trim().is_empty() {
                return PathBuf::from(c.training_dir.trim());
            }
        }
        for key in ["OFLO_TRAINING_DIR", "LOCAL_AIDE_TRAINING_DIR"] {
            if let Ok(env) = std::env::var(key) {
                let trimmed = env.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed);
                }
            }
        }
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("oflo")
            .join("training")
    }

    pub fn resolve_engine_dir(&self) -> PathBuf {
        if let Ok(env) = std::env::var("OFLO_ENGINE_DIR") {
            let trimmed = env.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        let user_engine = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("local-aide")
            .join("engine");
        if user_engine.is_dir() {
            return user_engine;
        }
        self.resolve_repo_root().join("local-aide").join("engine")
    }

    fn config_file_sig(&self) -> Option<(SystemTime, u64)> {
        let meta = fs::metadata(&self.config_path).ok()?;
        Some((meta.modified().ok()?, meta.len()))
    }

    pub fn load_arc(&self) -> Arc<OfloConfig> {
        let sig = self.config_file_sig();
        if sig.is_some() {
            if let Ok(cache) = self.config_mem_cache.lock() {
                if let Some((ref cached_sig, ref cached_cfg)) = *cache {
                    if *cached_sig == sig {
                        return Arc::clone(cached_cfg);
                    }
                }
            }
        }
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let sig_locked = self.config_file_sig();
        if sig_locked.is_some() {
            if let Ok(cache) = self.config_mem_cache.lock() {
                if let Some((ref cached_sig, ref cached_cfg)) = *cache {
                    if *cached_sig == sig_locked {
                        return Arc::clone(cached_cfg);
                    }
                }
            }
        }
        let loaded = self
            .load_unlocked()
            .unwrap_or_else(|| self.bootstrap_default_config());
        let arc = Arc::new(loaded);
        if let Ok(mut cache) = self.config_mem_cache.lock() {
            *cache = Some((self.config_file_sig(), Arc::clone(&arc)));
        }
        arc
    }

    pub fn load(&self) -> OfloConfig {
        (*self.load_arc()).clone()
    }

    fn load_unlocked(&self) -> Option<OfloConfig> {
        if self.config_path.is_file() {
            if let Ok(raw_bytes) = fs::read(&self.config_path) {
                if let Some(parsed) = parse_oflo_config_tolerant(&raw_bytes) {
                    let sanitized = Self::sanitize(parsed, None);
                    self.config_cache.store_cached(sanitized.clone());
                    return Some(sanitized);
                }
                // Primary config is corrupt: quarantine to *.corrupt.<ts>, then try tolerant .bak
                // restore; if no valid backup exists, heal disk with clean defaults instead of
                // leaving corrupt JSON behind or crashing.
                resilience::quarantine_corrupt_file(&self.config_path, &raw_bytes);
                let bak_path = resilience::backup_path_for(&self.config_path);
                if bak_path.is_file() {
                    if let Ok(bak_bytes) = fs::read(&bak_path) {
                        if let Some(parsed_bak) = parse_oflo_config_tolerant(&bak_bytes) {
                            let _ = resilience::write_atomic_file_safe(&self.config_path, &bak_bytes);
                            let sanitized = Self::sanitize(parsed_bak, None);
                            self.config_cache.store_cached(sanitized.clone());
                            *self.last_recovery.lock().unwrap_or_else(|e| e.into_inner()) =
                                Some(ConfigRecoveryEvent::RestoredFromBackup);
                            return Some(sanitized);
                        }
                    }
                }
                let defaults = Self::sanitize(self.bootstrap_default_config(), None);
                if let Ok(json) = serde_json::to_string_pretty(&defaults) {
                    let _ = resilience::write_atomic_str_safe(
                        &self.config_path,
                        &format!("{json}\n"),
                    );
                }
                self.config_cache.store_cached(defaults.clone());
                *self.last_recovery.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(ConfigRecoveryEvent::ResetToCleanDefaults);
                return Some(defaults);
            }
        }
        // Primary file missing: attempt tolerant restore from .bak if present.
        let bak_path = resilience::backup_path_for(&self.config_path);
        if bak_path.is_file() {
            if let Ok(bak_bytes) = fs::read(&bak_path) {
                if let Some(parsed_bak) = parse_oflo_config_tolerant(&bak_bytes) {
                    let _ = resilience::write_atomic_file_safe(&self.config_path, &bak_bytes);
                    let sanitized = Self::sanitize(parsed_bak, None);
                    self.config_cache.store_cached(sanitized.clone());
                    *self.last_recovery.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(ConfigRecoveryEvent::RestoredFromBackup);
                    return Some(sanitized);
                }
            }
        }
        self.config_cache
            .load_or_restore_with(|loaded| Self::sanitize(loaded, None))
    }

    fn bootstrap_default_config(&self) -> OfloConfig {
        let default_dir = self
            .resolve_default_models_dir(None)
            .to_string_lossy()
            .to_string();
        OfloConfig {
            model_dirs: vec![default_dir],
            ollama_models_dir: String::new(),
            training_dir: self
                .resolve_training_dir(None)
                .to_string_lossy()
                .to_string(),
            ..OfloConfig::default()
        }
    }

    /// Saves `config` atomically under both an in-process mutex and a cross-process lockfile
    /// (`oflo-config.json.lock`), bumping `config_version` ONLY if canonical semantic content changed
    /// (excluding `configVersion`, `updatedUtc`, and `evaluatedUtc`).
    pub fn save(
        &self,
        config: OfloConfig,
        project_compat_files: bool,
    ) -> io::Result<ConfigSaveResult> {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let _xproc = acquire_cross_process_lock(&self.config_lock_path);
        let prev = self.load_unlocked();
        let mut candidate = Self::sanitize(config, prev.as_ref());
        candidate.schema_version = 2;

        if let Some(ref prev_cfg) = prev {
            let prev_hash = compute_semantic_hash(prev_cfg);
            let next_hash = compute_semantic_hash(&candidate);
            if prev_hash == next_hash {
                if let Ok(mut cache) = self.config_mem_cache.lock() {
                    *cache = Some((self.config_file_sig(), Arc::new(prev_cfg.clone())));
                }
                return Ok(ConfigSaveResult {
                    config: prev_cfg.clone(),
                    changed: false,
                });
            }
        }

        let prev_ver = prev.as_ref().map(|p| p.config_version).unwrap_or(0);
        let next_ver = candidate.config_version.max(prev_ver.saturating_add(1));
        candidate.config_version = next_ver;
        candidate.updated_utc = Utc::now();

        fs::create_dir_all(&self.state_dir)?;
        self.config_cache.save_with_backup(&candidate)?;
        if let Ok(mut cache) = self.config_mem_cache.lock() {
            *cache = Some((self.config_file_sig(), Arc::new(candidate.clone())));
        }

        if project_compat_files {
            self.project_compatibility_files_unlocked(&candidate);
        }

        Ok(ConfigSaveResult {
            config: candidate,
            changed: true,
        })
    }

    fn secrets_file_sig(&self) -> Option<(std::time::SystemTime, u64)> {
        let meta = fs::metadata(&self.secrets_path).ok()?;
        Some((meta.modified().ok()?, meta.len()))
    }

    pub fn load_secrets(&self) -> OfloSecrets {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let sig = self.secrets_file_sig();
        if let Ok(cache) = self.secrets_cache.lock() {
            if let Some((ref cached_sig, ref cached_sec)) = *cache {
                if *cached_sig == sig {
                    return cached_sec.clone();
                }
            }
        }
        let loaded = dpapi::load_secrets_file(&self.secrets_path);
        if let Ok(mut cache) = self.secrets_cache.lock() {
            *cache = Some((sig, loaded.clone()));
        }
        loaded
    }

    pub fn save_secrets(&self, secrets: &OfloSecrets) -> io::Result<()> {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        dpapi::save_secrets_file(&self.secrets_path, secrets)?;
        if let Ok(mut cache) = self.secrets_cache.lock() {
            *cache = Some((self.secrets_file_sig(), secrets.clone()));
        }
        if !secrets.host_auth_token.trim().is_empty() {
            let gw_path = self.state_dir.join("gateway-token.txt");
            write_atomic(&gw_path, secrets.host_auth_token.trim())?;
        }
        Ok(())
    }

    pub fn ensure_host_auth_token(&self) -> io::Result<String> {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let mut sec = dpapi::load_secrets_file(&self.secrets_path);
        if sec.host_auth_token.trim().len() >= 32 {
            if let Ok(mut cache) = self.secrets_cache.lock() {
                *cache = Some((self.secrets_file_sig(), sec.clone()));
            }
            return Ok(sec.host_auth_token.trim().to_string());
        }
        let secrets_non_empty = fs::metadata(&self.secrets_path)
            .map(|m| m.len() > 0)
            .unwrap_or(false);
        let secrets_transient_unreadable = secrets_non_empty
            && sec.host_auth_token.trim().is_empty()
            && sec.paired_host_token.trim().is_empty();
        let gw_path = self.state_dir.join("gateway-token.txt");
        if let Ok(raw) = fs::read_to_string(&gw_path) {
            let existing = raw.trim();
            if existing.len() >= 32 {
                if !secrets_transient_unreadable {
                    sec.host_auth_token = existing.to_string();
                    dpapi::save_secrets_file(&self.secrets_path, &sec)?;
                    if let Ok(mut cache) = self.secrets_cache.lock() {
                        *cache = Some((self.secrets_file_sig(), sec));
                    }
                }
                return Ok(existing.to_string());
            }
        }
        if secrets_transient_unreadable {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "oflo-secrets.bin exists but could not be decrypted; refusing to overwrite paired secrets",
            ));
        }
        self.rotate_host_auth_token_unlocked()
    }

    pub fn rotate_host_auth_token(&self) -> io::Result<String> {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        self.rotate_host_auth_token_unlocked()
    }

    fn rotate_host_auth_token_unlocked(&self) -> io::Result<String> {
        let mut raw = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut raw);
        let token = hex::encode(raw);
        let mut sec = dpapi::load_secrets_file(&self.secrets_path);
        sec.host_auth_token = token.clone();
        dpapi::save_secrets_file(&self.secrets_path, &sec)?;
        if let Ok(mut cache) = self.secrets_cache.lock() {
            *cache = Some((self.secrets_file_sig(), sec));
        }
        let gw_path = self.state_dir.join("gateway-token.txt");
        write_atomic(&gw_path, &token)?;
        Ok(token)
    }

    pub fn project_compatibility_files(&self, cfg: &OfloConfig) {
        let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        self.project_compatibility_files_unlocked(cfg);
    }

    fn project_compatibility_files_unlocked(&self, cfg: &OfloConfig) {
        let user_local_aide_root = self
            .state_dir
            .parent()
            .unwrap_or(&self.state_dir)
            .to_path_buf();
        let repo_root = self.resolve_repo_root();

        // Bug 1 fix (LanRouteGuard): When role == Client (or Cluster Host) && lan_host.is_none(),
        // NEVER clobber existing valid RFC1918 LAN routes and NEVER delete resolved-endpoint.json!
        let uses_remote_engine = uses_remote_server_engine(cfg);
        let unpaired_client_guard = uses_remote_engine && cfg.lan_host.is_none();

        if !unpaired_client_guard {
            let resolved_cache = self.state_dir.join("resolved-endpoint.json");
            if resolved_cache.exists() {
                if let Err(err) = fs::remove_file(&resolved_cache) {
                    log_compat_error(&resolved_cache, err);
                }
            }
        }

        // 2. Project local-aide/config.json (LAN hosts + active model; never Tailscale)
        {
            let local_cfg_path = user_local_aide_root.join("config.json");
            match read_json_object_or_new(&local_cfg_path) {
                Ok(mut obj) => {
                    if !cfg.active_model.tag.trim().is_empty() {
                        obj.insert(
                            "model".to_string(),
                            Value::String(cfg.active_model.tag.clone()),
                        );
                    }

                    let allow_ll = allows_wired_link_local(cfg);
                    let preserve_existing_hosts = unpaired_client_guard
                        && json_array_has_valid_lan_ip(obj.get("hosts"), allow_ll);
                    if !preserve_existing_hosts {
                        let mut hosts = Vec::new();
                        if uses_remote_engine {
                            if let Some(ref lh) = cfg.lan_host {
                                if !lh.ip.trim().is_empty() {
                                    hosts.push(Value::String(lh.ip.clone()));
                                }
                            }
                        }
                        hosts.push(Value::String("127.0.0.1".to_string()));
                        obj.insert("hosts".to_string(), Value::Array(hosts));
                    }
                    obj.remove("tailscaleHost");
                    persist_compat_json(&local_cfg_path, &Value::Object(obj));
                }
                Err(err) => log_compat_error(&local_cfg_path, err),
            }
        }

        // 3. Project local-aide/swarm-config.json
        for swarm_path in dedup_paths([
            user_local_aide_root.join("swarm-config.json"),
            repo_root.join("local-aide").join("swarm-config.json"),
        ]) {
            if !swarm_path.is_file() {
                continue;
            }
            match read_json_object_or_new(&swarm_path) {
                Ok(mut obj) => {
                    obj.insert(
                        "localAgentsFirst".to_string(),
                        Value::from(cfg.slots.resolved_count),
                    );
                    obj.insert(
                        "maxLocalSlots".to_string(),
                        Value::from(cfg.slots.resolved_count),
                    );
                    persist_compat_json(&swarm_path, &Value::Object(obj));
                }
                Err(err) => log_compat_error(&swarm_path, err),
            }
        }

        // 4. Surgical patch jstack.local.json if present in repo root
        {
            let jstack_local_path = repo_root.join("jstack.local.json");
            if jstack_local_path.is_file() {
                match read_json_object_or_new(&jstack_local_path) {
                    Ok(mut root) => {
                        let la_val = root
                            .entry("localAide".to_string())
                            .or_insert_with(|| Value::Object(Map::new()));
                        if !la_val.is_object() {
                            *la_val = Value::Object(Map::new());
                        }
                        if let Some(la) = la_val.as_object_mut() {
                            if !cfg.active_model.tag.trim().is_empty() {
                                la.insert(
                                    "model".to_string(),
                                    Value::String(cfg.active_model.tag.clone()),
                                );
                            }
                            let allow_ll = allows_wired_link_local(cfg);
                            let preserve_existing = unpaired_client_guard
                                && json_array_has_valid_lan_ip(la.get("lanHosts"), allow_ll);
                            if !preserve_existing {
                                let mut lan_hosts = Vec::new();
                                if uses_remote_engine {
                                    if let Some(ref lh) = cfg.lan_host {
                                        if !lh.ip.trim().is_empty() {
                                            lan_hosts.push(Value::String(lh.ip.clone()));
                                        }
                                    }
                                }
                                lan_hosts.push(Value::String("127.0.0.1".to_string()));
                                la.insert("lanHosts".to_string(), Value::Array(lan_hosts));
                            }
                            la.remove("tailscaleHost");
                        }
                        persist_compat_json(&jstack_local_path, &Value::Object(root));
                    }
                    Err(err) => log_compat_error(&jstack_local_path, err),
                }
            }
        }

        // 5. Project engine-config.json on Standalone, Host, or Cluster Server only (never Client or Cluster Host)
        let repo_is_git = repo_root.join(".git").exists();
        if !uses_remote_engine {
            let models_dir = self.resolve_default_ollama_models_dir(Some(cfg));
            let blobs_dir = models_dir.join("blobs");
            let live_eng_path = self.resolve_engine_dir().join("engine-config.json");
            let repo_eng_path = repo_root
                .join("local-aide")
                .join("engine")
                .join("engine-config.json");
            let mut eng_candidates = vec![live_eng_path.clone()];
            if !repo_is_git || !live_eng_path.is_file() {
                eng_candidates.push(repo_eng_path);
            }
            for eng_path in dedup_paths(eng_candidates) {
                if !eng_path.is_file() {
                    continue;
                }
                let mut obj = match read_json_object_or_new(&eng_path) {
                    Ok(obj) => obj,
                    Err(err) => {
                        log_compat_error(&eng_path, err);
                        continue;
                    }
                };
                if !cfg.active_model.tag.trim().is_empty() {
                    let prev_tag = obj
                        .get("modelTag")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let prev_digest = obj
                        .get("modelDigest")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let model_changed = (!prev_tag.is_empty()
                        && !prev_tag.eq_ignore_ascii_case(cfg.active_model.tag.trim()))
                        || (!prev_digest.is_empty()
                            && !cfg.active_model.digest.trim().is_empty()
                            && !prev_digest.eq_ignore_ascii_case(cfg.active_model.digest.trim()));
                    if model_changed {
                        for stale_key in [
                            "loraPath",
                            "tensorOverrides",
                            "strataTensorOverrides",
                            "allCpuMoe",
                            "nCpuMoe",
                            "nCpuFfn",
                            "moeCacheMiB",
                            "perDeviceMoeCacheMiB",
                            "moeCachePerDeviceMiB",
                        ] {
                            obj.remove(stale_key);
                        }
                    }
                    obj.insert(
                        "modelTag".to_string(),
                        Value::String(cfg.active_model.tag.clone()),
                    );
                    obj.insert(
                        "modelFamily".to_string(),
                        Value::String(cfg.active_model.family.clone()),
                    );
                    obj.insert(
                        "modelParamSize".to_string(),
                        Value::String(cfg.active_model.param_size.clone()),
                    );
                    obj.insert(
                        "modelQuant".to_string(),
                        Value::String(cfg.active_model.quant.clone()),
                    );
                    obj.insert(
                        "modelDigest".to_string(),
                        Value::String(cfg.active_model.digest.clone()),
                    );
                    let mode = if cfg.active_model.engine_mode.trim().is_empty() {
                        "llama-server".to_string()
                    } else {
                        cfg.active_model.engine_mode.clone()
                    };
                    obj.insert("mode".to_string(), Value::String(mode));
                    obj.insert(
                        "specType".to_string(),
                        Value::String(
                            crate::gguf::resolve_optimal_spec_type(
                                cfg.active_model.capabilities.supports_draft_mtp,
                            )
                            .to_string(),
                        ),
                    );
                    if cfg.active_model.capabilities.supports_draft_mtp
                        && !obj.contains_key("specDraftNMax")
                    {
                        obj.insert(
                            "specDraftNMax".to_string(),
                            Value::from(crate::gguf::DEFAULT_MTP_DRAFT_N_MAX),
                        );
                    }
                    let existing_local_shards: Vec<String> = cfg
                        .active_model
                        .gguf_paths
                        .iter()
                        .filter(|p| !p.trim().is_empty() && Path::new(p).is_file())
                        .cloned()
                        .collect();
                    if !existing_local_shards.is_empty() {
                        obj.insert(
                            "modelPath".to_string(),
                            Value::String(existing_local_shards[0].clone()),
                        );
                        obj.insert(
                            "modelShardPaths".to_string(),
                            Value::Array(
                                existing_local_shards
                                    .into_iter()
                                    .map(Value::String)
                                    .collect(),
                            ),
                        );
                    }
                }
                obj.insert(
                    "nParallel".to_string(),
                    Value::from(cfg.slots.resolved_count),
                );
                obj.insert(
                    "ctxTotal".to_string(),
                    Value::from(cfg.slots.ctx_total_tokens),
                );
                obj.insert(
                    "kvUnifiedPerSlot".to_string(),
                    Value::from(cfg.slots.kv_per_slot_tokens),
                );
                let kv = cfg.slots.effective_kv_cache_type().to_string();
                obj.insert("kvType".to_string(), Value::String(kv));
                obj.insert(
                    "ollamaModelsDir".to_string(),
                    Value::String(models_dir.to_string_lossy().to_string()),
                );
                obj.insert(
                    "ollamaBlobsDir".to_string(),
                    Value::String(blobs_dir.to_string_lossy().to_string()),
                );
                persist_compat_json(&eng_path, &Value::Object(obj));
            }
        }

        // 6. Project training config.json (never dirtying a Git-tracked training-staging template when a live dir exists)
        if cfg.role != OfloRole::Client {
            let live_tr_path = self.resolve_training_dir(Some(cfg)).join("config.json");
            let repo_tr_path = repo_root
                .join("local-aide")
                .join("training-staging")
                .join("config.json");
            let mut tr_candidates = vec![live_tr_path.clone()];
            if !repo_is_git || !live_tr_path.parent().is_some_and(|p| p.is_dir()) {
                tr_candidates.push(repo_tr_path);
            }
            let training_cfg_paths = dedup_paths(tr_candidates);
            for tr_path in training_cfg_paths {
                if !tr_path.is_file() {
                    continue;
                }
                let mut obj = match read_json_object_or_new(&tr_path) {
                    Ok(obj) => obj,
                    Err(err) => {
                        log_compat_error(&tr_path, err);
                        continue;
                    }
                };
                obj.insert(
                    "training_method".to_string(),
                    Value::String(cfg.training.method.as_key().to_string()),
                );
                let effective_base_tag = if !cfg.training.base_model_tag.trim().is_empty() {
                    cfg.training.base_model_tag.trim().to_string()
                } else {
                    cfg.active_model.tag.trim().to_string()
                };
                let effective_base_digest = if !cfg.training.base_model_digest.trim().is_empty() {
                    cfg.training.base_model_digest.trim().to_string()
                } else if cfg.training.base_model_tag.trim().is_empty()
                    || cfg
                        .training
                        .base_model_tag
                        .trim()
                        .eq_ignore_ascii_case(cfg.active_model.tag.trim())
                {
                    cfg.active_model.digest.trim().to_string()
                } else {
                    String::new()
                };
                if !effective_base_tag.is_empty() {
                    obj.insert(
                        "base_model_tag".to_string(),
                        Value::String(effective_base_tag.clone()),
                    );
                    obj.insert(
                        "ollama_live_tag".to_string(),
                        Value::String(effective_base_tag.clone()),
                    );
                }
                if !effective_base_digest.is_empty() {
                    obj.insert(
                        "base_model_digest".to_string(),
                        Value::String(effective_base_digest),
                    );
                }
                if !cfg.active_model.gguf_paths.is_empty()
                    && (effective_base_tag.is_empty()
                        || effective_base_tag.eq_ignore_ascii_case(cfg.active_model.tag.trim()))
                {
                    obj.insert(
                        "base_model_gguf_paths".to_string(),
                        Value::Array(
                            cfg.active_model
                                .gguf_paths
                                .iter()
                                .cloned()
                                .map(Value::String)
                                .collect(),
                        ),
                    );
                }
                obj.insert(
                    "auto_dataset_packs".to_string(),
                    Value::Bool(cfg.training.auto_dataset_packs),
                );
                obj.insert(
                    "schedule_enabled".to_string(),
                    Value::Bool(cfg.training.schedule.enabled),
                );
                obj.insert(
                    "window_start_local".to_string(),
                    Value::String(cfg.training.schedule.start_time_local.clone()),
                );
                obj.insert(
                    "window_end_local".to_string(),
                    Value::String(cfg.training.schedule.end_time_local.clone()),
                );
                obj.insert(
                    "window_days".to_string(),
                    Value::Array(
                        cfg.training
                            .schedule
                            .days_of_week
                            .iter()
                            .cloned()
                            .map(Value::String)
                            .collect(),
                    ),
                );
                obj.insert(
                    "pause_on_active_query".to_string(),
                    Value::Bool(cfg.training.schedule.pause_on_active_query),
                );

                let packs_arr: Vec<Value> = cfg
                    .training
                    .datasets
                    .iter()
                    .map(|ds| {
                        let mut item = Map::new();
                        item.insert("packId".to_string(), Value::String(ds.pack_id.clone()));
                        item.insert("weight".to_string(), Value::from(ds.weight));
                        if let Some(ref cp) = ds.custom_path {
                            if !cp.trim().is_empty() {
                                item.insert("customPath".to_string(), Value::String(cp.clone()));
                            }
                        }
                        if let Some(ref hf) = ds.custom_hf_repo {
                            if !hf.trim().is_empty() {
                                item.insert("customHfRepo".to_string(), Value::String(hf.clone()));
                            }
                        }
                        if let Some(ref cf) = ds.custom_format {
                            if !cf.trim().is_empty() {
                                item.insert("customFormat".to_string(), Value::String(cf.clone()));
                            }
                        }
                        Value::Object(item)
                    })
                    .collect();
                obj.insert("dataset_packs".to_string(), Value::Array(packs_arr));
                let cluster_train_enabled =
                    (cfg.role == OfloRole::Cluster || cfg.cluster.enabled) && cfg.cluster.training.enabled;
                let node_mode_str = cfg.cluster.effective_node_mode().as_str().to_string();
                let net_mode_str = cfg.cluster.network_link_mode.as_str().to_string();
                // Preserve any extra pre-existing fields in clusterTraining instead of wiping them!
                let mut ct_obj = obj
                    .get("clusterTraining")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                ct_obj.insert("enabled".to_string(), Value::Bool(cluster_train_enabled));
                ct_obj.insert("nodeMode".to_string(), Value::String(node_mode_str.clone()));
                ct_obj.insert(
                    "contributeHostHardware".to_string(),
                    Value::Bool(cfg.cluster.contribute_host_hardware),
                );
                ct_obj.insert(
                    "networkLinkMode".to_string(),
                    Value::String(net_mode_str.clone()),
                );
                ct_obj.insert(
                    "syncStrategy".to_string(),
                    Value::String(cfg.cluster.training.sync_strategy.as_str().to_string()),
                );
                ct_obj.insert(
                    "parallelismMode".to_string(),
                    Value::String(cfg.cluster.training.parallelism_mode.as_str().to_string()),
                );
                ct_obj.insert(
                    "requireCluster".to_string(),
                    Value::Bool(cfg.cluster.training.require_cluster),
                );
                if let Some(allow_deg) = cfg.cluster.training.allow_degraded_solo {
                    ct_obj.insert("allowDegradedSolo".to_string(), Value::Bool(allow_deg));
                } else {
                    ct_obj.remove("allowDegradedSolo");
                }
                ct_obj.insert(
                    "freshSession".to_string(),
                    Value::Bool(cfg.cluster.training.fresh_session),
                );
                ct_obj.insert(
                    "containerEngine".to_string(),
                    Value::Bool(cfg.cluster.training.container_engine),
                );
                ct_obj.insert(
                    "trainerBackend".to_string(),
                    Value::String(
                        crate::cluster::container_train::normalize_trainer_backend(
                            &cfg.cluster.training.trainer_backend,
                        ),
                    ),
                );
                ct_obj.insert(
                    "syncEverySteps".to_string(),
                    Value::from(cfg.cluster.training.sync_every_steps),
                );
                ct_obj.insert(
                    "outerLr".to_string(),
                    Value::from(cfg.cluster.training.outer_lr),
                );
                ct_obj.insert(
                    "outerMomentum".to_string(),
                    Value::from(cfg.cluster.training.outer_momentum),
                );
                ct_obj.insert(
                    "includeContributingHost".to_string(),
                    Value::Bool(cfg.cluster.training.include_contributing_host),
                );
                ct_obj.insert(
                    "continuous".to_string(),
                    Value::Bool(cfg.cluster.training.continuous),
                );
                ct_obj.insert(
                    "stepsPerRound".to_string(),
                    Value::from(cfg.cluster.training.steps_per_round),
                );
                ct_obj.insert(
                    "maxRounds".to_string(),
                    Value::from(cfg.cluster.training.max_rounds),
                );
                ct_obj.insert(
                    "maxConsecutiveRestarts".to_string(),
                    Value::from(cfg.cluster.training.max_consecutive_restarts),
                );
                ct_obj.insert(
                    "restartBackoffBaseMs".to_string(),
                    Value::from(cfg.cluster.training.restart_backoff_base_ms),
                );
                ct_obj.insert(
                    "restartBackoffMaxMs".to_string(),
                    Value::from(cfg.cluster.training.restart_backoff_max_ms),
                );
                ct_obj.insert(
                    "rollbackEvalTolerance".to_string(),
                    Value::from(cfg.cluster.training.rollback_eval_tolerance),
                );
                obj.insert("clusterTraining".to_string(), Value::Object(ct_obj));
                obj.insert("clusterNodeMode".to_string(), Value::String(node_mode_str));
                obj.insert(
                    "clusterNetworkLinkMode".to_string(),
                    Value::String(net_mode_str),
                );
                obj.insert(
                    "contributeHostHardware".to_string(),
                    Value::Bool(cfg.cluster.contribute_host_hardware),
                );
                persist_compat_json(&tr_path, &Value::Object(obj));
            }
        }
    }

    fn sanitize(mut cfg: OfloConfig, prev: Option<&OfloConfig>) -> OfloConfig {
        cfg.slots.manual_count = cfg.slots.manual_count.clamp(1, 8);
        cfg.slots.resolved_count = cfg.slots.resolved_count.clamp(1, 8);
        cfg.routing.max_local_retries = cfg.routing.max_local_retries.clamp(1, 5);
        cfg.routing.safe_kv_percent = if cfg.routing.safe_kv_percent == 0 {
            80
        } else {
            cfg.routing.safe_kv_percent.clamp(50, 95)
        };
        cfg.routing.net_token_margin = cfg.routing.net_token_margin.min(2000);

        // Synchronize canonical 5-role `connectivity_role` <-> legacy `{ role, cluster.is_coordinator, cluster.node_mode }`.
        let legacy_changed = prev.is_some_and(|p| {
            cfg.role != p.role
                || cfg.cluster.is_coordinator != p.cluster.is_coordinator
                || cfg.cluster.node_mode != p.cluster.node_mode
        });
        let canonical_explicit = match (cfg.connectivity_role, prev) {
            (Some(cr), Some(p)) => p.connectivity_role != Some(cr),
            (Some(cr), None) => {
                let legacy_derived = crate::models::ConnectivityRole::from_legacy(
                    cfg.role,
                    cfg.cluster.is_coordinator,
                    cfg.cluster.effective_node_mode(),
                );
                cr != legacy_derived
            }
            (None, _) => false,
        };
        if canonical_explicit {
            if let Some(cr) = cfg.connectivity_role {
                cfg.set_connectivity_role(cr);
            }
        } else if legacy_changed || cfg.connectivity_role.is_none() {
            // Keep ClusterConfig.node_mode <-> is_coordinator synchronized before deriving canonical role.
            if let Some(p) = prev {
                if cfg.cluster.node_mode != p.cluster.node_mode {
                    cfg.cluster.is_coordinator = cfg.cluster.node_mode.is_server();
                } else if cfg.cluster.is_coordinator != p.cluster.is_coordinator {
                    cfg.cluster.node_mode = if cfg.cluster.is_coordinator {
                        ClusterMachineRole::Server
                    } else {
                        ClusterMachineRole::Host
                    };
                }
            }
            let derived = crate::models::ConnectivityRole::from_legacy(
                cfg.role,
                cfg.cluster.is_coordinator,
                cfg.cluster.effective_node_mode(),
            );
            cfg.connectivity_role = Some(derived);
        }

        // Clear stale cluster.enabled whenever role != Cluster so cluster state never leaks onto
        // Standalone, Host, or Client roles.
        if cfg.role != OfloRole::Cluster {
            cfg.cluster.enabled = false;
        }

        // Keep ClusterConfig.node_mode <-> is_coordinator strictly synchronized
        if let Some(p) = prev {
            if cfg.cluster.node_mode != p.cluster.node_mode {
                cfg.cluster.is_coordinator = cfg.cluster.node_mode.is_server();
            } else if cfg.cluster.is_coordinator != p.cluster.is_coordinator {
                cfg.cluster.node_mode = if cfg.cluster.is_coordinator {
                    ClusterMachineRole::Server
                } else {
                    ClusterMachineRole::Host
                };
            } else if cfg.cluster.node_mode == ClusterMachineRole::Host
                && cfg.cluster.is_coordinator
            {
                cfg.cluster.is_coordinator = false;
            } else if cfg.cluster.node_mode == ClusterMachineRole::Server
                && !cfg.cluster.is_coordinator
            {
                cfg.cluster.node_mode = ClusterMachineRole::Host;
            }
        } else if cfg.cluster.node_mode == ClusterMachineRole::Host && cfg.cluster.is_coordinator {
            cfg.cluster.is_coordinator = false;
        } else if cfg.cluster.node_mode == ClusterMachineRole::Server && !cfg.cluster.is_coordinator
        {
            cfg.cluster.node_mode = ClusterMachineRole::Host;
        }

        // Ensure canonical `connectivity_role` matches final sanitized legacy state.
        cfg.connectivity_role = Some(crate::models::ConnectivityRole::from_legacy(
            cfg.role,
            cfg.cluster.is_coordinator,
            cfg.cluster.effective_node_mode(),
        ));

        // Clean and deduplicate configured GGUF model_dirs (no hardcoded legacy paths).
        let mut clean_dirs = Vec::new();
        for d in &cfg.model_dirs {
            let trimmed = d.trim();
            if !trimmed.is_empty()
                && !clean_dirs
                    .iter()
                    .any(|x: &String| x.eq_ignore_ascii_case(trimmed))
            {
                clean_dirs.push(trimmed.to_string());
            }
        }
        cfg.model_dirs = clean_dirs;

        // Keep top-level network_link_mode <-> cluster.network_link_mode <-> cluster.transport_mode
        // strictly synchronized using `prev` change detection so Host, Client, and Cluster roles
        // never split-brain or overwrite an intentional mode switch.
        let top_link_changed = prev
            .map(|p| cfg.network_link_mode != p.network_link_mode)
            .unwrap_or(cfg.network_link_mode != ClusterNetworkLinkMode::Lan);
        let cluster_link_changed = prev
            .map(|p| cfg.cluster.network_link_mode != p.cluster.network_link_mode)
            .unwrap_or(cfg.cluster.network_link_mode != ClusterNetworkLinkMode::Lan);
        let transport_changed = prev
            .map(|p| cfg.cluster.transport_mode != p.cluster.transport_mode)
            .unwrap_or(cfg.cluster.transport_mode != ClusterTransportMode::Auto);

        let role_changed = prev.map(|p| cfg.role != p.role).unwrap_or(false);
        if cfg.role != OfloRole::Cluster
            && (top_link_changed
                || (role_changed && cfg.cluster.transport_mode == ClusterTransportMode::Auto)
                || (!transport_changed && cfg.cluster.transport_mode == ClusterTransportMode::Auto))
        {
            cfg.cluster.set_network_link_mode(cfg.network_link_mode);
        } else if transport_changed {
            let link = ClusterNetworkLinkMode::from_transport_mode(cfg.cluster.transport_mode);
            cfg.cluster.network_link_mode = link;
            cfg.network_link_mode = link;
        } else if cluster_link_changed {
            cfg.cluster.transport_mode = cfg
                .cluster
                .network_link_mode
                .to_transport_mode(cfg.cluster.transport_mode);
            cfg.network_link_mode = cfg.cluster.network_link_mode;
        } else if top_link_changed {
            cfg.cluster.set_network_link_mode(cfg.network_link_mode);
        } else {
            let expected_link =
                ClusterNetworkLinkMode::from_transport_mode(cfg.cluster.transport_mode);
            if cfg.cluster.network_link_mode != expected_link {
                cfg.cluster.transport_mode = cfg
                    .cluster
                    .network_link_mode
                    .to_transport_mode(cfg.cluster.transport_mode);
            }
            cfg.network_link_mode = cfg.cluster.network_link_mode;
        }

        // Sanitize ClusterTrainingConfig numeric bounds & trainer_backend
        cfg.cluster.training.trainer_backend =
            crate::cluster::container_train::normalize_trainer_backend(
                &cfg.cluster.training.trainer_backend,
            );
        if cfg.cluster.training.sync_every_steps == 0 {
            cfg.cluster.training.sync_every_steps = 8;
        } else {
            cfg.cluster.training.sync_every_steps =
                cfg.cluster.training.sync_every_steps.clamp(1, 512);
        }
        if !cfg.cluster.training.outer_lr.is_finite() || cfg.cluster.training.outer_lr <= 0.0 {
            cfg.cluster.training.outer_lr = 0.7;
        } else {
            cfg.cluster.training.outer_lr = cfg.cluster.training.outer_lr.clamp(0.01, 2.0);
        }
        if !cfg.cluster.training.outer_momentum.is_finite()
            || cfg.cluster.training.outer_momentum < 0.0
        {
            cfg.cluster.training.outer_momentum = 0.9;
        } else {
            cfg.cluster.training.outer_momentum =
                cfg.cluster.training.outer_momentum.clamp(0.0, 0.999);
        }
        if cfg.cluster.training.steps_per_round == 0 {
            cfg.cluster.training.steps_per_round = 20;
        } else {
            cfg.cluster.training.steps_per_round =
                cfg.cluster.training.steps_per_round.clamp(1, 100_000);
        }
        if cfg.cluster.training.max_consecutive_restarts == 0 {
            cfg.cluster.training.max_consecutive_restarts = 5;
        } else {
            cfg.cluster.training.max_consecutive_restarts =
                cfg.cluster.training.max_consecutive_restarts.clamp(1, 100);
        }
        if cfg.cluster.training.restart_backoff_base_ms == 0 {
            cfg.cluster.training.restart_backoff_base_ms = 2000;
        } else {
            cfg.cluster.training.restart_backoff_base_ms =
                cfg.cluster.training.restart_backoff_base_ms.clamp(50, 300_000);
        }
        if cfg.cluster.training.restart_backoff_max_ms == 0 {
            cfg.cluster.training.restart_backoff_max_ms = 30_000;
        }
        let base_ms = cfg.cluster.training.restart_backoff_base_ms;
        cfg.cluster.training.restart_backoff_max_ms = cfg
            .cluster
            .training
            .restart_backoff_max_ms
            .max(base_ms)
            .clamp(base_ms, 600_000);
        if !cfg.cluster.training.rollback_eval_tolerance.is_finite()
            || cfg.cluster.training.rollback_eval_tolerance < 0.0
        {
            cfg.cluster.training.rollback_eval_tolerance = 0.05;
        } else {
            cfg.cluster.training.rollback_eval_tolerance =
                cfg.cluster.training.rollback_eval_tolerance.clamp(0.0, 2.0);
        }

        let allow_cluster_ll = allows_wired_link_local(&cfg);
        let is_valid_host_ip = |ip: &str| {
            if allow_cluster_ll {
                lan_policy::validate_cluster_peer_ip(ip, true).is_ok()
            } else {
                lan_policy::validate_manual_lan_ip(ip).is_ok()
            }
        };

        if let Some(ref lh) = cfg.lan_host {
            if !is_valid_host_ip(&lh.ip) {
                cfg.lan_host = None;
            }
        }
        if let Some(ref lkh) = cfg.last_known_lan_host {
            // Preserve direct-Ethernet 169.254/16 reconnect history across temporary Wi-Fi switches.
            if lan_policy::validate_cluster_peer_ip(&lkh.ip, true).is_err() {
                cfg.last_known_lan_host = None;
            }
        }

        // Preserve last_known_lan_host whenever lan_host is valid or transitions to None
        if let Some(ref valid_host) = cfg.lan_host {
            cfg.last_known_lan_host = Some(valid_host.clone());
        } else if cfg.last_known_lan_host.is_none() {
            if let Some(p) = prev {
                cfg.last_known_lan_host = p
                    .lan_host
                    .clone()
                    .or_else(|| p.last_known_lan_host.clone())
                    .filter(|h| is_valid_host_ip(&h.ip));
            }
        }

        // Deduplicate, normalize, and sort opted_out_harnesses & connected_harnesses
        let mut opted_out = Vec::new();
        for h in &cfg.opted_out_harnesses {
            let norm = h.trim().to_ascii_lowercase();
            if !norm.is_empty() && !opted_out.contains(&norm) {
                opted_out.push(norm);
            }
        }
        opted_out.sort();

        let mut deduped = Vec::new();
        for h in &cfg.connected_harnesses {
            let norm = h.trim().to_ascii_lowercase();
            if !norm.is_empty() && !opted_out.contains(&norm) && !deduped.contains(&norm) {
                deduped.push(norm);
            }
        }
        deduped.sort();
        cfg.opted_out_harnesses = opted_out;
        cfg.connected_harnesses = deduped;
        cfg.server_mode.level = crate::models::ServerModeConfig::normalize_level(&cfg.server_mode.level);

        // Sanitize ClusterConfig ports, TTL, k override, drive policy, and peer IPs
        if cfg.cluster.coordinator_port == 0 {
            cfg.cluster.coordinator_port = DEFAULT_CLUSTER_DAEMON_PORT;
        }
        if cfg.cluster.rpc_guard_port == 0 {
            cfg.cluster.rpc_guard_port = DEFAULT_RPC_GUARD_PORT;
        }
        if cfg.cluster.rpc_backend_port == 0 {
            cfg.cluster.rpc_backend_port = DEFAULT_RPC_BACKEND_PORT;
        }
        if cfg.cluster.helper_draft_port == 0 {
            cfg.cluster.helper_draft_port = DEFAULT_HELPER_DRAFT_PORT;
        }
        if cfg.cluster.verifyd_port == 0 {
            cfg.cluster.verifyd_port = DEFAULT_VERIFYD_PORT;
        }
        if cfg.cluster.lease_ttl_ms == 0 {
            cfg.cluster.lease_ttl_ms = DEFAULT_CLUSTER_LEASE_TTL_MS;
        } else {
            cfg.cluster.lease_ttl_ms = cfg.cluster.lease_ttl_ms.clamp(3_000, 120_000);
        }
        if let Some(k) = cfg.cluster.manual_k_override {
            cfg.cluster.manual_k_override = Some(k.clamp(1, 32));
        }
        if let FastestDrivePolicy::Manual { ref drive_root } = cfg.cluster.fastest_drive_policy {
            if drive_root.trim().is_empty() {
                cfg.cluster.fastest_drive_policy = FastestDrivePolicy::Auto;
            }
        }
        if let Some(ref nic) = cfg.cluster.preferred_nic_name {
            if nic.trim().is_empty() {
                cfg.cluster.preferred_nic_name = None;
            }
        }

        let allow_wired_link_local = cfg.cluster.transport_mode.allows_wired_link_local()
            || matches!(cfg.cluster.transport_mode, ClusterTransportMode::EthernetDirect);

        let mut clean_peer_ips = Vec::new();
        for raw_ip in &cfg.cluster.manual_peer_ips {
            if let Ok(valid) = lan_policy::validate_cluster_peer_ip(raw_ip, allow_wired_link_local)
            {
                if !clean_peer_ips.contains(&valid) {
                    clean_peer_ips.push(valid);
                }
            }
        }
        // Preserve insertion priority order (index 0 = most recently paired / joined Coordinator IP).
        cfg.cluster.manual_peer_ips = clean_peer_ips;

        let mut clean_overrides = Vec::new();
        for mut ov in std::mem::take(&mut cfg.cluster.peer_overrides) {
            ov.node_id = ov.node_id.trim().to_string();
            if !ov.lan_ip.trim().is_empty() {
                match lan_policy::validate_cluster_peer_ip(&ov.lan_ip, allow_wired_link_local) {
                    Ok(valid) => ov.lan_ip = valid,
                    Err(_) => continue,
                }
            }
            if let Some(ref role) = ov.preferred_role {
                let norm = role.trim().to_ascii_lowercase();
                ov.preferred_role = match norm.as_str() {
                    "auto" | "backbone" | "helper" | "disabled" => Some(norm),
                    _ => None,
                };
            }
            if !ov.node_id.is_empty() || !ov.lan_ip.is_empty() {
                clean_overrides.push(ov);
            }
        }
        cfg.cluster.peer_overrides = clean_overrides;

        cfg
    }
}

/// Returns `true` when this PC is the Main Cluster Server (`role == Cluster && node_mode == Server`).
pub fn is_cluster_server(cfg: &OfloConfig) -> bool {
    cfg.role == OfloRole::Cluster && cfg.cluster.effective_node_mode().is_server()
}

/// Returns `true` when this PC is a Cluster Consumer Host (`role == Cluster && node_mode == Host`).
pub fn is_cluster_consumer_host(cfg: &OfloConfig) -> bool {
    cfg.role == OfloRole::Cluster && !cfg.cluster.effective_node_mode().is_server()
}

/// Returns `true` when engine/model operations delegate to a remote Server PC (`Client` or `Cluster Host`).
pub fn uses_remote_server_engine(cfg: &OfloConfig) -> bool {
    cfg.role == OfloRole::Client || is_cluster_consumer_host(cfg)
}

/// Returns true when the current Oflo role + link configuration permits physical wired
/// Ethernet-to-Ethernet RFC 3927 link-local (`169.254.0.0/16`) peer addresses.
pub fn allows_wired_link_local(cfg: &OfloConfig) -> bool {
    match cfg.role {
        OfloRole::Cluster | OfloRole::Host | OfloRole::Client => {
            cfg.cluster.transport_mode.allows_wired_link_local()
                || cfg.network_link_mode == ClusterNetworkLinkMode::Ethernet
        }
        OfloRole::Standalone => false,
    }
}

/// Bug 2 fix: Determines whether engine/model operations execute locally, remotely on a paired Host,
/// or are gated because the machine is an unpaired Client or unpaired Cluster Host PC.
pub fn resolve_engine_target_mode(cfg: &OfloConfig) -> EngineTargetMode {
    match cfg.role {
        OfloRole::Standalone | OfloRole::Host => EngineTargetMode::Local,
        OfloRole::Cluster => {
            if cfg.cluster.effective_node_mode().is_server() {
                EngineTargetMode::Local
            } else if let Some(lh) = &cfg.lan_host {
                let allow_ll = allows_wired_link_local(cfg);
                if lan_policy::validate_cluster_peer_ip(&lh.ip, allow_ll).is_ok() {
                    EngineTargetMode::RemotePaired
                } else {
                    EngineTargetMode::ClientUnpaired
                }
            } else {
                EngineTargetMode::ClientUnpaired
            }
        }
        OfloRole::Client => match &cfg.lan_host {
            Some(lh) => {
                let allow_ll = allows_wired_link_local(cfg);
                let ok = if allow_ll {
                    lan_policy::validate_cluster_peer_ip(&lh.ip, true).is_ok()
                } else {
                    lan_policy::validate_manual_lan_ip(&lh.ip).is_ok()
                };
                if ok {
                    EngineTargetMode::RemotePaired
                } else {
                    EngineTargetMode::ClientUnpaired
                }
            }
            None => EngineTargetMode::ClientUnpaired,
        },
    }
}

/// Client-safe remote Host config merge: updates Host/Server-authoritative fields (`active_model`,
/// `slots`, `training`, `routing`, `config_version`) WITHOUT clobbering Client-local or Cluster-Host-local
/// `role`, `lan_host`, `last_known_lan_host`, `connected_harnesses`, `opted_out_harnesses`,
/// `machine_name`, or Cluster Host's local `cluster` settings (`node_mode`, `is_coordinator`,
/// `contribute_host_hardware`, `network_link_mode`, `transport_mode`)!
pub fn merge_remote_host_config(local: &OfloConfig, remote: &OfloConfig) -> OfloConfig {
    let mut merged = local.clone();
    merged.active_model = remote.active_model.clone();
    merged.slots = remote.slots.clone();
    merged.training = remote.training.clone();
    merged.cluster.training = remote.cluster.training.clone();
    merged.routing = remote.routing.clone();
    merged.config_version = local.config_version.max(remote.config_version);
    merged.connected_harnesses = local.connected_harnesses.clone();
    merged.opted_out_harnesses = local.opted_out_harnesses.clone();
    if is_cluster_consumer_host(local) || local.role == OfloRole::Client {
        merged.role = local.role;
        merged.lan_host = local.lan_host.clone();
        merged.last_known_lan_host = local.last_known_lan_host.clone();
        merged.network_link_mode = local.network_link_mode;
        merged.cluster.node_mode = local.cluster.node_mode;
        merged.cluster.is_coordinator = local.cluster.is_coordinator;
        merged.cluster.contribute_host_hardware = local.cluster.contribute_host_hardware;
        merged.cluster.network_link_mode = local.cluster.network_link_mode;
        merged.cluster.transport_mode = local.cluster.transport_mode;
        merged.cluster.manual_peer_ips = local.cluster.manual_peer_ips.clone();
        merged.cluster.peer_overrides = local.cluster.peer_overrides.clone();
    }
    merged
}

/// Computes a deterministic canonical SHA-256 hex digest of `OfloConfig` stripping volatile
/// metadata fields (`configVersion`, `updatedUtc`, `evaluatedUtc`) recursively so identical saves
/// never increment `config_version`.
pub fn compute_semantic_hash(cfg: &OfloConfig) -> String {
    let mut val = serde_json::to_value(cfg).unwrap_or(Value::Null);
    strip_volatile_fields(&mut val);
    canonicalize_json_in_place(&mut val);
    let bytes = serde_json::to_vec(&val).unwrap_or_default();
    let digest = Sha256::digest(&bytes);
    hex::encode(digest)
}

fn strip_volatile_fields(v: &mut Value) {
    match v {
        Value::Object(map) => {
            map.remove("configVersion");
            map.remove("updatedUtc");
            map.remove("evaluatedUtc");
            for key in ["connectedHarnesses", "optedOutHarnesses"] {
                if let Some(Value::Array(arr)) = map.get_mut(key) {
                    let mut items: Vec<String> = arr
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| s.trim().to_ascii_lowercase()))
                        .filter(|s| !s.is_empty())
                        .collect();
                    items.sort();
                    items.dedup();
                    *arr = items.into_iter().map(Value::String).collect();
                }
            }
            for val in map.values_mut() {
                strip_volatile_fields(val);
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                strip_volatile_fields(item);
            }
        }
        _ => {}
    }
}

fn canonicalize_json_in_place(v: &mut Value) {
    match v {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = std::mem::take(map).into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            for (k, mut val) in entries {
                canonicalize_json_in_place(&mut val);
                map.insert(k, val);
            }
        }
        Value::Array(arr) => {
            for item in arr.iter_mut() {
                canonicalize_json_in_place(item);
            }
        }
        _ => {}
    }
}

fn json_array_has_valid_lan_ip(val: Option<&Value>, allow_wired_link_local: bool) -> bool {
    let Some(Value::Array(arr)) = val else {
        return false;
    };
    arr.iter().any(|item| {
        item.as_str()
            .and_then(|s| s.trim().parse::<std::net::IpAddr>().ok())
            .map(|ip| {
                let norm = lan_policy::normalize_ip(ip);
                !lan_policy::is_tailscale_cgnat(norm)
                    && (lan_policy::is_rfc1918_lan(norm)
                        || (allow_wired_link_local && lan_policy::is_rfc3927_link_local(norm)))
            })
            .unwrap_or(false)
    })
}

fn log_compat_error(path: &Path, err: impl std::fmt::Display) {
    eprintln!(
        "[oflo-config] compatibility projection failed for {}: {err}",
        path.display()
    );
}

fn persist_compat_json(path: &Path, val: &Value) {
    if let Err(err) = write_json_atomic(path, val) {
        log_compat_error(path, err);
    }
}

fn read_json_object_or_new(path: &Path) -> io::Result<Map<String, Value>> {
    if !path.exists() {
        return Ok(Map::new());
    }
    let raw = fs::read_to_string(path)?;
    let clean = raw.trim_start_matches('\u{feff}');
    if clean.trim().is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_str::<Value>(clean) {
        Ok(Value::Object(map)) => Ok(map),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a JSON object", path.display()),
        )),
        Err(err) => Err(io::Error::new(io::ErrorKind::InvalidData, err.to_string())),
    }
}

fn write_json_atomic(path: &Path, val: &Value) -> io::Result<()> {
    let s = serde_json::to_string_pretty(val)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    write_atomic(path, &(s + "\n"))
}

/// Parses `oflo-config.json` bytes with UTF-8 BOM stripping.
/// Falls back to field-by-field recovery when the root JSON is a valid object so a single
/// incompatible or malformed optional sub-field never quarantines the file or resets `role`/`lanHost`.
pub fn parse_oflo_config_tolerant(raw_bytes: &[u8]) -> Option<OfloConfig> {
    let text = std::str::from_utf8(raw_bytes).ok()?;
    let clean = resilience::strip_utf8_bom(text);
    if clean.trim().is_empty() {
        return None;
    }
    if let Ok(strict) = serde_json::from_str::<OfloConfig>(clean) {
        return Some(strict);
    }

    let Value::Object(map) = serde_json::from_str::<Value>(clean).ok()? else {
        return None;
    };

    let mut cfg = OfloConfig::default();
    if let Some(v) = map.get("schemaVersion").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.schema_version = v;
    }
    if let Some(v) = map.get("configVersion").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.config_version = v;
    }
    if let Some(v) = map.get("role") {
        if let Ok(parsed) = serde_json::from_value(v.clone()) {
            cfg.role = parsed;
        } else if let Some(s) = v.as_str() {
            cfg.role = match s.trim().to_ascii_lowercase().as_str() {
                "host" | "lanhost" => OfloRole::Host,
                "client" | "lanclient" => OfloRole::Client,
                "cluster" | "clusterserver" | "clusterworker" => OfloRole::Cluster,
                _ => OfloRole::Standalone,
            };
        }
    }
    if let Some(v) = map.get("connectivityRole") {
        if let Ok(parsed) = serde_json::from_value::<crate::models::ConnectivityRole>(v.clone()) {
            cfg.connectivity_role = Some(parsed);
        } else if let Some(parsed) = v
            .as_str()
            .and_then(crate::models::ConnectivityRole::parse_loose)
        {
            cfg.connectivity_role = Some(parsed);
        }
    }
    if let Some(v) = map.get("networkLinkMode").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.network_link_mode = v;
    }
    if let Some(v) = map.get("machineName").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.machine_name = v;
    }
    if let Some(v) = map.get("lanHost") {
        if let Ok(parsed) = serde_json::from_value(v.clone()) {
            cfg.lan_host = parsed;
        }
    }
    if let Some(v) = map.get("lastKnownLanHost") {
        if let Ok(parsed) = serde_json::from_value(v.clone()) {
            cfg.last_known_lan_host = parsed;
        }
    }
    if let Some(v) = map.get("connectedHarnesses").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.connected_harnesses = v;
    }
    if let Some(v) = map.get("optedOutHarnesses").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.opted_out_harnesses = v;
    }
    if let Some(v) = map.get("serverMode").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.server_mode = v;
    }
    if let Some(v) = map.get("activeModel").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.active_model = v;
    }
    if let Some(v) = map.get("slots").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.slots = v;
    }
    if let Some(v) = map.get("training").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.training = v;
    }
    if let Some(v) = map.get("routing").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.routing = v;
    }
    if let Some(v) = map.get("strataMode").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.strata_mode = v;
    }
    if let Some(v) = map.get("cluster").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.cluster = v;
    }
    if let Some(v) = map.get("modelDirs") {
        match v {
            Value::Array(arr) => {
                cfg.model_dirs = arr
                    .iter()
                    .filter_map(|item| item.as_str().map(|s| s.trim().to_string()))
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            Value::String(s) if !s.trim().is_empty() => {
                cfg.model_dirs = vec![s.trim().to_string()];
            }
            _ => {}
        }
    }
    if let Some(v) = map.get("ollamaModelsDir").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.ollama_models_dir = v;
    }
    if let Some(v) = map.get("trainingDir").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.training_dir = v;
    }
    if let Some(v) = map.get("updatedUtc").and_then(|v| serde_json::from_value(v.clone()).ok()) {
        cfg.updated_utc = v;
    }

    Some(cfg)
}

pub(crate) fn write_atomic(path: &Path, content: &str) -> io::Result<()> {
    resilience::write_atomic_str_safe(path, content)
}

/// Public atomic file writer wrapping `resilience::write_atomic_str_safe` with stringified errors
/// for cross-crate callers.
pub fn write_atomic_file(path: &Path, contents: &str) -> Result<(), String> {
    resilience::write_atomic_str_safe(path, contents).map_err(|e| e.to_string())
}

/// Windows-safe cross-process advisory lockfile guard delegating to
/// [`crate::resilience::with_file_lock`] (PID-liveness-verified stale lock reaping).
pub fn with_file_lock<T>(lock_path: &Path, f: impl FnOnce() -> T) -> T {
    resilience::with_file_lock(lock_path, f)
}

fn dedup_paths(paths: impl IntoIterator<Item = PathBuf>) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for p in paths {
        let lower = p.to_string_lossy().to_ascii_lowercase();
        if !out
            .iter()
            .any(|e: &PathBuf| e.to_string_lossy().to_ascii_lowercase() == lower)
        {
            out.push(p);
        }
    }
    out
}

/// Helper to create a validated `LanHostBinding` (strictly RFC1918 + loopback).
pub fn build_lan_host_binding(
    ip: &str,
    host_name: &str,
    router_port: u16,
    monitor_port: u16,
) -> Result<LanHostBinding, String> {
    build_lan_host_binding_with_policy(ip, host_name, router_port, monitor_port, false)
}

/// Helper to create a validated `LanHostBinding` with explicit direct-Ethernet (`169.254.0.0/16`)
/// policy while always rejecting Tailscale `100.64.0.0/10` and public IPs.
pub fn build_lan_host_binding_with_policy(
    ip: &str,
    host_name: &str,
    router_port: u16,
    monitor_port: u16,
    allow_wired_link_local: bool,
) -> Result<LanHostBinding, String> {
    let norm = lan_policy::validate_cluster_peer_ip(ip, allow_wired_link_local)?;
    Ok(LanHostBinding {
        ip: norm.clone(),
        host_name: if host_name.trim().is_empty() {
            norm
        } else {
            host_name.trim().to_string()
        },
        router_port: if router_port > 0 { router_port } else { 11434 },
        monitor_port: if monitor_port > 0 {
            monitor_port
        } else {
            11435
        },
        paired_at_utc: Utc::now(),
    })
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod cluster_config_tests {
    use super::*;
    use crate::cluster::models::{ClusterPeerOverride, ClusterTransportMode, FastestDrivePolicy};
    use tempfile::TempDir;

    #[test]
    fn config_sanitizes_cluster_peer_ips_ttl_and_legacy_deserialization() {
        // Backward-compatible legacy JSON without "cluster" field loads cleanly with Auto defaults
        let legacy_json = r#"{ "schemaVersion": 2, "role": "Standalone", "machineName": "OLD-PC" }"#;
        let legacy: OfloConfig = serde_json::from_str(legacy_json).unwrap();
        assert!(!legacy.cluster.enabled);
        assert_eq!(legacy.cluster.transport_mode, ClusterTransportMode::Auto);
        assert_eq!(legacy.cluster.fastest_drive_policy, FastestDrivePolicy::Auto);

        let tmp = TempDir::new().unwrap();
        let store = OfloConfigStore::new(tmp.path().join("state"), None);
        let mut cfg = OfloConfig::default();
        cfg.role = OfloRole::Cluster;
        cfg.cluster.enabled = true;
        cfg.cluster.transport_mode = ClusterTransportMode::EthernetDirect;
        cfg.cluster.lease_ttl_ms = 500; // below min 3000 -> clamped
        cfg.cluster.manual_k_override = Some(99); // above 32 -> clamped
        cfg.cluster.manual_peer_ips = vec![
            "192.168.1.20".into(),
            "169.254.10.2".into(),
            "100.64.0.5".into(), // Tailscale -> stripped
            "8.8.8.8".into(),    // Public -> stripped
            "not-an-ip".into(),  // Invalid -> stripped
        ];
        cfg.cluster.peer_overrides = vec![
            ClusterPeerOverride {
                node_id: "peer-1".into(),
                lan_ip: "192.168.1.20".into(),
                preferred_role: Some("BACKBONE".into()),
                manual_wifi_override: false,
                contribute_host_hardware: None,
            },
            ClusterPeerOverride {
                node_id: "bad-ts".into(),
                lan_ip: "100.64.1.2".into(),
                preferred_role: Some("backbone".into()),
                manual_wifi_override: true,
                contribute_host_hardware: None,
            },
        ];

        let saved = store.save(cfg, false).unwrap();
        assert_eq!(saved.config.role, OfloRole::Cluster);
        assert_eq!(saved.config.cluster.lease_ttl_ms, 3_000);
        assert_eq!(saved.config.cluster.manual_k_override, Some(32));
        // Preserves insertion priority order (index 0 = most recently joined Coordinator IP).
        assert_eq!(
            saved.config.cluster.manual_peer_ips,
            vec!["192.168.1.20".to_string(), "169.254.10.2".to_string()]
        );
        assert_eq!(saved.config.cluster.peer_overrides.len(), 1);
        assert_eq!(
            saved.config.cluster.peer_overrides[0].preferred_role.as_deref(),
            Some("backbone")
        );
        assert_eq!(
            resolve_engine_target_mode(&saved.config),
            EngineTargetMode::Local
        );

        // Switching to EthernetSwitch preserves wired 169.254.x.x alongside RFC1918;
        // switching to WifiLan strictly strips 169.254.x.x wired link-local peer IPs.
        let mut sw = saved.config.clone();
        sw.cluster.transport_mode = ClusterTransportMode::EthernetSwitch;
        let saved_sw = store.save(sw, false).unwrap();
        assert_eq!(
            saved_sw.config.cluster.manual_peer_ips,
            vec!["192.168.1.20".to_string(), "169.254.10.2".to_string()]
        );

        let mut wifi = saved_sw.config.clone();
        wifi.cluster.transport_mode = ClusterTransportMode::WifiLan;
        let saved2 = store.save(wifi, false).unwrap();
        assert_eq!(
            saved2.config.cluster.manual_peer_ips,
            vec!["192.168.1.20".to_string()]
        );
    }

    #[test]
    fn config_preserves_direct_ethernet_169254_lan_host_for_cluster_and_blocks_tailscale() {
        let tmp = TempDir::new().unwrap();
        let store = OfloConfigStore::new(tmp.path().join("state"), None);

        // Cluster mode + EthernetDirect preserves 169.254.x.x lan_host & last_known_lan_host
        let mut cfg = OfloConfig::default();
        cfg.role = OfloRole::Cluster;
        cfg.cluster.enabled = true;
        cfg.cluster.is_coordinator = false;
        cfg.cluster.transport_mode = ClusterTransportMode::EthernetDirect;
        cfg.lan_host = Some(LanHostBinding {
            ip: "169.254.42.10".into(),
            host_name: "DIRECT-COORD".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        let saved = store.save(cfg, false).unwrap();
        assert_eq!(
            saved.config.lan_host.as_ref().map(|h| h.ip.as_str()),
            Some("169.254.42.10")
        );
        assert_eq!(
            saved.config.last_known_lan_host.as_ref().map(|h| h.ip.as_str()),
            Some("169.254.42.10")
        );

        // Tailscale 100.64.x.x and public 8.8.8.8 are STILL stripped even in Cluster EthernetDirect!
        let mut bad_ts = saved.config.clone();
        bad_ts.lan_host = Some(LanHostBinding {
            ip: "100.64.1.5".into(),
            host_name: "TS".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        bad_ts.last_known_lan_host = Some(LanHostBinding {
            ip: "8.8.8.8".into(),
            host_name: "PUB".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        let saved_bad = store.save(bad_ts, false).unwrap();
        assert!(saved_bad.config.lan_host.is_none());

        // Wi-Fi-only Client role strictly rejects wired 169.254.x.x link-local
        let mut client_ll = OfloConfig::default();
        client_ll.role = OfloRole::Client;
        client_ll.network_link_mode = ClusterNetworkLinkMode::Wifi;
        client_ll.lan_host = Some(LanHostBinding {
            ip: "169.254.42.10".into(),
            host_name: "LL".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        let saved_client = store.save(client_ll, false).unwrap();
        assert!(saved_client.config.lan_host.is_none());
    }

    #[test]
    fn config_syncs_cluster_machine_role_network_link_mode_and_training_bounds() {
        use crate::cluster::models::ClusterTrainSyncStrategy;

        let tmp = TempDir::new().unwrap();
        let store = OfloConfigStore::new(tmp.path().join("state"), Some(tmp.path().to_path_buf()));

        // 1. Setting node_mode = Host syncs is_coordinator = false; Ethernet syncs EthernetDirect
        let mut cfg = OfloConfig::default();
        cfg.role = OfloRole::Cluster;
        cfg.cluster.enabled = true;
        cfg.cluster.node_mode = ClusterMachineRole::Host;
        cfg.cluster.contribute_host_hardware = false;
        cfg.cluster.network_link_mode = ClusterNetworkLinkMode::Ethernet;
        cfg.cluster.training.enabled = true;
        cfg.cluster.training.sync_strategy = ClusterTrainSyncStrategy::SyncDdpGloo;
        cfg.cluster.training.sync_every_steps = 0; // reset to 8
        cfg.cluster.training.outer_lr = -1.0; // reset to 0.7
        cfg.cluster.training.outer_momentum = 2.0; // clamped to 0.999

        let s1 = store.save(cfg, false).unwrap();
        assert_eq!(s1.config.cluster.node_mode, ClusterMachineRole::Host);
        assert!(!s1.config.cluster.is_coordinator);
        assert!(!s1.config.cluster.contribute_host_hardware);
        assert_eq!(
            s1.config.cluster.network_link_mode,
            ClusterNetworkLinkMode::Ethernet
        );
        assert_eq!(
            s1.config.cluster.transport_mode,
            ClusterTransportMode::EthernetDirect
        );
        assert_eq!(s1.config.cluster.training.sync_every_steps, 8);
        assert!((s1.config.cluster.training.outer_lr - 0.7).abs() < 1e-6);
        assert!((s1.config.cluster.training.outer_momentum - 0.999).abs() < 1e-6);

        // 2. Flipping node_mode back to Server syncs is_coordinator = true; LAN syncs Auto
        let mut cfg2 = s1.config.clone();
        cfg2.cluster.node_mode = ClusterMachineRole::Server;
        cfg2.cluster.network_link_mode = ClusterNetworkLinkMode::Lan;
        let s2 = store.save(cfg2, false).unwrap();
        assert_eq!(s2.config.cluster.node_mode, ClusterMachineRole::Server);
        assert!(s2.config.cluster.is_coordinator);
        assert_eq!(s2.config.cluster.network_link_mode, ClusterNetworkLinkMode::Lan);
        assert_eq!(s2.config.cluster.transport_mode, ClusterTransportMode::Auto);

        // 3. Legacy JSON with only isCoordinator: false loads with node_mode = Host
        let legacy_host_json = r#"{"schemaVersion":2,"role":"Cluster","cluster":{"enabled":true,"isCoordinator":false,"transportMode":"ethernetSwitch"}}"#;
        let parsed: OfloConfig = serde_json::from_str(legacy_host_json).unwrap();
        let saved_legacy = store.save(parsed, false).unwrap();
        assert_eq!(saved_legacy.config.cluster.node_mode, ClusterMachineRole::Host);
        assert!(!saved_legacy.config.cluster.is_coordinator);
        assert_eq!(
            saved_legacy.config.cluster.network_link_mode,
            ClusterNetworkLinkMode::Ethernet
        );
        assert_eq!(
            saved_legacy.config.cluster.transport_mode,
            ClusterTransportMode::EthernetSwitch
        );

        // 4. Verify project_compat_files projects training/config.json for Cluster Host AND matches C# enabled gating
        let train_dir = tmp.path().join("training");
        fs::create_dir_all(&train_dir).unwrap();
        let tr_cfg_path = train_dir.join("config.json");
        fs::write(&tr_cfg_path, "{}\n").unwrap();

        let mut host_cfg = OfloConfig::default();
        host_cfg.role = OfloRole::Cluster;
        host_cfg.training_dir = train_dir.to_string_lossy().to_string();
        host_cfg.cluster.enabled = true;
        host_cfg.cluster.set_node_mode(ClusterMachineRole::Host);
        host_cfg.cluster.contribute_host_hardware = true;
        host_cfg.cluster.set_network_link_mode(ClusterNetworkLinkMode::Ethernet);
        host_cfg.cluster.training.enabled = true;
        host_cfg.cluster.training.sync_strategy = ClusterTrainSyncStrategy::DiLoCo;
        store.save(host_cfg, true).unwrap();

        let projected: Value =
            serde_json::from_str(&fs::read_to_string(&tr_cfg_path).unwrap()).unwrap();
        assert_eq!(projected["clusterTraining"]["enabled"], Value::Bool(true));
        assert_eq!(
            projected["clusterTraining"]["nodeMode"],
            Value::String("host".into())
        );
        assert_eq!(
            projected["clusterTraining"]["contributeHostHardware"],
            Value::Bool(true)
        );
        assert_eq!(
            projected["clusterTraining"]["networkLinkMode"],
            Value::String("ethernet".into())
        );
        assert_eq!(
            projected["clusterTraining"]["syncStrategy"],
            Value::String("diLoCo".into())
        );

        // Non-cluster Standalone with cluster.enabled == false must project clusterTraining.enabled == false
        let mut standalone_cfg = OfloConfig::default();
        standalone_cfg.role = OfloRole::Standalone;
        standalone_cfg.training_dir = train_dir.to_string_lossy().to_string();
        standalone_cfg.cluster.enabled = false;
        standalone_cfg.cluster.training.enabled = true;
        store.save(standalone_cfg, true).unwrap();

        let projected_sa: Value =
            serde_json::from_str(&fs::read_to_string(&tr_cfg_path).unwrap()).unwrap();
        assert_eq!(
            projected_sa["clusterTraining"]["enabled"],
            Value::Bool(false)
        );
    }

    #[test]
    fn resolve_engine_target_mode_cluster_host_never_returns_local_and_sanitize_clears_cluster_enabled()
    {
        let tmp = TempDir::new().unwrap();
        let store = OfloConfigStore::new(tmp.path().join("state"), None);

        // 1. Unpaired Cluster Host -> ClientUnpaired (NEVER Local!)
        let mut host_unpaired = OfloConfig::default();
        host_unpaired.role = OfloRole::Cluster;
        host_unpaired.cluster.enabled = true;
        host_unpaired.cluster.set_node_mode(ClusterMachineRole::Host);
        host_unpaired.lan_host = None;
        assert_eq!(
            resolve_engine_target_mode(&host_unpaired),
            EngineTargetMode::ClientUnpaired
        );

        // 2. Paired Cluster Host (RFC1918) -> RemotePaired
        let mut host_rfc1918 = host_unpaired.clone();
        host_rfc1918.lan_host = Some(LanHostBinding {
            ip: "192.168.1.10".into(),
            host_name: "SERVER-PC".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        assert_eq!(
            resolve_engine_target_mode(&host_rfc1918),
            EngineTargetMode::RemotePaired
        );

        // 3. Paired Cluster Host (Direct Ethernet 169.254.x.x) -> RemotePaired when allows_wired_link_local()
        let mut host_direct = host_unpaired.clone();
        host_direct.cluster.set_transport_mode(ClusterTransportMode::EthernetDirect);
        host_direct.lan_host = Some(LanHostBinding {
            ip: "169.254.42.10".into(),
            host_name: "SERVER-DIRECT".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        assert_eq!(
            resolve_engine_target_mode(&host_direct),
            EngineTargetMode::RemotePaired
        );

        // 169.254.x.x permitted in EthernetSwitch / MixedLan, strictly rejected in WifiLan -> ClientUnpaired
        let mut host_switch = host_direct.clone();
        host_switch.cluster.set_transport_mode(ClusterTransportMode::EthernetSwitch);
        assert_eq!(
            resolve_engine_target_mode(&host_switch),
            EngineTargetMode::RemotePaired
        );
        let mut host_wifi = host_direct.clone();
        host_wifi.cluster.set_transport_mode(ClusterTransportMode::WifiLan);
        assert_eq!(
            resolve_engine_target_mode(&host_wifi),
            EngineTargetMode::ClientUnpaired
        );

        // Tailscale IP on Cluster Host -> ClientUnpaired
        let mut host_ts = host_direct.clone();
        host_ts.lan_host = Some(LanHostBinding {
            ip: "100.64.0.1".into(),
            host_name: "TS".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        });
        assert_eq!(
            resolve_engine_target_mode(&host_ts),
            EngineTargetMode::ClientUnpaired
        );

        // 4. Cluster Server -> Local
        let mut server_cfg = host_unpaired.clone();
        server_cfg.cluster.set_node_mode(ClusterMachineRole::Server);
        assert_eq!(
            resolve_engine_target_mode(&server_cfg),
            EngineTargetMode::Local
        );

        // 5. sanitize clears cluster.enabled = false whenever role != Cluster
        for role in [OfloRole::Standalone, OfloRole::Host, OfloRole::Client] {
            let mut stale = OfloConfig::default();
            stale.role = role;
            stale.cluster.enabled = true;
            let saved = store.save(stale, false).unwrap();
            assert!(
                !saved.config.cluster.enabled,
                "cluster.enabled must be cleared for role {role:?}"
            );
        }
    }

    #[test]
    fn merge_remote_host_config_server_dictates_model_while_preserving_cluster_host_locals() {
        let mut local = OfloConfig::default();
        local.role = OfloRole::Cluster;
        local.machine_name = "HOST-WORKSTATION".into();
        local.config_version = 42; // Newer local version must STILL adopt Server PC's active_model!
        local.active_model.tag = "stale-local-host:7b".into();
        local.cluster.enabled = true;
        local.cluster.set_node_mode(ClusterMachineRole::Host);
        local.cluster.contribute_host_hardware = false;
        local.cluster.set_transport_mode(ClusterTransportMode::EthernetDirect);
        let binding = LanHostBinding {
            ip: "169.254.42.10".into(),
            host_name: "MAIN-SERVER".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        };
        local.lan_host = Some(binding.clone());
        local.last_known_lan_host = Some(binding);

        let mut remote = OfloConfig::default();
        remote.role = OfloRole::Cluster;
        remote.machine_name = "MAIN-SERVER".into();
        remote.config_version = 7;
        remote.active_model.tag = "qwen3-coder:30b-server".into();
        remote.active_model.digest = "sha256:serverauthoritative".into();
        remote.cluster.enabled = true;
        remote.cluster.set_node_mode(ClusterMachineRole::Server);
        remote.cluster.contribute_host_hardware = true;
        remote.cluster.set_transport_mode(ClusterTransportMode::MixedLan);
        remote.lan_host = None;
        remote.last_known_lan_host = None;

        let merged = merge_remote_host_config(&local, &remote);
        assert_eq!(merged.active_model.tag, "qwen3-coder:30b-server");
        assert_eq!(merged.active_model.digest, "sha256:serverauthoritative");
        assert_eq!(merged.role, OfloRole::Cluster);
        assert_eq!(
            merged.lan_host.as_ref().map(|h| h.ip.as_str()),
            Some("169.254.42.10")
        );
        assert_eq!(
            merged.last_known_lan_host.as_ref().map(|h| h.ip.as_str()),
            Some("169.254.42.10")
        );
        assert_eq!(merged.cluster.node_mode, ClusterMachineRole::Host);
        assert!(!merged.cluster.is_coordinator);
        assert!(!merged.cluster.contribute_host_hardware);
        assert_eq!(
            merged.cluster.network_link_mode,
            ClusterNetworkLinkMode::Ethernet
        );
        assert_eq!(
            merged.cluster.transport_mode,
            ClusterTransportMode::EthernetDirect
        );
    }

    #[test]
    fn host_and_client_ethernet_mode_permits_wired_link_local_and_rejects_when_lan() {
        let dir = tempfile::tempdir().unwrap();
        let store = OfloConfigStore::new(dir.path(), None);

        let eth_binding = LanHostBinding {
            ip: "169.254.22.10".into(),
            host_name: "GPU-SERVER-ETH".into(),
            router_port: 11434,
            monitor_port: 11435,
            paired_at_utc: Utc::now(),
        };

        let mut client_eth = OfloConfig::default();
        client_eth.role = OfloRole::Client;
        client_eth.network_link_mode = ClusterNetworkLinkMode::Ethernet;
        client_eth.lan_host = Some(eth_binding.clone());
        let saved_eth = store.save(client_eth, false).unwrap();
        assert!(allows_wired_link_local(&saved_eth.config));
        assert_eq!(
            saved_eth.config.lan_host.as_ref().map(|h| h.ip.as_str()),
            Some("169.254.22.10")
        );
        assert_eq!(
            resolve_engine_target_mode(&saved_eth.config),
            EngineTargetMode::RemotePaired
        );

        let mut client_lan = OfloConfig::default();
        client_lan.role = OfloRole::Client;
        client_lan.network_link_mode = ClusterNetworkLinkMode::Lan;
        client_lan.lan_host = Some(eth_binding.clone());
        let saved_lan = store.save(client_lan, false).unwrap();
        assert!(allows_wired_link_local(&saved_lan.config));
        assert_eq!(
            saved_lan.config.lan_host.as_ref().map(|h| h.ip.as_str()),
            Some("169.254.22.10")
        );

        let mut client_wifi = OfloConfig::default();
        client_wifi.role = OfloRole::Client;
        client_wifi.network_link_mode = ClusterNetworkLinkMode::Wifi;
        client_wifi.lan_host = Some(eth_binding);
        let saved_wifi = store.save(client_wifi, false).unwrap();
        assert!(!allows_wired_link_local(&saved_wifi.config));
        assert!(saved_wifi.config.lan_host.is_none());
        assert_eq!(
            resolve_engine_target_mode(&saved_wifi.config),
            EngineTargetMode::ClientUnpaired
        );
    }

    #[test]
    fn config_preserves_cluster_training_parallelism_require_cluster_fresh_container_and_backend() {
        use crate::cluster::models::ParallelismMode;

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        let train_dir = tmp.path().join("training");
        fs::create_dir_all(&train_dir).unwrap();
        let tr_cfg_path = train_dir.join("config.json");
        fs::write(
            &tr_cfg_path,
            r#"{"clusterTraining":{"customLegacyKey":"preserved"}}"#,
        )
        .unwrap();

        let store = OfloConfigStore::new(&state_dir, Some(tmp.path().to_path_buf()));

        // Legacy JSON missing new fields deserializes with containerEngine=true, trainerBackend="native"
        let legacy_json = r#"{"schemaVersion":2,"role":"Cluster","cluster":{"enabled":true,"training":{"enabled":true}}}"#;
        let legacy: OfloConfig = serde_json::from_str(legacy_json).unwrap();
        assert!(legacy.cluster.training.container_engine);
        assert_eq!(legacy.cluster.training.trainer_backend, "native");
        assert_eq!(legacy.cluster.training.parallelism_mode, ParallelismMode::Auto);
        assert!(!legacy.cluster.training.require_cluster);
        assert!(!legacy.cluster.training.fresh_session);

        // Saving and projecting MUST preserve all fields without stripping!
        let mut cfg = legacy;
        cfg.training_dir = train_dir.to_string_lossy().to_string();
        cfg.cluster.training.parallelism_mode = ParallelismMode::PipelineModelParallel;
        cfg.cluster.training.require_cluster = true;
        cfg.cluster.training.allow_degraded_solo = Some(true);
        cfg.cluster.training.fresh_session = true;
        cfg.cluster.training.container_engine = true;
        cfg.cluster.training.trainer_backend = "llama-factory".to_string();

        let saved = store.save(cfg, true).unwrap();
        assert_eq!(
            saved.config.cluster.training.parallelism_mode,
            ParallelismMode::PipelineModelParallel
        );
        assert!(saved.config.cluster.training.require_cluster);
        assert_eq!(saved.config.cluster.training.allow_degraded_solo, Some(true));
        assert!(saved.config.cluster.training.fresh_session);
        assert!(saved.config.cluster.training.container_engine);
        assert_eq!(saved.config.cluster.training.trainer_backend, "llama_factory");

        // Reload from disk and verify zero field-stripping
        let reloaded = store.load();
        assert_eq!(
            reloaded.cluster.training.parallelism_mode,
            ParallelismMode::PipelineModelParallel
        );
        assert!(reloaded.cluster.training.require_cluster);
        assert_eq!(reloaded.cluster.training.allow_degraded_solo, Some(true));
        assert!(reloaded.cluster.training.fresh_session);
        assert!(reloaded.cluster.training.container_engine);
        assert_eq!(reloaded.cluster.training.trainer_backend, "llama_factory");

        // Verify training/config.json projection keeps all new fields AND pre-existing custom keys
        let projected: Value =
            serde_json::from_str(&fs::read_to_string(&tr_cfg_path).unwrap()).unwrap();
        assert_eq!(
            projected["clusterTraining"]["parallelismMode"],
            Value::String("pipeline_model_parallel".into())
        );
        assert_eq!(
            projected["clusterTraining"]["requireCluster"],
            Value::Bool(true)
        );
        assert_eq!(
            projected["clusterTraining"]["allowDegradedSolo"],
            Value::Bool(true)
        );
        assert_eq!(
            projected["clusterTraining"]["freshSession"],
            Value::Bool(true)
        );
        assert_eq!(
            projected["clusterTraining"]["containerEngine"],
            Value::Bool(true)
        );
        assert_eq!(
            projected["clusterTraining"]["trainerBackend"],
            Value::String("llama_factory".into())
        );
        assert_eq!(
            projected["clusterTraining"]["customLegacyKey"],
            Value::String("preserved".into())
        );
    }

    #[test]
    fn csharp_strata_summary_config_deserializes_without_quarantine_or_role_reset() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let cfg_path = state_dir.join("oflo-config.json");
        let csharp_json = r#"{
          "schemaVersion": 2,
          "configVersion": 16,
          "role": "Cluster",
          "networkLinkMode": "ethernet",
          "machineName": "DESKTOP-UG77E1I",
          "lanHost": {
            "ip": "192.168.0.101",
            "hostName": "SERVERPC",
            "routerPort": 11434,
            "monitorPort": 11435,
            "pairedAtUtc": "2026-12-29T14:56:50.0608534+00:00"
          },
          "lastKnownLanHost": {
            "ip": "192.168.0.101",
            "hostName": "SERVERPC",
            "routerPort": 11434,
            "monitorPort": 11435,
            "pairedAtUtc": "2026-12-29T14:56:50.0608534+00:00"
          },
          "slots": {
            "mode": "Auto",
            "manualCount": 4,
            "resolvedCount": 1,
            "kvPerSlotTokens": 32768,
            "ctxTotalTokens": 32768,
            "kvCacheType": "auto",
            "fitStatus": "StrataTiered",
            "rationale": "Strata NVMe",
            "resolvedKvCacheType": "q8_0",
            "contextMode": "auto",
            "manualContextTokens": null,
            "strataSummary": {
              "fitTier": "vramRamNvmeStream",
              "badgeLabel": "VRAM",
              "primaryHostName": "SERVERPC",
              "isServerPrimary": true,
              "predictedDecodeTps": 8.78,
              "predictedMtpTps": 8.78,
              "predictedFloorTps": 4.2,
              "predictedPrefill2kTps": 180.0,
              "predictedTtft2kMs": 12648.2,
              "vramHitRate": 0.65,
              "ramHitRate": 0.2,
              "nvmeMissRate": 0.15,
              "moeCacheMib": 18580,
              "remoteLayers": 4,
              "bottleneckTier": "nvme-dio",
              "provenance": "modeled"
            }
          },
          "cluster": {
            "enabled": true,
            "isCoordinator": false,
            "nodeMode": "host",
            "contributeHostHardware": true,
            "networkLinkMode": "ethernet",
            "transportMode": "ethernetDirect",
            "modelCacheCapGb": 100.0,
            "training": {
              "maxRounds": null
            },
            "peerOverrides": null,
            "manualPeerIps": ["192.168.0.101"]
          }
        }"#;
        fs::write(&cfg_path, csharp_json).unwrap();

        let store = OfloConfigStore::new(&state_dir, None);
        let loaded = store.load();
        assert_eq!(loaded.role, OfloRole::Cluster);
        assert_eq!(loaded.config_version, 16);
        assert_eq!(loaded.lan_host.as_ref().map(|h| h.ip.as_str()), Some("192.168.0.101"));
        assert_eq!(loaded.cluster.model_cache_cap_gb, 100);
        assert_eq!(loaded.cluster.training.max_rounds, 0);
        let sum = loaded.slots.strata_summary.as_ref().expect("strataSummary should parse");
        assert_eq!(sum.badge, "VRAM");
        assert_eq!(sum.streaming_host, "SERVERPC");
        assert_eq!(sum.coord_moe_cache_mib, 18580);
        assert_eq!(sum.remote_gpu_layers, 4);

        let corrupt_files: Vec<_> = fs::read_dir(&state_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".corrupt."))
            .collect();
        assert!(corrupt_files.is_empty(), "must never quarantine valid C# config: {corrupt_files:?}");

        let saved = store.save(loaded, false).unwrap();
        assert_eq!(saved.config.role, OfloRole::Cluster);
        assert_eq!(saved.config.lan_host.as_ref().map(|h| h.ip.as_str()), Some("192.168.0.101"));
    }

    #[test]
    fn tolerant_load_recovers_role_and_pairing_when_optional_subobject_is_malformed() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let cfg_path = state_dir.join("oflo-config.json");
        let malformed_sub = r#"{
          "schemaVersion": 2,
          "configVersion": 12,
          "role": "Cluster",
          "lanHost": { "ip": "192.168.0.101", "hostName": "SERVERPC", "routerPort": 11434, "monitorPort": 11435 },
          "activeModel": { "tag": "gguf/test-model", "gguf": { "ggufVersion": "not-a-number" } },
          "slots": { "mode": "Auto", "strataSummary": { "unexpected": "shape", "remoteLayers": "bad" } },
          "training": { "lastAdvisorSnapshot": { "confidence": "invalid" } },
          "cluster": { "enabled": true, "nodeMode": "host", "isCoordinator": false },
          "futureUnknownField": { "nested": [1, 2, 3] }
        }"#;
        fs::write(&cfg_path, malformed_sub).unwrap();

        let store = OfloConfigStore::new(&state_dir, None);
        let loaded = store.load();
        assert_eq!(loaded.role, OfloRole::Cluster);
        assert_eq!(loaded.config_version, 12);
        assert_eq!(loaded.lan_host.as_ref().map(|h| h.ip.as_str()), Some("192.168.0.101"));
        assert!(loaded.cluster.enabled);
        let corrupt_files: Vec<_> = fs::read_dir(&state_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".corrupt."))
            .collect();
        assert!(corrupt_files.is_empty());
    }

    #[test]
    fn ensure_host_auth_token_never_wipes_paired_token_on_corrupt_primary() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = OfloConfigStore::new(&state_dir, None);
        let gw_tok = "c".repeat(64);
        fs::write(state_dir.join("gateway-token.txt"), &gw_tok).unwrap();
        let corrupt_bytes = b"not-valid-dpapi-ciphertext";
        fs::write(store.secrets_path(), corrupt_bytes).unwrap();

        let got = store.ensure_host_auth_token().expect("should fall back to gateway-token.txt in memory");
        assert_eq!(got, gw_tok);
        assert_eq!(fs::read(store.secrets_path()).unwrap(), corrupt_bytes);
    }

    #[test]
    fn corrupt_config_quarantines_and_restores_backup_or_heals_with_clean_defaults() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let store = OfloConfigStore::new(&state_dir, None);

        // Save v1 then v2 so .bak holds v1
        let mut cfg1 = store.load();
        cfg1.machine_name = "HOST-ALPHA".to_string();
        store.save(cfg1, false).unwrap();

        let mut cfg2 = store.load();
        cfg2.machine_name = "HOST-BETA".to_string();
        store.save(cfg2, false).unwrap();

        // Corrupt primary config -> should quarantine to *.corrupt.* and restore v1 from .bak
        fs::write(store.config_path(), b"{truncated-corrupt-json").unwrap();
        let fresh_store = OfloConfigStore::new(&state_dir, None);
        let recovered = fresh_store.load();
        assert_eq!(recovered.machine_name, "HOST-ALPHA");
        assert_eq!(
            fresh_store.last_recovery_event(),
            Some(ConfigRecoveryEvent::RestoredFromBackup)
        );
        let corrupt_count = fs::read_dir(&state_dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("oflo-config.json.corrupt.")
            })
            .count();
        assert_eq!(corrupt_count, 1);

        // Corrupt BOTH primary and .bak -> should quarantine primary and heal disk with clean defaults
        fs::write(store.config_path(), b"{{{bad-primary").unwrap();
        fs::write(resilience::backup_path_for(store.config_path()), b"{{{bad-backup").unwrap();
        let fresh_store2 = OfloConfigStore::new(&state_dir, None);
        let healed = fresh_store2.load();
        assert_eq!(
            fresh_store2.last_recovery_event(),
            Some(ConfigRecoveryEvent::ResetToCleanDefaults)
        );
        assert_eq!(healed.schema_version, 2);
        // Primary on disk must now be valid JSON (not left corrupt!)
        let disk_raw = fs::read_to_string(store.config_path()).unwrap();
        assert!(serde_json::from_str::<serde_json::Value>(&disk_raw).is_ok());
    }

    #[test]
    fn save_secrets_fails_when_gateway_token_cannot_be_written() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir(state_dir.join("gateway-token.txt")).unwrap();
        let store = OfloConfigStore::new(&state_dir, None);
        let mut secrets = OfloSecrets::default();
        secrets.host_auth_token = "a".repeat(64);
        let err = store
            .save_secrets(&secrets)
            .expect_err("gateway-token.txt directory must surface as a write failure");
        assert!(
            err.kind() == io::ErrorKind::IsADirectory
                || err.kind() == io::ErrorKind::PermissionDenied
                || err.kind() == io::ErrorKind::Other
                || err.to_string().to_ascii_lowercase().contains("directory")
                || err.to_string().to_ascii_lowercase().contains("denied"),
            "unexpected gateway write error: {err}"
        );
    }

    #[test]
    fn compatibility_projection_does_not_clobber_unreadable_config_json() {
        let tmp = TempDir::new().unwrap();
        let local_aide = tmp.path().join("local-aide");
        let state_dir = local_aide.join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let cfg_path = local_aide.join("config.json");
        fs::write(&cfg_path, "{not-json").unwrap();
        let store = OfloConfigStore::new(&state_dir, Some(tmp.path().to_path_buf()));
        let mut cfg = OfloConfig::default();
        cfg.active_model.tag = "qwen-test".into();
        store.project_compatibility_files(&cfg);
        let raw = fs::read_to_string(&cfg_path).unwrap();
        assert_eq!(raw, "{not-json");
    }
}
