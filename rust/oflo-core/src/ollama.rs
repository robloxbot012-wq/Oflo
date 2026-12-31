use crate::cluster::profiler;
use crate::config::OfloConfigStore;
use crate::gguf;
use crate::models::{ModelPullState, OfloConfig, OllamaModelDescriptor, SlotAllocationMode};
use crate::strata;
use chrono::Utc;
use futures_util::StreamExt;
use serde_json::Value;
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::watch;

pub const PULL_DAEMON_PORT: u16 = 11440;
const RING_BUFFER_LINES: usize = 40;

#[derive(Debug, Default)]
pub struct PipeRingBuffer {
    lines: Mutex<VecDeque<String>>,
}

impl PipeRingBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, line: String) {
        let mut guard = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= RING_BUFFER_LINES {
            guard.pop_front();
        }
        guard.push_back(line);
    }

    pub fn snapshot(&self) -> Vec<String> {
        let guard = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().cloned().collect()
    }

    pub fn tail_summary(&self, max_lines: usize) -> String {
        let snap = self.snapshot();
        let start = snap.len().saturating_sub(max_lines);
        snap[start..].join(" | ")
    }
}

/// Spawns async background stdout & stderr pipe drain tasks on a `tokio::process::Child` so that
/// noisy daemons (>64 KB output) can NEVER fill Windows OS pipe buffers and deadlock!
pub fn spawn_child_pipe_drainers(
    child: &mut Child,
    ring: Arc<PipeRingBuffer>,
) -> Vec<tokio::task::JoinHandle<()>> {
    let mut handles = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        let r = Arc::clone(&ring);
        handles.push(tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    r.push(trimmed.to_string());
                }
            }
        }));
    }
    if let Some(stderr) = child.stderr.take() {
        let r = Arc::clone(&ring);
        handles.push(tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let trimmed = line.trim();
                if !trimmed.is_empty() {
                    r.push(trimmed.to_string());
                }
            }
        }));
    }
    handles
}

/// RAII guard guaranteeing the ephemeral `:11440` `ollama serve` daemon is killed on drop.
struct EphemeralDaemonGuard {
    child: Option<Child>,
}

impl EphemeralDaemonGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn try_wait(&mut self) -> Option<std::process::ExitStatus> {
        self.child.as_mut().and_then(|c| c.try_wait().ok().flatten())
    }

    async fn shutdown(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill().await;
            let _ = c.wait().await;
        }
    }
}

impl Drop for EphemeralDaemonGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.start_kill();
        }
    }
}

pub struct OllamaCatalogService {
    config_store: Arc<OfloConfigStore>,
    pull_state: Arc<Mutex<ModelPullState>>,
    cancel_tx: Arc<Mutex<Option<watch::Sender<bool>>>>,
    ollama_exe_override: Option<PathBuf>,
    tags_api_base_url_override: Option<String>,
    cache_path_override: Option<PathBuf>,
}

impl OllamaCatalogService {
    pub fn new(config_store: Arc<OfloConfigStore>) -> Self {
        Self {
            config_store,
            pull_state: Arc::new(Mutex::new(ModelPullState::default())),
            cancel_tx: Arc::new(Mutex::new(None)),
            ollama_exe_override: None,
            tags_api_base_url_override: None,
            cache_path_override: None,
        }
    }

    pub fn with_ollama_exe_override(mut self, path: PathBuf) -> Self {
        self.ollama_exe_override = Some(path);
        self
    }

    pub fn with_tags_api_base_url_override(mut self, url: impl Into<String>) -> Self {
        self.tags_api_base_url_override = Some(url.into());
        self
    }

    pub fn with_cache_path_override(mut self, path: PathBuf) -> Self {
        self.cache_path_override = Some(path);
        self
    }

    pub fn catalog_cache_path(&self) -> PathBuf {
        self.cache_path_override
            .clone()
            .unwrap_or_else(|| self.config_store.state_dir().join("ollama-catalog-cache.json"))
    }

    pub fn get_pull_state(&self) -> ModelPullState {
        self.pull_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn cancel_pull(&self) -> bool {
        let guard = self.cancel_tx.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref tx) = *guard {
            let _ = tx.send(true);
            true
        } else {
            false
        }
    }

    pub fn scan_installed_models(
        &self,
        gpu_total_vram_mb: i64,
        models_dir_override: Option<&Path>,
    ) -> Vec<OllamaModelDescriptor> {
        let cfg = self.config_store.load();
        let ollama_roots: Vec<PathBuf> = if let Some(ov) = models_dir_override {
            vec![ov.to_path_buf()]
        } else {
            let mut roots = Vec::new();
            let primary = self.config_store.resolve_default_ollama_models_dir(Some(&cfg));
            push_unique_dir_unchecked(&mut roots, primary);
            for r in default_ollama_model_roots(Some(&cfg)) {
                push_unique_dir_unchecked(&mut roots, r);
            }
            roots
        };

        let effective_vram = if gpu_total_vram_mb > 0 {
            gpu_total_vram_mb
        } else {
            profiler::probe_local_gpu_total_vram_mb()
        };

        let mut by_tag: std::collections::BTreeMap<String, OllamaModelDescriptor> =
            std::collections::BTreeMap::new();

        for models_root in &ollama_roots {
            scan_ollama_store_root(models_root, effective_vram, &mut by_tag);
        }

        // Union with standalone GGUF directories and persistent cache when not running an isolated test
        let allow_cache = models_dir_override.is_none() || self.cache_path_override.is_some();
        if allow_cache {
            let gguf_roots = default_standalone_gguf_roots_for_config(Some(&cfg));
            for standalone in scan_standalone_gguf_dirs(&gguf_roots, effective_vram) {
                let key = standalone.tag.to_ascii_lowercase();
                by_tag.entry(key).or_insert(standalone);
            }
            for cached in self.load_catalog_cache() {
                if is_invalid_model_tag(&cached.tag) {
                    continue;
                }
                let key = cached.tag.to_ascii_lowercase();
                by_tag.entry(key).or_insert(cached);
            }
        }

        let mut results: Vec<OllamaModelDescriptor> = by_tag.into_values().collect();
        let active_tag_lower = cfg.active_model.tag.to_ascii_lowercase();
        results.sort_by(|a, b| {
            let a_act = a.tag.to_ascii_lowercase() == active_tag_lower;
            let b_act = b.tag.to_ascii_lowercase() == active_tag_lower;
            b_act
                .cmp(&a_act)
                .then_with(|| a.tag.to_ascii_lowercase().cmp(&b.tag.to_ascii_lowercase()))
        });
        results
    }

    pub async fn scan_installed_models_async(
        &self,
        gpu_total_vram_mb: i64,
        models_dir_override: Option<&Path>,
        force_refresh: bool,
    ) -> Vec<OllamaModelDescriptor> {
        let cfg = self.config_store.load();
        let ollama_roots: Vec<PathBuf> = if let Some(ov) = models_dir_override {
            vec![ov.to_path_buf()]
        } else {
            let mut roots = Vec::new();
            let primary = self.config_store.resolve_default_ollama_models_dir(Some(&cfg));
            push_unique_dir_unchecked(&mut roots, primary);
            for r in default_ollama_model_roots(Some(&cfg)) {
                push_unique_dir_unchecked(&mut roots, r);
            }
            roots
        };
        let effective_vram = if gpu_total_vram_mb > 0 {
            gpu_total_vram_mb
        } else {
            profiler::probe_local_gpu_total_vram_mb()
        };

        let mut by_tag: std::collections::BTreeMap<String, OllamaModelDescriptor> =
            std::collections::BTreeMap::new();
        for models_root in &ollama_roots {
            scan_ollama_store_root(models_root, effective_vram, &mut by_tag);
        }

        let allow_external = models_dir_override.is_none()
            || self.tags_api_base_url_override.is_some()
            || self.cache_path_override.is_some();

        if allow_external {
            let gguf_roots = default_standalone_gguf_roots_for_config(Some(&cfg));
            for standalone in scan_standalone_gguf_dirs(&gguf_roots, effective_vram) {
                let key = standalone.tag.to_ascii_lowercase();
                by_tag.entry(key).or_insert(standalone);
            }

            let base_url = self
                .tags_api_base_url_override
                .as_deref()
                .unwrap_or("http://127.0.0.1:11434")
                .trim_end_matches('/');

            let mut live_succeeded = false;
            if let Some(live_models) =
                fetch_live_ollama_models(base_url, &by_tag, effective_vram, force_refresh).await
            {
                live_succeeded = true;
                for live in live_models {
                    let key = live.tag.to_ascii_lowercase();
                    by_tag
                        .entry(key)
                        .and_modify(|existing| merge_descriptor(existing, &live, effective_vram))
                        .or_insert(live);
                }
            }

            if live_succeeded {
                let merged_vec: Vec<OllamaModelDescriptor> = by_tag.values().cloned().collect();
                self.save_catalog_cache(&merged_vec);
            } else {
                for cached in self.load_catalog_cache() {
                    let key = cached.tag.to_ascii_lowercase();
                    by_tag.entry(key).or_insert(cached);
                }
            }
        }

        let mut results: Vec<OllamaModelDescriptor> = by_tag.into_values().collect();
        let active_tag_lower = cfg.active_model.tag.to_ascii_lowercase();
        results.sort_by(|a, b| {
            let a_act = a.tag.to_ascii_lowercase() == active_tag_lower;
            let b_act = b.tag.to_ascii_lowercase() == active_tag_lower;
            b_act
                .cmp(&a_act)
                .then_with(|| a.tag.to_ascii_lowercase().cmp(&b.tag.to_ascii_lowercase()))
        });
        results
    }

    pub fn load_catalog_cache(&self) -> Vec<OllamaModelDescriptor> {
        let path = self.catalog_cache_path();
        let Ok(raw) = fs::read_to_string(&path) else {
            return Vec::new();
        };
        serde_json::from_str(raw.trim_start_matches('\u{feff}')).unwrap_or_default()
    }

    pub fn save_catalog_cache(&self, models: &[OllamaModelDescriptor]) {
        let path = self.catalog_cache_path();
        if let Ok(json) = serde_json::to_string_pretty(models) {
            let _ = crate::config::write_atomic(&path, &(json + "\n"));
        }
    }

    pub fn find_by_tag(
        &self,
        tag: &str,
        gpu_total_vram_mb: i64,
        models_dir_override: Option<&Path>,
    ) -> Option<OllamaModelDescriptor> {
        let needle = tag.trim();
        if needle.is_empty() {
            return None;
        }
        let all = self.scan_installed_models(gpu_total_vram_mb, models_dir_override);
        if let Some(found) = all
            .iter()
            .find(|m| m.tag.eq_ignore_ascii_case(needle))
            .or_else(|| {
                all.iter().find(|m| {
                    format!("{}:latest", m.tag).eq_ignore_ascii_case(needle)
                        || m.tag.eq_ignore_ascii_case(&format!("{needle}:latest"))
                })
            })
            .cloned()
        {
            return Some(found);
        }
        if needle.to_ascii_lowercase().starts_with("gguf/") {
            let cfg = self.config_store.load();
            let standalone = scan_standalone_gguf_dirs(
                &default_standalone_gguf_roots_for_config(Some(&cfg)),
                gpu_total_vram_mb,
            );
            if let Some(found) = standalone
                .into_iter()
                .find(|m| m.tag.eq_ignore_ascii_case(needle))
            {
                return Some(found);
            }
        }
        None
    }

    /// Starts a non-disruptive isolated pull on ephemeral CPU-only `127.0.0.1:11440` using native
    /// `reqwest` streaming `POST /api/pull` NDJSON + drained stdout/stderr pipe ring buffer!
    pub fn try_start_pull_model(&self, raw_tag: &str) -> Result<(), String> {
        let tag = raw_tag.trim();
        if tag.is_empty()
            || tag.len() > 120
            || tag
                .chars()
                .any(|c| c.is_whitespace() || matches!(c, ';' | '&' | '|'))
        {
            return Err("Invalid Ollama model tag.".to_string());
        }

        // Bug 3 fix: Validate ollama.exe upfront BEFORE returning Ok!
        let ollama_exe = self
            .ollama_exe_override
            .clone()
            .or_else(resolve_validated_ollama_exe)
            .ok_or_else(|| {
                "ollama.exe not found in %LOCALAPPDATA%\\Programs\\Ollama or PATH. Install Ollama first."
                    .to_string()
            })?;

        let (cancel_tx, cancel_rx) = watch::channel(false);
        {
            let mut state = self.pull_state.lock().unwrap_or_else(|e| e.into_inner());
            if state.in_progress {
                return Err(format!("Already pulling '{}'.", state.tag));
            }
            *state = ModelPullState {
                in_progress: true,
                tag: tag.to_string(),
                status_text: format!("Starting isolated pull daemon for {tag}..."),
                completed_bytes: 0,
                total_bytes: 0,
                progress_pct: 0.0,
                speed_mbps: 0.0,
                phase: "starting".to_string(),
                succeeded: None,
                error: None,
                updated_utc: Utc::now(),
            };
        }
        {
            let mut guard = self.cancel_tx.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(cancel_tx);
        }

        let cfg = self.config_store.load();
        let models_dir = self.config_store.resolve_default_ollama_models_dir(Some(&cfg));
        let pull_state = Arc::clone(&self.pull_state);
        let cancel_slot = Arc::clone(&self.cancel_tx);
        let tag_owned = tag.to_string();

        tokio::spawn(async move {
            let result = run_isolated_pull_async(
                &ollama_exe,
                &models_dir,
                PULL_DAEMON_PORT,
                &tag_owned,
                Arc::clone(&pull_state),
                cancel_rx,
            )
            .await;

            let mut guard = pull_state.lock().unwrap_or_else(|e| e.into_inner());
            match result {
                Ok(()) => {
                    guard.in_progress = false;
                    guard.succeeded = Some(true);
                    guard.progress_pct = 100.0;
                    guard.phase = "done".to_string();
                    guard.status_text = format!("Pulled {tag_owned} successfully.");
                    guard.error = None;
                    guard.updated_utc = Utc::now();
                }
                Err(err) => {
                    guard.in_progress = false;
                    guard.succeeded = Some(false);
                    guard.phase = if err.contains("cancelled") {
                        "cancelled".to_string()
                    } else {
                        "error".to_string()
                    };
                    guard.status_text = format!("Pull failed: {err}");
                    guard.error = Some(err);
                    guard.updated_utc = Utc::now();
                }
            }
            if let Ok(mut cguard) = cancel_slot.lock() {
                *cguard = None;
            }
        });

        Ok(())
    }
}

async fn run_isolated_pull_async(
    ollama_exe: &Path,
    models_dir: &Path,
    port: u16,
    tag: &str,
    pull_state: Arc<Mutex<ModelPullState>>,
    cancel_rx: watch::Receiver<bool>,
) -> Result<(), String> {
    let host_addr = format!("127.0.0.1:{port}");
    let mut cmd = Command::new(ollama_exe);
    cmd.arg("serve")
        .env("OLLAMA_HOST", &host_addr)
        .env("OLLAMA_MODELS", models_dir)
        .env("OLLAMA_KEEP_ALIVE", "0")
        .env("CUDA_VISIBLE_DEVICES", "")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn ollama serve: {e}"))?;
    let ring = Arc::new(PipeRingBuffer::new());
    let _drainers = spawn_child_pipe_drainers(&mut child, Arc::clone(&ring));
    let mut daemon = EphemeralDaemonGuard::new(child);

    let probe_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let version_url = format!("http://{host_addr}/api/version");

    let mut ready = false;
    for _ in 0..30 {
        if *cancel_rx.borrow() {
            daemon.shutdown().await;
            return Err("Pull cancelled by user.".to_string());
        }
        if let Some(exit) = daemon.try_wait() {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let detail = ring.tail_summary(5);
            return Err(format!(
                "Ephemeral ollama serve exited early ({exit}){}",
                if detail.is_empty() {
                    String::new()
                } else {
                    format!(": {detail}")
                }
            ));
        }
        if let Ok(resp) = probe_client.get(&version_url).send().await {
            if resp.status().is_success() {
                ready = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    if !ready {
        let detail = ring.tail_summary(5);
        daemon.shutdown().await;
        return Err(format!(
            "Ephemeral Ollama pull daemon failed to start on {host_addr}{}",
            if detail.is_empty() {
                String::new()
            } else {
                format!(": {detail}")
            }
        ));
    }

    let base_url = format!("http://{host_addr}");
    let pull_res = pull_via_http_endpoint(&base_url, tag, cancel_rx, |update| {
        if let Ok(mut guard) = pull_state.lock() {
            *guard = update;
        }
    })
    .await;

    daemon.shutdown().await;
    pull_res
}

/// Streams `POST {base_url}/api/pull` NDJSON byte progress (`completed`, `total`, `status`,
/// `error`, rolling `speed_mbps`, `phase`) with cancellation support. Fully testable against mock HTTP!
pub async fn pull_via_http_endpoint<F>(
    base_url: &str,
    tag: &str,
    mut cancel_rx: watch::Receiver<bool>,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(ModelPullState),
{
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .map_err(|e| format!("HTTP client build error: {e}"))?;

    let url = format!("{}/api/pull", base_url.trim_end_matches('/'));
    let payload = serde_json::json!({ "name": tag, "stream": true });

    let resp = tokio::select! {
        r = client.post(&url).json(&payload).send() => r.map_err(|e| format!("Pull request error: {e}"))?,
        _ = cancel_rx.changed() => {
            if *cancel_rx.borrow() {
                return Err("Pull cancelled by user.".to_string());
            }
            return Err("Pull cancelled.".to_string());
        }
    };

    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("HTTP {code} from /api/pull: {}", body.trim()));
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut last_completed: u64 = 0;
    let mut last_sample_time = Instant::now();
    let mut speed_mbps: f64 = 0.0;
    let mut saw_success = false;

    loop {
        let next_chunk = tokio::select! {
            chunk = stream.next() => chunk,
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() {
                    return Err("Pull cancelled by user.".to_string());
                }
                continue;
            }
        };

        let Some(chunk_res) = next_chunk else {
            break;
        };
        let bytes = chunk_res.map_err(|e| format!("Stream read error: {e}"))?;
        buf.push_str(&String::from_utf8_lossy(&bytes));

        while let Some(nl) = buf.find('\n') {
            let line = buf[..nl].trim().to_string();
            buf.drain(..=nl);
            if line.is_empty() {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(&line) {
                if let Some(err) = v.get("error").and_then(Value::as_str) {
                    if !err.trim().is_empty() {
                        return Err(err.trim().to_string());
                    }
                }
                let status = v
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let total = v.get("total").and_then(Value::as_u64).unwrap_or(0);
                let completed = v.get("completed").and_then(Value::as_u64).unwrap_or(0);

                if status.eq_ignore_ascii_case("success") {
                    saw_success = true;
                }

                let now = Instant::now();
                let dt = now.duration_since(last_sample_time).as_secs_f64();
                if completed > last_completed && dt >= 0.05 {
                    let delta_mb = (completed - last_completed) as f64 / (1024.0 * 1024.0);
                    let inst = delta_mb / dt;
                    speed_mbps = if speed_mbps <= 0.01 {
                        inst
                    } else {
                        speed_mbps * 0.6 + inst * 0.4
                    };
                    last_completed = completed;
                    last_sample_time = now;
                } else if completed < last_completed {
                    // New layer started
                    last_completed = completed;
                    last_sample_time = now;
                }

                let progress_pct = if total > 0 {
                    ((completed as f64 / total as f64) * 100.0).clamp(0.0, 100.0)
                } else if saw_success {
                    100.0
                } else {
                    0.0
                };

                let phase = classify_pull_phase(&status);
                on_progress(ModelPullState {
                    in_progress: !saw_success,
                    tag: tag.to_string(),
                    status_text: if status.is_empty() {
                        format!("Pulling {tag}...")
                    } else {
                        status
                    },
                    completed_bytes: completed,
                    total_bytes: total,
                    progress_pct: (progress_pct * 10.0).round() / 10.0,
                    speed_mbps: (speed_mbps * 10.0).round() / 10.0,
                    phase,
                    succeeded: if saw_success { Some(true) } else { None },
                    error: None,
                    updated_utc: Utc::now(),
                });
            }
        }
    }

    // Handle trailing partial line without newline
    let tail = buf.trim();
    if !tail.is_empty() {
        if let Ok(v) = serde_json::from_str::<Value>(tail) {
            if let Some(err) = v.get("error").and_then(Value::as_str) {
                if !err.trim().is_empty() {
                    return Err(err.trim().to_string());
                }
            }
            if v.get("status")
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("success"))
            {
                saw_success = true;
            }
        }
    }

    if !saw_success {
        // Some Ollama builds close stream right after "writing manifest" / last layer; still accept
        // if no error was returned and at least one chunk succeeded.
    }
    Ok(())
}

fn classify_pull_phase(status: &str) -> String {
    let lower = status.to_ascii_lowercase();
    if lower.contains("pulling manifest") {
        "manifest".to_string()
    } else if lower.contains("verifying") {
        "verifying".to_string()
    } else if lower.contains("writing") {
        "writing".to_string()
    } else if lower.contains("success") {
        "done".to_string()
    } else if lower.contains("pulling") {
        "downloading".to_string()
    } else {
        "working".to_string()
    }
}

pub fn resolve_validated_ollama_exe() -> Option<PathBuf> {
    if let Some(local_app_data) = dirs::data_local_dir() {
        let std_path = local_app_data
            .join("Programs")
            .join("Ollama")
            .join("ollama.exe");
        if std_path.is_file() {
            return Some(std_path);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for candidate in ["ollama.exe", "ollama"] {
                let full = dir.join(candidate);
                if full.is_file() {
                    return Some(full);
                }
            }
        }
    }
    None
}

pub fn is_invalid_model_tag(raw: &str) -> bool {
    let t = raw.trim();
    if t.is_empty() || t.contains('\\') || t.starts_with('/') {
        return true;
    }
    let bytes = t.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return true;
    }
    t.to_ascii_lowercase().ends_with(".gguf")
}

pub fn normalize_tag_from_relative_manifest_path(rel_path: &str) -> String {
    let clean = rel_path.trim().replace('\\', "/");
    let parts: Vec<&str> = clean
        .trim_matches('/')
        .split('/')
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() < 2 {
        return String::new();
    }
    let tag = parts[parts.len() - 1].trim();
    if tag.is_empty() {
        return String::new();
    }
    let is_default_registry = parts[0].eq_ignore_ascii_case("registry.ollama.ai")
        || parts[0].eq_ignore_ascii_case("ollama.com");
    if parts.len() >= 4
        && is_default_registry
        && parts[1].eq_ignore_ascii_case("library")
    {
        return format!("{}:{tag}", parts[2..parts.len() - 1].join("/"));
    }
    if parts.len() >= 4 && is_default_registry {
        return format!("{}:{tag}", parts[1..parts.len() - 1].join("/"));
    }
    let name = parts[..parts.len() - 1].join("/");
    format!("{name}:{tag}")
}

#[derive(Debug, Clone)]
struct RawTagEntry {
    tag: String,
    digest: String,
    size_bytes: i64,
    family: String,
    param_size: String,
    quant: String,
}

#[derive(Debug, Clone, Default)]
struct ShowInfo {
    shard_paths: Vec<String>,
    family: String,
    param_size: String,
    quant: String,
    context_length: i32,
}

fn parse_ollama_tags_payload(json: &str) -> Option<Vec<RawTagEntry>> {
    let root: Value = serde_json::from_str(json.trim_start_matches('\u{feff}')).ok()?;
    let models = root.get("models")?.as_array()?;
    let mut entries = Vec::new();
    let mut valid_count = 0usize;
    for item in models {
        let Some(obj) = item.as_object() else { continue };
        let name = obj
            .get("name")
            .or_else(|| obj.get("model"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let has_size = obj.get("size").and_then(Value::as_i64).is_some_and(|s| s >= 0);
        let has_digest = obj
            .get("digest")
            .and_then(Value::as_str)
            .is_some_and(|d| !d.trim().is_empty());
        if name.is_empty() || is_invalid_model_tag(&name) || (!has_size && !has_digest) {
            continue;
        }
        valid_count += 1;
        let details = obj.get("details").and_then(Value::as_object);
        entries.push(RawTagEntry {
            tag: name,
            digest: obj
                .get("digest")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string(),
            size_bytes: obj.get("size").and_then(Value::as_i64).unwrap_or(0),
            family: details
                .and_then(|d| d.get("family"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string(),
            param_size: details
                .and_then(|d| d.get("parameter_size"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string(),
            quant: details
                .and_then(|d| d.get("quantization_level"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string(),
        });
    }
    if !models.is_empty() && valid_count == 0 {
        return None;
    }
    Some(entries)
}

fn parse_ollama_show_payload(json: &str) -> Option<ShowInfo> {
    let root: Value = serde_json::from_str(json.trim_start_matches('\u{feff}')).ok()?;
    let mut info = ShowInfo::default();
    if let Some(modelfile) = root.get("modelfile").and_then(Value::as_str) {
        for raw_line in modelfile.lines() {
            let line = raw_line.trim();
            if line.len() > 5 && line[..5].eq_ignore_ascii_case("FROM ") {
                let target = line[5..].trim().trim_matches('"');
                let lower = target.to_ascii_lowercase();
                if !target.is_empty()
                    && (Path::new(target).is_absolute()
                        || lower.contains("blobs")
                        || lower.ends_with(".gguf"))
                    && !info
                        .shard_paths
                        .iter()
                        .any(|p| p.eq_ignore_ascii_case(target))
                {
                    info.shard_paths.push(target.to_string());
                }
            }
        }
    }
    if let Some(details) = root.get("details").and_then(Value::as_object) {
        info.family = details
            .get("family")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        info.param_size = details
            .get("parameter_size")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        info.quant = details
            .get("quantization_level")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
    }
    if let Some(mi) = root.get("model_info").and_then(Value::as_object) {
        for (k, v) in mi {
            let lk = k.to_ascii_lowercase();
            if lk == "context_length" || lk.ends_with(".context_length") {
                if let Some(ctx) = v.as_i64() {
                    if ctx > 0 {
                        info.context_length = ctx as i32;
                        break;
                    }
                }
            }
        }
    }
    Some(info)
}

async fn fetch_live_ollama_models(
    base_url: &str,
    disk_by_tag: &std::collections::BTreeMap<String, OllamaModelDescriptor>,
    gpu_total_vram_mb: i64,
    force_refresh: bool,
) -> Option<Vec<OllamaModelDescriptor>> {
    let timeout = Duration::from_millis(if force_refresh { 3000 } else { 2000 });
    let client = reqwest::Client::builder().timeout(timeout).build().ok()?;
    let resp = client.get(format!("{base_url}/api/tags")).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = resp.text().await.ok()?;
    let entries = parse_ollama_tags_payload(&body)?;

    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        let key = entry.tag.to_ascii_lowercase();
        let needs_show = match disk_by_tag.get(&key) {
            Some(d) => d.shard_paths.is_empty() || d.gguf.is_none(),
            None => true,
        };
        let show = if needs_show {
            if let Ok(sr) = client
                .post(format!("{base_url}/api/show"))
                .json(&serde_json::json!({ "name": entry.tag }))
                .send()
                .await
            {
                if sr.status().is_success() {
                    sr.text().await.ok().and_then(|t| parse_ollama_show_payload(&t))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let shard_paths = show.as_ref().map(|s| s.shard_paths.clone()).unwrap_or_default();
        let first_present = shard_paths
            .first()
            .is_some_and(|p| Path::new(p).is_file());
        let gguf_info = if first_present {
            gguf::read_gguf_header_from_path(Path::new(&shard_paths[0]))
        } else {
            None
        };
        let mut caps = gguf::classify_model(&entry.tag, gguf_info.as_ref(), first_present);
        if !first_present && caps.fallback_reason.is_none() {
            caps.fallback_reason = Some(if shard_paths.is_empty() {
                "Discovered via Ollama API (manifest not on disk)".to_string()
            } else {
                "GGUF blob not accessible on disk".to_string()
            });
        }
        let family = gguf_info
            .as_ref()
            .map(|g| g.architecture.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                show.as_ref()
                    .map(|s| s.family.as_str())
                    .filter(|s| !s.trim().is_empty())
            })
            .or_else(|| (!entry.family.trim().is_empty()).then_some(entry.family.as_str()))
            .unwrap_or("unknown")
            .to_string();
        let quant = show
            .as_ref()
            .map(|s| s.quant.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| (!entry.quant.trim().is_empty()).then_some(entry.quant.as_str()))
            .or_else(|| {
                gguf_info
                    .as_ref()
                    .map(|g| g.quantization.as_str())
                    .filter(|s| !s.trim().is_empty())
            })
            .unwrap_or("GGUF")
            .to_string();
        let param_b = gguf::parse_param_billions_from_tag(&entry.tag, entry.size_bytes, &quant);
        let param_size = show
            .as_ref()
            .map(|s| s.param_size.as_str())
            .filter(|s| !s.trim().is_empty())
            .or_else(|| (!entry.param_size.trim().is_empty()).then_some(entry.param_size.as_str()))
            .map(str::to_string)
            .unwrap_or_else(|| {
                if param_b > 0.0 {
                    format!("{param_b:.1}B").replace(".0B", "B")
                } else {
                    "unknown".to_string()
                }
            });
        let native_ctx = gguf_info
            .as_ref()
            .map(|g| g.context_length)
            .or_else(|| show.as_ref().map(|s| s.context_length).filter(|c| *c > 0))
            .unwrap_or(32768);
        let auto_slot = strata::calculate_slots(
            entry.size_bytes,
            gguf_info.as_ref(),
            gpu_total_vram_mb,
            0,
            0,
            SlotAllocationMode::Auto,
            4,
            "q8_0",
        );
        let shard_digests = if entry.digest.is_empty() {
            Vec::new()
        } else {
            vec![entry.digest.clone()]
        };
        out.push(OllamaModelDescriptor {
            tag: entry.tag,
            digest: entry.digest,
            family,
            param_size,
            quant,
            size_bytes: entry.size_bytes,
            native_context_length: native_ctx,
            shard_paths,
            shard_digests,
            capabilities: caps,
            gguf: gguf_info,
            auto_slot_preview: auto_slot,
        });
    }
    Some(out)
}

fn merge_descriptor(
    existing: &mut OllamaModelDescriptor,
    live: &OllamaModelDescriptor,
    gpu_total_vram_mb: i64,
) {
    if existing.shard_paths.is_empty() && !live.shard_paths.is_empty() {
        existing.shard_paths = live.shard_paths.clone();
    }
    if existing.shard_digests.is_empty() && !live.shard_digests.is_empty() {
        existing.shard_digests = live.shard_digests.clone();
    }
    if existing.gguf.is_none() && live.gguf.is_some() {
        existing.gguf = live.gguf.clone();
        existing.capabilities = live.capabilities.clone();
        existing.native_context_length = live.native_context_length;
    }
    if existing.size_bytes <= 0 && live.size_bytes > 0 {
        existing.size_bytes = live.size_bytes;
    }
    if existing.digest.trim().is_empty() && !live.digest.trim().is_empty() {
        existing.digest = live.digest.clone();
    }
    if (existing.family.trim().is_empty() || existing.family.eq_ignore_ascii_case("unknown"))
        && !live.family.trim().is_empty()
    {
        existing.family = live.family.clone();
    }
    if (existing.param_size.trim().is_empty()
        || existing.param_size.eq_ignore_ascii_case("unknown"))
        && !live.param_size.trim().is_empty()
    {
        existing.param_size = live.param_size.clone();
    }
    if (existing.quant.trim().is_empty() || existing.quant.eq_ignore_ascii_case("GGUF"))
        && !live.quant.trim().is_empty()
        && !live.quant.eq_ignore_ascii_case("GGUF")
    {
        existing.quant = live.quant.clone();
    }
    existing.auto_slot_preview = strata::calculate_slots(
        existing.size_bytes,
        existing.gguf.as_ref(),
        gpu_total_vram_mb,
        0,
        0,
        SlotAllocationMode::Auto,
        4,
        "q8_0",
    );
}

pub fn parse_manifest_file(
    manifests_root: &Path,
    blobs_root: &Path,
    manifest_path: &Path,
    gpu_total_vram_mb: i64,
) -> Option<OllamaModelDescriptor> {
    let rel = manifest_path
        .strip_prefix(manifests_root)
        .ok()?
        .to_string_lossy()
        .replace('\\', "/");
    let tag = normalize_tag_from_relative_manifest_path(&rel);
    if tag.is_empty() {
        return None;
    }

    let raw = fs::read_to_string(manifest_path).ok()?;
    let root: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
    let layers = root.get("layers")?.as_array()?;

    let mut shard_paths = Vec::new();
    let mut shard_digests = Vec::new();
    let mut total_bytes: i64 = 0;
    let mut all_present = true;

    for layer in layers {
        let media_type = layer.get("mediaType").and_then(Value::as_str).unwrap_or("");
        if !media_type.eq_ignore_ascii_case("application/vnd.ollama.image.model") {
            continue;
        }
        let digest = layer.get("digest").and_then(Value::as_str).unwrap_or("");
        if digest.trim().is_empty() {
            continue;
        }
        let blob_name = digest.replace(':', "-");
        let blob_path = blobs_root.join(&blob_name);
        shard_digests.push(digest.to_string());
        shard_paths.push(blob_path.to_string_lossy().to_string());

        if let Ok(meta) = fs::metadata(&blob_path) {
            total_bytes += meta.len() as i64;
        } else {
            all_present = false;
            if let Some(sz) = layer.get("size").and_then(Value::as_i64) {
                total_bytes += sz;
            }
        }
    }

    let mut layer_fallback_reason: Option<String> = None;
    if shard_digests.is_empty() {
        for layer in layers {
            let digest = layer.get("digest").and_then(Value::as_str).unwrap_or("");
            if digest.trim().is_empty() {
                continue;
            }
            let blob_path = blobs_root.join(digest.replace(':', "-"));
            shard_digests.push(digest.to_string());
            shard_paths.push(blob_path.to_string_lossy().to_string());
            if let Ok(meta) = fs::metadata(&blob_path) {
                total_bytes += meta.len() as i64;
            } else {
                all_present = false;
                if let Some(sz) = layer.get("size").and_then(Value::as_i64) {
                    total_bytes += sz;
                }
            }
            layer_fallback_reason = Some("Non-standard or embedding manifest layer".to_string());
            break;
        }
        if shard_digests.is_empty() {
            return None;
        }
    }

    let mut cfg_family = String::new();
    let mut cfg_param_size = String::new();
    let mut cfg_quant = String::new();
    let mut manifest_digest = shard_digests[0].clone();

    if let Some(c_dig) = root
        .get("config")
        .and_then(|c| c.get("digest"))
        .and_then(Value::as_str)
    {
        if !c_dig.trim().is_empty() {
            manifest_digest = c_dig.to_string();
            let cfg_blob_path = blobs_root.join(c_dig.replace(':', "-"));
            if let Ok(cfg_raw) = fs::read_to_string(&cfg_blob_path) {
                if let Ok(c_root) = serde_json::from_str::<Value>(&cfg_raw) {
                    if let Some(mf) = c_root.get("model_family").and_then(Value::as_str) {
                        cfg_family = mf.to_string();
                    }
                    if let Some(mp) = c_root.get("model_type").and_then(Value::as_str) {
                        cfg_param_size = mp.to_string();
                    }
                    if let Some(mq) = c_root.get("file_type").and_then(Value::as_str) {
                        cfg_quant = mq.to_string();
                    }
                }
            }
        }
    }

    let first_shard = Path::new(&shard_paths[0]);
    let gguf_info = if all_present {
        gguf::read_gguf_header_from_path(first_shard)
    } else {
        None
    };
    let mut caps = gguf::classify_model(&tag, gguf_info.as_ref(), all_present);
    if caps.fallback_reason.is_none() {
        caps.fallback_reason = layer_fallback_reason;
    }

    let family = gguf_info
        .as_ref()
        .map(|g| g.architecture.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| (!cfg_family.trim().is_empty()).then_some(cfg_family))
        .unwrap_or_else(|| "unknown".to_string());

    let quant = (!cfg_quant.trim().is_empty())
        .then_some(cfg_quant)
        .or_else(|| {
            gguf_info
                .as_ref()
                .map(|g| g.quantization.clone())
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| "GGUF".to_string());

    let param_b = gguf::parse_param_billions_from_tag(&tag, total_bytes, &quant);
    let param_size = if !cfg_param_size.trim().is_empty() {
        cfg_param_size
    } else if param_b > 0.0 {
        format!("{param_b:.1}B")
            .replace(".0B", "B")
    } else {
        "unknown".to_string()
    };

    let native_ctx = gguf_info.as_ref().map(|g| g.context_length).unwrap_or(32768);
    let auto_slot = strata::calculate_slots(
        total_bytes,
        gguf_info.as_ref(),
        gpu_total_vram_mb,
        0,
        0,
        SlotAllocationMode::Auto,
        4,
        "q8_0",
    );

    Some(OllamaModelDescriptor {
        tag,
        digest: manifest_digest,
        family,
        param_size,
        quant,
        size_bytes: total_bytes,
        native_context_length: native_ctx,
        shard_paths,
        shard_digests,
        capabilities: caps,
        gguf: gguf_info,
        auto_slot_preview: auto_slot,
    })
}

fn scan_ollama_store_root(
    models_root: &Path,
    effective_vram: i64,
    by_tag: &mut std::collections::BTreeMap<String, OllamaModelDescriptor>,
) {
    let manifests_root = models_root.join("manifests");
    let manifests_v2_root = models_root.join("manifests-v2");
    let blobs_root = models_root.join("blobs");
    for root_dir in [&manifests_root, &manifests_v2_root] {
        if root_dir.is_dir() {
            let mut files = Vec::new();
            collect_files_recursive(root_dir, &mut files);
            for manifest_path in files {
                if let Some(desc) =
                    parse_manifest_file(root_dir, &blobs_root, &manifest_path, effective_vram)
                {
                    if !is_invalid_model_tag(&desc.tag) {
                        let key = desc.tag.to_ascii_lowercase();
                        by_tag.entry(key).or_insert(desc);
                    }
                }
            }
        }
    }
}

fn push_unique_dir_unchecked(roots: &mut Vec<PathBuf>, p: PathBuf) {
    let norm = p.to_string_lossy().to_ascii_lowercase();
    if !norm.trim().is_empty()
        && !roots
            .iter()
            .any(|existing| existing.to_string_lossy().to_ascii_lowercase() == norm)
    {
        roots.push(p);
    }
}

fn push_unique_existing_dir(
    roots: &mut Vec<PathBuf>,
    seen: &mut std::collections::HashSet<String>,
    p: PathBuf,
) {
    if !p.is_dir() {
        return;
    }
    let key = fs::canonicalize(&p)
        .unwrap_or_else(|_| p.clone())
        .to_string_lossy()
        .to_ascii_lowercase();
    if seen.insert(key) {
        roots.push(p);
    }
}

/// Enumerates ready, mounted local fixed-drive roots without hardcoding any drive letters.
/// On Windows, uses `GetLogicalDriveStringsW` + `GetDriveTypeW == DRIVE_FIXED` +
/// `GetDiskFreeSpaceExW` so disconnected network shares, empty optical trays, and unready media
/// are never touched.
pub fn enumerate_ready_fixed_drive_roots() -> Vec<PathBuf> {
    #[cfg(windows)]
    {
        use std::ffi::OsString;
        use std::os::windows::ffi::OsStringExt;
        use windows_sys::Win32::Storage::FileSystem::{
            GetDiskFreeSpaceExW, GetDriveTypeW, GetLogicalDriveStringsW,
        };
        const DRIVE_FIXED_TYPE: u32 = 3;

        let mut buf = vec![0u16; 256];
        let len = unsafe { GetLogicalDriveStringsW(buf.len() as u32, buf.as_mut_ptr()) } as usize;
        if len == 0 || len >= buf.len() {
            return Vec::new();
        }
        let mut out = Vec::new();
        for slice in buf[..len].split(|&c| c == 0) {
            if slice.is_empty() {
                continue;
            }
            let mut nul = Vec::with_capacity(slice.len() + 1);
            nul.extend_from_slice(slice);
            nul.push(0);
            let drive_type = unsafe { GetDriveTypeW(nul.as_ptr()) };
            if drive_type != DRIVE_FIXED_TYPE {
                continue;
            }
            let mut free_avail: u64 = 0;
            let mut total_bytes: u64 = 0;
            let mut total_free: u64 = 0;
            let ready = unsafe {
                GetDiskFreeSpaceExW(
                    nul.as_ptr(),
                    &mut free_avail,
                    &mut total_bytes,
                    &mut total_free,
                )
            };
            if ready != 0 && total_bytes > 0 {
                let s = OsString::from_wide(slice);
                out.push(PathBuf::from(s));
            }
        }
        out
    }
    #[cfg(not(windows))]
    {
        vec![PathBuf::from("/")]
    }
}

/// Pure, testable resolver for all candidate Ollama model store roots (manifests + blobs).
/// Checks configured `ollama_models_dir`, `OLLAMA_MODELS`, `<home>/.ollama/models`,
/// `<local_app_data>/Ollama/models`, and `<ready fixed drive>\ollama\models`.
pub fn collect_ollama_model_roots_from(
    configured_dir: Option<&str>,
    env_ollama_models: Option<&str>,
    home_dir: Option<&Path>,
    local_app_data: Option<&Path>,
    fixed_drive_roots: &[PathBuf],
) -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut seen = std::collections::HashSet::<String>::new();

    if let Some(dir) = configured_dir.map(str::trim).filter(|s| !s.is_empty()) {
        push_unique_existing_dir(&mut candidates, &mut seen, PathBuf::from(dir));
    }
    if let Some(env_val) = env_ollama_models.map(str::trim).filter(|s| !s.is_empty()) {
        for part in std::env::split_paths(env_val) {
            push_unique_existing_dir(&mut candidates, &mut seen, part);
        }
    }
    if let Some(home) = home_dir {
        push_unique_existing_dir(&mut candidates, &mut seen, home.join(".ollama").join("models"));
    }
    if let Some(lad) = local_app_data {
        push_unique_existing_dir(&mut candidates, &mut seen, lad.join("Ollama").join("models"));
    }
    for drive in fixed_drive_roots {
        push_unique_existing_dir(&mut candidates, &mut seen, drive.join("ollama").join("models"));
        push_unique_existing_dir(&mut candidates, &mut seen, drive.join("Ollama").join("models"));
    }

    // Prefer stores that actually contain manifests/ or manifests-v2/ first.
    candidates.sort_by_key(|p| {
        let has_manifests = p.join("manifests").is_dir() || p.join("manifests-v2").is_dir();
        let has_blobs = p.join("blobs").is_dir();
        match (has_manifests, has_blobs) {
            (true, true) => 0u8,
            (true, false) => 1u8,
            (false, true) => 2u8,
            (false, false) => 3u8,
        }
    });
    candidates
}

/// Discovers all existing local Ollama model stores (works even when the Ollama daemon is stopped).
pub fn default_ollama_model_roots(cfg: Option<&OfloConfig>) -> Vec<PathBuf> {
    let configured = cfg
        .map(|c| c.ollama_models_dir.trim())
        .filter(|s| !s.is_empty());
    let env_val = std::env::var("OLLAMA_MODELS").ok();
    let home = dirs::home_dir();
    let local_app = dirs::data_local_dir();
    let drives = enumerate_ready_fixed_drive_roots();
    collect_ollama_model_roots_from(
        configured,
        env_val.as_deref(),
        home.as_deref(),
        local_app.as_deref(),
        &drives,
    )
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            collect_files_recursive(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

fn is_skipped_gguf_scan_dir(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        ".git"
            | ".cache"
            | ".huggingface"
            | "blobs"
            | "manifests"
            | "manifests-v2"
            | "refs"
            | "tmp"
            | ".tmp"
            | "__pycache__"
            | "node_modules"
            | "$recycle.bin"
            | "system volume information"
    )
}

/// Parses an optional multi-shard GGUF filename suffix (`-00001-of-00005`, `-1-of-4`, etc.).
/// Returns `(base_stem, Some((shard_no, shard_total)))` when valid, or `(stem, None)`.
pub fn parse_gguf_shard_suffix(stem: &str) -> (&str, Option<(u32, u32)>) {
    let lower = stem.to_ascii_lowercase();
    if let Some(of_pos) = lower.rfind("-of-") {
        let total_str = &stem[of_pos + 4..];
        let before_of = &stem[..of_pos];
        if !total_str.is_empty()
            && total_str.len() <= 6
            && total_str.bytes().all(|b| b.is_ascii_digit())
        {
            if let Some(dash_pos) = before_of.rfind('-') {
                let idx_str = &before_of[dash_pos + 1..];
                let base = &before_of[..dash_pos];
                if !base.is_empty()
                    && !idx_str.is_empty()
                    && idx_str.len() <= 6
                    && idx_str.bytes().all(|b| b.is_ascii_digit())
                {
                    if let (Ok(idx), Ok(total)) = (idx_str.parse::<u32>(), total_str.parse::<u32>())
                    {
                        if idx >= 1 && total >= 2 && idx <= total {
                            return (base, Some((idx, total)));
                        }
                    }
                }
            }
        }
    }
    (stem, None)
}

fn strip_gguf_shard_suffix(stem: &str) -> &str {
    parse_gguf_shard_suffix(stem).0
}

fn is_ignored_gguf_filename(fname: &str) -> bool {
    let lower = fname.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return true;
    }
    if lower.starts_with('.') || lower.starts_with('~') {
        return true;
    }
    if lower.contains(".part")
        || lower.contains(".tmp")
        || lower.contains(".incomplete")
        || lower.contains(".partial")
        || lower.contains(".download")
        || lower.contains(".crdownload")
    {
        return true;
    }
    // Filter standalone multimodal projectors (mmproj*.gguf, *-mmproj*.gguf), LoRA adapters, and imatrix files.
    lower.contains("mmproj")
        || lower.contains("lora-f16")
        || lower.contains("adapter-lora")
        || lower.starts_with("lora-")
        || lower.contains("-lora.")
        || lower.contains("_lora.")
        || lower.contains("imatrix")
}

const MAX_GGUF_SCAN_DEPTH: usize = 5;
const MAX_GGUF_SCAN_FILES: usize = 4096;

fn collect_gguf_files_bounded(
    dir: &Path,
    depth: usize,
    visited_dirs: &mut std::collections::HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    if depth > MAX_GGUF_SCAN_DEPTH || out.len() >= MAX_GGUF_SCAN_FILES {
        return;
    }
    let canonical = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    if !visited_dirs.insert(canonical) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= MAX_GGUF_SCAN_FILES {
            break;
        }
        let p = entry.path();
        let Ok(meta) = fs::metadata(&p) else {
            continue;
        };
        if meta.is_file() {
            if let Some(fname) = p.file_name().and_then(|n| n.to_str()) {
                if !is_ignored_gguf_filename(fname) {
                    out.push(p);
                }
            }
        } else if meta.is_dir() && depth < MAX_GGUF_SCAN_DEPTH {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if !is_skipped_gguf_scan_dir(name) {
                    collect_gguf_files_bounded(&p, depth + 1, visited_dirs, out);
                }
            }
        }
    }
}

/// Pure, testable universal GGUF root resolver covering Hugging Face Hub (`HF_HOME`,
/// `HUGGINGFACE_HUB_CACHE`, `.cache/huggingface/hub`), LM Studio (`.cache/lm-studio/models`,
/// `.lmstudio/models`), `OfloClusterWorker/model-cache`, configured directories (`OFLO_MODELS_DIR`,
/// `OFLO_MODEL_DIR`, `OfloConfig`), and ready fixed-drive `\models` / `\AI\models` / `\LLMs` —
/// with zero hardcoded PC paths, drive letters, or usernames.
#[allow(clippy::too_many_arguments)]
pub fn collect_standalone_gguf_roots_from(
    configured_dirs: &[PathBuf],
    env_oflo_models_dirs: &[PathBuf],
    hf_home: Option<&Path>,
    hf_hub_cache: Option<&Path>,
    home_dir: Option<&Path>,
    local_app_data: Option<&Path>,
    fixed_drive_roots: &[PathBuf],
) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut seen = std::collections::HashSet::<String>::new();

    for dir in env_oflo_models_dirs {
        push_unique_existing_dir(&mut roots, &mut seen, dir.clone());
    }
    for dir in configured_dirs {
        push_unique_existing_dir(&mut roots, &mut seen, dir.clone());
    }
    if let Some(hub) = hf_hub_cache {
        push_unique_existing_dir(&mut roots, &mut seen, hub.to_path_buf());
    }
    if let Some(hf) = hf_home {
        push_unique_existing_dir(&mut roots, &mut seen, hf.join("hub"));
        push_unique_existing_dir(&mut roots, &mut seen, hf.to_path_buf());
    }
    if let Some(home) = home_dir {
        push_unique_existing_dir(
            &mut roots,
            &mut seen,
            home.join(".cache").join("huggingface").join("hub"),
        );
        push_unique_existing_dir(
            &mut roots,
            &mut seen,
            home.join(".cache").join("lm-studio").join("models"),
        );
        push_unique_existing_dir(&mut roots, &mut seen, home.join(".lmstudio").join("models"));
        push_unique_existing_dir(
            &mut roots,
            &mut seen,
            home.join("OfloClusterWorker").join("model-cache"),
        );
        push_unique_existing_dir(&mut roots, &mut seen, home.join("models"));
    }
    if let Some(lad) = local_app_data {
        push_unique_existing_dir(
            &mut roots,
            &mut seen,
            lad.join("OfloClusterWorker").join("model-cache"),
        );
        push_unique_existing_dir(&mut roots, &mut seen, lad.join("LM-Studio").join("models"));
    }
    for drive in fixed_drive_roots {
        push_unique_existing_dir(&mut roots, &mut seen, drive.join("models"));
        push_unique_existing_dir(&mut roots, &mut seen, drive.join("AI").join("models"));
        push_unique_existing_dir(&mut roots, &mut seen, drive.join("LLMs"));
        push_unique_existing_dir(
            &mut roots,
            &mut seen,
            drive.join("OfloClusterWorker").join("model-cache"),
        );
        push_unique_existing_dir(&mut roots, &mut seen, drive.join("oflo-models"));
    }

    roots
}

pub fn default_standalone_gguf_roots_for_config(cfg: Option<&OfloConfig>) -> Vec<PathBuf> {
    let mut env_dirs: Vec<PathBuf> = Vec::new();
    for var in ["OFLO_MODELS_DIR", "OFLO_MODEL_DIR"] {
        if let Ok(val) = std::env::var(var) {
            for part in std::env::split_paths(&val) {
                if !part.as_os_str().is_empty() {
                    env_dirs.push(part);
                }
            }
        }
    }
    let mut configured_dirs: Vec<PathBuf> = Vec::new();
    if let Some(c) = cfg {
        let od = c.ollama_models_dir.trim();
        if !od.is_empty() {
            configured_dirs.push(PathBuf::from(od));
        }
    }
    let hf_home = std::env::var("HF_HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let hf_hub_cache = std::env::var("HUGGINGFACE_HUB_CACHE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let home = dirs::home_dir();
    let local_app = dirs::data_local_dir();
    let drives = enumerate_ready_fixed_drive_roots();

    collect_standalone_gguf_roots_from(
        &configured_dirs,
        &env_dirs,
        hf_home.as_deref(),
        hf_hub_cache.as_deref(),
        home.as_deref(),
        local_app.as_deref(),
        &drives,
    )
}

pub fn default_standalone_gguf_roots() -> Vec<PathBuf> {
    default_standalone_gguf_roots_for_config(None)
}

pub fn scan_standalone_gguf_dirs(
    roots: &[PathBuf],
    gpu_total_vram_mb: i64,
) -> Vec<OllamaModelDescriptor> {
    use sha2::{Digest, Sha256};

    let mut all_files = Vec::new();
    let mut visited_dirs = std::collections::HashSet::<PathBuf>::new();
    for root in roots {
        if root.is_dir() {
            collect_gguf_files_bounded(root, 0, &mut visited_dirs, &mut all_files);
        }
    }
    if all_files.is_empty() {
        return Vec::new();
    }

    let mut seen_canonical_files = std::collections::HashSet::<PathBuf>::new();
    let mut groups: std::collections::BTreeMap<String, Vec<(u32, PathBuf)>> =
        std::collections::BTreeMap::new();
    for path in all_files {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.len() < 24 {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if is_ignored_gguf_filename(fname) {
            continue;
        }
        // Validate genuine GGUF v2/v3 magic bytes so corrupt/incomplete/non-GGUF files never leak in.
        if !gguf::has_gguf_magic(&path) {
            continue;
        }
        let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !seen_canonical_files.insert(canonical) {
            continue;
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let (base_stem, shard_meta) = parse_gguf_shard_suffix(stem);
        if base_stem.is_empty() {
            continue;
        }
        let shard_order = shard_meta.map(|(idx, _)| idx).unwrap_or(0);
        let dir_str = path
            .parent()
            .map(|p| p.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let key = format!("{dir_str}|{}", base_stem.to_ascii_lowercase());
        groups.entry(key).or_default().push((shard_order, path));
    }

    let mut results = Vec::new();
    let mut seen_tags = std::collections::HashSet::<String>::new();
    for (_key, mut shards) in groups {
        shards.sort_by(|(idx_a, a), (idx_b, b)| {
            idx_a.cmp(idx_b).then_with(|| {
                a.to_string_lossy()
                    .to_ascii_lowercase()
                    .cmp(&b.to_string_lossy().to_ascii_lowercase())
            })
        });
        let Some((_, first)) = shards.first() else {
            continue;
        };
        let stem = first.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let base_stem = strip_gguf_shard_suffix(stem);
        let tag = format!("gguf/{}", base_stem.replace('\\', "/").trim_matches('/'));
        if is_invalid_model_tag(&tag) || !seen_tags.insert(tag.to_ascii_lowercase()) {
            continue;
        }

        let mut total_bytes: i64 = 0;
        let mut hasher = Sha256::new();
        let mut shard_paths = Vec::with_capacity(shards.len());
        for (_, s) in &shards {
            let len = fs::metadata(s).map(|m| m.len() as i64).unwrap_or(0);
            total_bytes = total_bytes.saturating_add(len);
            let s_str = s.to_string_lossy().into_owned();
            hasher.update(s_str.to_ascii_lowercase().as_bytes());
            hasher.update(b":");
            hasher.update(len.to_string().as_bytes());
            hasher.update(b";");
            shard_paths.push(s_str);
        }
        let digest = format!("sha256:{}", hex::encode(hasher.finalize()));

        let gguf_info = shards
            .iter()
            .find_map(|(_, p)| gguf::read_gguf_header_from_path(p));
        let caps = gguf::classify_model(&tag, gguf_info.as_ref(), true);
        let family = gguf_info
            .as_ref()
            .map(|g| g.architecture.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("gguf")
            .to_string();
        let quant = gguf_info
            .as_ref()
            .map(|g| g.quantization.as_str())
            .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("GGUF"))
            .or_else(|| gguf::infer_quant_from_filename(base_stem))
            .unwrap_or("GGUF")
            .to_string();
        let param_b = gguf::parse_param_billions_from_tag(&tag, total_bytes, &quant);
        let param_size = if param_b > 0.0 {
            format!("{param_b:.1}B").replace(".0B", "B")
        } else {
            "unknown".to_string()
        };
        let native_ctx = gguf_info.as_ref().map(|g| g.context_length).unwrap_or(32768);
        let auto_slot = strata::calculate_slots(
            total_bytes,
            gguf_info.as_ref(),
            gpu_total_vram_mb,
            0,
            0,
            SlotAllocationMode::Auto,
            4,
            "q8_0",
        );

        results.push(OllamaModelDescriptor {
            tag,
            digest: digest.clone(),
            family,
            param_size,
            quant,
            size_bytes: total_bytes,
            native_context_length: native_ctx,
            shard_paths,
            shard_digests: vec![digest],
            capabilities: caps,
            gguf: gguf_info,
            auto_slot_preview: auto_slot,
        });
    }

    results
}

#[cfg(test)]
mod standalone_gguf_discovery_tests {
    use super::*;

    fn build_minimal_gguf(
        version: u32,
        arch: &str,
        file_type: u32,
        ctx_len: u32,
        pad_bytes: usize,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // "GGUF"
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&3u64.to_le_bytes()); // kv_count
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(&mut buf, arch);
        push_str(&mut buf, "general.file_type");
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&file_type.to_le_bytes());
        push_str(&mut buf, &format!("{arch}.context_length"));
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&ctx_len.to_le_bytes());
        if buf.len() < pad_bytes {
            buf.resize(pad_bytes, 0u8);
        }
        buf
    }

    #[test]
    fn groups_multishard_gguf_and_ignores_mmproj_and_lora() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("DeepSeek-V4.1-Flash-1214-UD-IQ1_S");
        fs::create_dir_all(&model_dir).unwrap();
        let s2 = model_dir.join("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00002-of-00002.gguf");
        let s1 = model_dir.join("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00002.gguf");
        let mmproj = model_dir.join("mmproj-BF16.gguf");
        let lora = model_dir.join("adapter-lora-f16.gguf");
        let part = model_dir.join("DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00003-of-00003.gguf.part");
        let tmp_f = model_dir.join("DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf.tmp");
        let incomplete = model_dir.join("DeepSeek-V4.1-Flash-1214-UD-IQ1_S.gguf.incomplete");
        let corrupt = model_dir.join("corrupt-fake.gguf");
        fs::write(&s2, build_minimal_gguf(3, "deepseek41", 24, 131_072, 256)).unwrap();
        fs::write(&s1, build_minimal_gguf(3, "deepseek41", 24, 131_072, 384)).unwrap();
        fs::write(&mmproj, build_minimal_gguf(3, "clip", 32, 4096, 128)).unwrap();
        fs::write(&lora, build_minimal_gguf(3, "llama", 1, 4096, 128)).unwrap();
        fs::write(&part, build_minimal_gguf(3, "deepseek41", 24, 131_072, 128)).unwrap();
        fs::write(&tmp_f, build_minimal_gguf(3, "deepseek41", 24, 131_072, 128)).unwrap();
        fs::write(
            &incomplete,
            build_minimal_gguf(3, "deepseek41", 24, 131_072, 128),
        )
        .unwrap();
        fs::write(&corrupt, b"NOT_A_GGUF_HEADER_AT_ALL_00000000").unwrap();

        let found = scan_standalone_gguf_dirs(&[tmp.path().to_path_buf()], 24576);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].tag, "gguf/DeepSeek-V4.1-Flash-1214-UD-IQ1_S");
        assert_eq!(found[0].shard_paths.len(), 2);
        assert!(found[0].shard_paths[0].ends_with("00001-of-00002.gguf"));
        assert_eq!(found[0].size_bytes, 640);
        assert_eq!(found[0].family, "deepseek41");
        assert_eq!(found[0].quant, "IQ1_S");
        assert_eq!(found[0].native_context_length, 131_072);
    }

    #[test]
    fn universal_discovery_scans_hf_snapshots_lmstudio_worker_cache_and_offline_ollama_roots() {
        let tmp = tempfile::tempdir().unwrap();
        let fake_home = tmp.path().join("home");
        let fake_lad = tmp.path().join("localappdata");
        let fake_drive = tmp.path().join("drive_x");
        let hf_home = tmp.path().join("hf_home");
        let custom_ollama = fake_drive.join("ollama").join("models");

        // 1. Hugging Face snapshot nested 4 levels deep under HF_HOME/hub/models--*/snapshots/<rev>/Q4_K_M/
        let hf_snap = hf_home
            .join("hub")
            .join("models--org--Qwen4-Exp")
            .join("snapshots")
            .join("abc123def")
            .join("Q4_K_M");
        fs::create_dir_all(&hf_snap).unwrap();
        fs::write(
            hf_snap.join("qwen4exp-00002-of-00003.gguf"),
            build_minimal_gguf(2, "qwen4exp", 15, 262_144, 300),
        )
        .unwrap();
        fs::write(
            hf_snap.join("qwen4exp-00001-of-00003.gguf"),
            build_minimal_gguf(2, "qwen4exp", 15, 262_144, 400),
        )
        .unwrap();
        fs::write(
            hf_snap.join("qwen4exp-00003-of-00003.gguf"),
            build_minimal_gguf(2, "qwen4exp", 15, 262_144, 500),
        )
        .unwrap();
        fs::write(
            hf_snap.join("mmproj-qwen4exp-f16.gguf"),
            build_minimal_gguf(3, "clip", 1, 4096, 128),
        )
        .unwrap();

        // 2. LM Studio cache (~/.lmstudio/models)
        let lms_dir = fake_home.join(".lmstudio").join("models").join("muse");
        fs::create_dir_all(&lms_dir).unwrap();
        fs::write(
            lms_dir.join("muse-glimmer-MXFP4.gguf"),
            build_minimal_gguf(3, "muse-glimmer", 38, 65_536, 512),
        )
        .unwrap();

        // 3. OfloClusterWorker/model-cache on fixed drive
        let worker_cache = fake_drive.join("OfloClusterWorker").join("model-cache");
        fs::create_dir_all(&worker_cache).unwrap();
        fs::write(
            worker_cache.join("cached-worker-Q6_K.gguf"),
            build_minimal_gguf(3, "llama", 18, 32_768, 256),
        )
        .unwrap();

        // 4. Offline Ollama store on fixed drive (\ollama\models\manifests + blobs)
        let ollama_manifest_dir = custom_ollama
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("deepseek-r1");
        let ollama_blobs_dir = custom_ollama.join("blobs");
        fs::create_dir_all(&ollama_manifest_dir).unwrap();
        fs::create_dir_all(&ollama_blobs_dir).unwrap();
        let blob_bytes = build_minimal_gguf(3, "deepseek41", 24, 131_072, 1024);
        let blob_digest = "sha256:1111111111111111111111111111111111111111111111111111111111111111";
        fs::write(
            ollama_blobs_dir.join(blob_digest.replace(':', "-")),
            &blob_bytes,
        )
        .unwrap();
        let manifest_json = serde_json::json!({
            "schemaVersion": 2,
            "layers": [{
                "mediaType": "application/vnd.ollama.image.model",
                "digest": blob_digest,
                "size": blob_bytes.len()
            }]
        });
        fs::write(
            ollama_manifest_dir.join("14b"),
            serde_json::to_string(&manifest_json).unwrap(),
        )
        .unwrap();

        let ollama_roots = collect_ollama_model_roots_from(
            None,
            None,
            Some(&fake_home),
            Some(&fake_lad),
            std::slice::from_ref(&fake_drive),
        );
        assert_eq!(ollama_roots.len(), 1);
        let mut by_tag = std::collections::BTreeMap::new();
        scan_ollama_store_root(&ollama_roots[0], 24576, &mut by_tag);
        assert!(by_tag.contains_key("deepseek-r1:14b"));
        assert_eq!(by_tag["deepseek-r1:14b"].family, "deepseek41");
        assert_eq!(by_tag["deepseek-r1:14b"].native_context_length, 131_072);

        let gguf_roots = collect_standalone_gguf_roots_from(
            &[],
            &[],
            Some(&hf_home),
            None,
            Some(&fake_home),
            Some(&fake_lad),
            std::slice::from_ref(&fake_drive),
        );
        let discovered = scan_standalone_gguf_dirs(&gguf_roots, 24576);
        assert_eq!(discovered.len(), 3, "discovered={:?}", discovered.iter().map(|d| &d.tag).collect::<Vec<_>>());

        let q4 = discovered
            .iter()
            .find(|m| m.tag == "gguf/qwen4exp")
            .expect("HF snapshot multi-shard qwen4exp discovered");
        assert_eq!(q4.shard_paths.len(), 3);
        assert_eq!(q4.size_bytes, 1200);
        assert_eq!(q4.family, "qwen4exp");
        assert_eq!(q4.quant, "Q4_K_M");
        assert_eq!(q4.native_context_length, 262_144);
        assert!(q4.shard_paths[0].ends_with("00001-of-00003.gguf"));

        let mg = discovered
            .iter()
            .find(|m| m.tag == "gguf/muse-glimmer-MXFP4")
            .expect("LM Studio muse-glimmer discovered");
        assert_eq!(mg.family, "muse-glimmer");
        assert_eq!(mg.quant, "MXFP4");
        assert_eq!(mg.native_context_length, 65_536);

        let wc = discovered
            .iter()
            .find(|m| m.tag == "gguf/cached-worker-Q6_K")
            .expect("OfloClusterWorker/model-cache GGUF discovered");
        assert_eq!(wc.quant, "Q6_K");
    }
}
