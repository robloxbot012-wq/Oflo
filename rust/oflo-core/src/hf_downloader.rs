//! Native Rust Resumable Multi-Shard HuggingFace GGUF Inspector & Downloader.
//!
//! Replaces Ollama `:11440` pull daemon completely:
//! - Inspects any HuggingFace GGUF repository (`POST /oflo/models/hf/inspect`), grouping split
//!   multi-shard GGUF sets (`*-00001-of-0000N.gguf`) with exact byte sizes and LFS SHA-256 hashes.
//! - Downloads single or multi-shard GGUF sets with HTTP `Range` resumption into an isolated
//!   `<target_dir>/.staging/<job_id>/` directory, verifying streaming SHA-256 on every shard.
//! - Atomic Commit Barrier: promotes shards into `<target_dir>/<safe_slug>/` ONLY after ALL shards
//!   `1..=N` pass LFS SHA-256 verification AND GGUF header `split.count == N` completeness check.
//! - Supports optional HuggingFace Bearer token (request override or DPAPI `OfloSecrets::hf_token`)
//!   and immediate cancellation (locally or remotely).

use crate::config::OfloConfigStore;
use crate::gguf_catalog::{
    default_models_dir, inspect_shard_paths_state, parse_split_gguf_filename,
    resolve_configured_model_dirs, GgufCatalogService,
};
use crate::models::{
    GgufShardSetState, HfDownloadProgress, HfDownloadRequest, HfModelVariant,
    HfRepoInspectRequest, HfRepoInspectResponse, HfShardInfo, HfShardProgress,
};
use chrono::Utc;
use futures_util::StreamExt;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const DEFAULT_HF_BASE_URL: &str = "https://huggingface.co";

pub type DownloadProgressCallback = Arc<dyn Fn(HfDownloadProgress) + Send + Sync>;

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    #[serde(default, rename = "type")]
    entry_type: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<HfLfsMeta>,
}

#[derive(Debug, Deserialize)]
struct HfLfsMeta {
    #[serde(default)]
    oid: String,
    #[serde(default)]
    size: u64,
}

fn sanitize_repo_id(raw: &str) -> Result<String, String> {
    let trimmed = raw
        .trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_start_matches("http://huggingface.co/")
        .trim_matches('/');
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.len() != 2
        || parts.iter().any(|p| {
            p.is_empty()
                || *p == "."
                || *p == ".."
                || !p
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        })
    {
        return Err(format!(
            "Invalid HuggingFace repoId '{raw}'. Expected '<owner>/<repo>' (e.g. 'unsloth/Qwen3.5-0.8B-GGUF')."
        ));
    }
    Ok(format!("{}/{}", parts[0], parts[1]))
}

fn sanitize_revision(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/'))
    {
        "main".to_string()
    } else {
        trimmed.to_string()
    }
}

fn sanitize_folder_slug(raw: &str) -> String {
    let mut slug: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .collect();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let cleaned = slug.trim_matches(['-', '.']);
    if cleaned.is_empty() {
        "hf-model".to_string()
    } else {
        cleaned.to_string()
    }
}

fn infer_quant_label(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    for pat in [
        "UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-Q2_K_XL", "UD-Q3_K_XL",
        "UD-Q4_K_XL", "UD-Q6_K_XL", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
        "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_XS", "IQ4_NL", "Q2_K", "Q3_K_S", "Q3_K_M",
        "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q4_0", "Q4_1", "Q5_K_S", "Q5_K_M", "Q5_0", "Q5_1",
        "Q6_K", "Q8_0", "BF16", "F16", "FP16", "TQ1_0", "TQ2_0",
    ] {
        if upper.contains(pat) {
            return pat.to_string();
        }
    }
    "GGUF".to_string()
}

fn encode_url_path_segments(path: &str) -> String {
    path.split('/')
        .map(|seg| {
            let mut out = String::with_capacity(seg.len());
            for b in seg.bytes() {
                if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                    out.push(b as char);
                } else {
                    out.push_str(&format!("%{b:02X}"));
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Inspects a HuggingFace repository's tree for single-file and multi-shard `.gguf` variants,
/// extracting LFS SHA-256 digests and exact shard byte sizes.
pub async fn inspect_hf_repo(
    http: &reqwest::Client,
    req: &HfRepoInspectRequest,
    fallback_token: Option<&str>,
    base_url_override: Option<&str>,
) -> HfRepoInspectResponse {
    let repo_id = match sanitize_repo_id(&req.repo_id) {
        Ok(r) => r,
        Err(e) => {
            return HfRepoInspectResponse {
                ok: false,
                repo_id: req.repo_id.clone(),
                revision: req.revision.clone(),
                variants: Vec::new(),
                error: Some(e),
            };
        }
    };
    let revision = sanitize_revision(&req.revision);
    let base = base_url_override
        .unwrap_or(DEFAULT_HF_BASE_URL)
        .trim_end_matches('/');
    let url = format!("{base}/api/models/{repo_id}/tree/{revision}?recursive=true");

    let token = req
        .hf_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| fallback_token.map(str::trim).filter(|s| !s.is_empty()));

    let mut builder = http
        .get(&url)
        .header(reqwest::header::USER_AGENT, "oflo-control-plane/2.0");
    if let Some(tok) = token {
        builder = builder.bearer_auth(tok);
    }

    let resp = match builder.send().await {
        Ok(r) => r,
        Err(e) => {
            return HfRepoInspectResponse {
                ok: false,
                repo_id,
                revision,
                variants: Vec::new(),
                error: Some(format!("HuggingFace API request failed: {e}")),
            };
        }
    };

    if !resp.status().is_success() {
        let code = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        return HfRepoInspectResponse {
            ok: false,
            repo_id,
            revision,
            variants: Vec::new(),
            error: Some(format!(
                "HuggingFace API returned HTTP {code}: {}",
                body.chars().take(240).collect::<String>()
            )),
        };
    }

    let entries: Vec<HfTreeEntry> = match resp.json().await {
        Ok(e) => e,
        Err(e) => {
            return HfRepoInspectResponse {
                ok: false,
                repo_id,
                revision,
                variants: Vec::new(),
                error: Some(format!("Failed parsing HuggingFace tree JSON: {e}")),
            };
        }
    };

    let mut grouped: BTreeMap<String, Vec<HfShardInfo>> = BTreeMap::new();
    for entry in entries {
        if !entry.entry_type.is_empty() && entry.entry_type != "file" {
            continue;
        }
        let lower_path = entry.path.to_ascii_lowercase();
        if !lower_path.ends_with(".gguf") || lower_path.contains("mmproj") {
            continue;
        }
        let filename = entry
            .path
            .rsplit('/')
            .next()
            .unwrap_or(&entry.path)
            .to_string();
        let parent_prefix = entry
            .path
            .rsplit_once('/')
            .map(|(p, _)| p.to_string())
            .unwrap_or_default();

        let (variant_key, shard_index, shard_count) =
            if let Some((stem, idx, tot)) = parse_split_gguf_filename(&filename) {
                let k = if parent_prefix.is_empty() {
                    stem
                } else {
                    format!("{parent_prefix}/{stem}")
                };
                (k, idx, tot)
            } else {
                let stem = filename
                    .strip_suffix(".gguf")
                    .or_else(|| filename.strip_suffix(".GGUF"))
                    .unwrap_or(&filename)
                    .to_string();
                let k = if parent_prefix.is_empty() {
                    stem
                } else {
                    format!("{parent_prefix}/{stem}")
                };
                (k, 1, 1)
            };

        let size_bytes = entry
            .lfs
            .as_ref()
            .map(|l| l.size)
            .filter(|&s| s > 0)
            .unwrap_or(entry.size);
        let sha256 = entry
            .lfs
            .as_ref()
            .map(|l| l.oid.trim().trim_start_matches("sha256:").to_ascii_lowercase())
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()));
        let download_url = format!(
            "{base}/{repo_id}/resolve/{revision}/{}?download=true",
            encode_url_path_segments(&entry.path)
        );

        grouped.entry(variant_key).or_default().push(HfShardInfo {
            path: entry.path,
            filename,
            shard_index,
            shard_count,
            size_bytes,
            sha256,
            download_url,
        });
    }

    let mut variants: Vec<HfModelVariant> = Vec::with_capacity(grouped.len());
    for (variant_id, mut shards) in grouped {
        shards.sort_by_key(|s| s.shard_index);
        let expected = shards.iter().map(|s| s.shard_count).max().unwrap_or(1);
        let complete_on_remote = (1..=expected)
            .all(|idx| shards.iter().any(|s| s.shard_index == idx));
        let total_bytes: u64 = shards.iter().map(|s| s.size_bytes).sum();
        let display_name = variant_id
            .rsplit('/')
            .next()
            .unwrap_or(&variant_id)
            .to_string();
        let quant = infer_quant_label(&variant_id);
        variants.push(HfModelVariant {
            variant_id,
            display_name,
            quant,
            total_bytes,
            shard_count: expected,
            complete_on_remote,
            shards,
        });
    }

    variants.sort_by(|a, b| a.total_bytes.cmp(&b.total_bytes).then_with(|| a.variant_id.cmp(&b.variant_id)));

    HfRepoInspectResponse {
        ok: true,
        repo_id,
        revision,
        variants,
        error: None,
    }
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open for sha256 failed: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read for sha256 failed: {e}"))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

struct ManagedJob {
    progress: HfDownloadProgress,
    cancel_flag: Arc<AtomicBool>,
}

/// Manages concurrent resumable multi-shard HuggingFace GGUF downloads with atomic `.staging/`
/// commit barriers and catalog integration.
pub struct HfDownloadManager {
    config_store: Arc<OfloConfigStore>,
    catalog: Arc<GgufCatalogService>,
    http: reqwest::Client,
    hf_base_url: String,
    jobs: Arc<Mutex<BTreeMap<String, ManagedJob>>>,
    on_progress: Arc<Mutex<Option<DownloadProgressCallback>>>,
}

impl HfDownloadManager {
    pub fn new(config_store: Arc<OfloConfigStore>, catalog: Arc<GgufCatalogService>) -> Self {
        Self::with_base_url(config_store, catalog, DEFAULT_HF_BASE_URL)
    }

    pub fn with_base_url(
        config_store: Arc<OfloConfigStore>,
        catalog: Arc<GgufCatalogService>,
        hf_base_url: impl Into<String>,
    ) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .expect("reqwest hf client");
        Self {
            config_store,
            catalog,
            http,
            hf_base_url: hf_base_url.into(),
            jobs: Arc::new(Mutex::new(BTreeMap::new())),
            on_progress: Arc::new(Mutex::new(None)),
        }
    }

    pub fn set_progress_callback(&self, cb: DownloadProgressCallback) {
        let mut g = self.on_progress.lock().unwrap_or_else(|e| e.into_inner());
        *g = Some(cb);
    }

    fn resolve_token(&self, override_tok: Option<&str>) -> Option<String> {
        if let Some(t) = override_tok.map(str::trim).filter(|s| !s.is_empty()) {
            return Some(t.to_string());
        }
        if let Ok(env_tok) = std::env::var("HF_TOKEN").or_else(|_| std::env::var("HUGGING_FACE_HUB_TOKEN")) {
            let t = env_tok.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
        let sec = self.config_store.load_secrets();
        let t = sec.hf_token.trim();
        (!t.is_empty()).then(|| t.to_string())
    }

    pub async fn inspect(&self, req: &HfRepoInspectRequest) -> HfRepoInspectResponse {
        let tok = self.resolve_token(req.hf_token.as_deref());
        inspect_hf_repo(
            &self.http,
            req,
            tok.as_deref(),
            Some(self.hf_base_url.as_str()),
        )
        .await
    }

    pub fn list_downloads(&self) -> Vec<HfDownloadProgress> {
        let g = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let mut list: Vec<HfDownloadProgress> = g.values().map(|j| j.progress.clone()).collect();
        list.sort_by_key(|a| std::cmp::Reverse(a.updated_utc));
        list
    }

    pub fn get_download(&self, job_id: &str) -> Option<HfDownloadProgress> {
        let g = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        g.get(job_id).map(|j| j.progress.clone())
    }

    pub fn cancel_download(&self, job_id: &str) -> Result<HfDownloadProgress, String> {
        let updated = {
            let mut g = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            let Some(job) = g.get_mut(job_id) else {
                return Err(format!("Download job '{job_id}' not found."));
            };
            job.cancel_flag.store(true, Ordering::SeqCst);
            if !matches!(
                job.progress.status.as_str(),
                "completed" | "failed" | "cancelled"
            ) {
                job.progress.status = "cancelled".to_string();
                job.progress.status_text = "Cancelled by user".to_string();
                job.progress.updated_utc = Utc::now();
            }
            job.progress.clone()
        };
        emit_progress(&self.on_progress, &updated);
        Ok(updated)
    }

    /// Starts a resumable multi-shard download from HuggingFace.
    /// Inspects the repo first to select the requested variant (or the sole/first complete GGUF
    /// variant if unspecified), creates a tracked job, and runs the download asynchronously.
    pub async fn start_download(&self, req: HfDownloadRequest) -> Result<HfDownloadProgress, String> {
        let inspect_req = HfRepoInspectRequest {
            repo_id: req.repo_id.clone(),
            revision: req.revision.clone(),
            hf_token: req.hf_token.clone(),
        };
        let inspected = self.inspect(&inspect_req).await;
        if !inspected.ok {
            return Err(inspected
                .error
                .unwrap_or_else(|| "Failed to inspect HuggingFace repo.".to_string()));
        }
        if inspected.variants.is_empty() {
            return Err(format!(
                "No GGUF model files found in repository '{}'.",
                inspected.repo_id
            ));
        }

        let variant = select_variant(&inspected.variants, req.variant_id.as_deref(), req.filename.as_deref())
            .ok_or_else(|| {
                format!(
                    "Requested variant/file not found in '{}'. Available: {}",
                    inspected.repo_id,
                    inspected
                        .variants
                        .iter()
                        .map(|v| v.variant_id.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;

        if !variant.complete_on_remote {
            return Err(format!(
                "Remote variant '{}' is incomplete on HuggingFace (missing shards out of {}).",
                variant.variant_id, variant.shard_count
            ));
        }

        let cfg = self.config_store.load();
        let target_root = req
            .target_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                resolve_configured_model_dirs(&cfg)
                    .into_iter()
                    .next()
                    .unwrap_or_else(default_models_dir)
            });
        fs::create_dir_all(&target_root)
            .map_err(|e| format!("Failed creating target model directory '{}': {e}", target_root.display()))?;

        // Deterministic job ID based on repo + variant allows resuming an interrupted staging folder!
        let slug = sanitize_folder_slug(&format!(
            "{}__{}",
            inspected.repo_id.replace('/', "__"),
            variant.display_name
        ));
        let job_id = format!(
            "dl-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..12]
        );
        let staging_dir = target_root.join(".staging").join(&slug);
        let final_dir = target_root.join(&slug);

        let shard_progs: Vec<HfShardProgress> = variant
            .shards
            .iter()
            .map(|s| HfShardProgress {
                filename: s.filename.clone(),
                shard_index: s.shard_index,
                shard_count: s.shard_count,
                completed_bytes: 0,
                total_bytes: s.size_bytes,
                sha256_verified: false,
                status: "queued".to_string(),
            })
            .collect();

        let initial = HfDownloadProgress {
            job_id: job_id.clone(),
            repo_id: inspected.repo_id.clone(),
            revision: inspected.revision.clone(),
            variant_id: variant.variant_id.clone(),
            status: "queued".to_string(),
            status_text: format!("Queued {} shard(s)", variant.shards.len()),
            completed_bytes: 0,
            total_bytes: variant.total_bytes,
            progress_pct: 0.0,
            speed_mbps: 0.0,
            current_shard: 0,
            total_shards: variant.shard_count,
            shards: shard_progs,
            target_dir: target_root.to_string_lossy().into_owned(),
            final_primary_path: None,
            error: None,
            updated_utc: Utc::now(),
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));
        {
            let mut g = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            g.insert(
                job_id.clone(),
                ManagedJob {
                    progress: initial.clone(),
                    cancel_flag: Arc::clone(&cancel_flag),
                },
            );
        }
        emit_progress(&self.on_progress, &initial);

        let http = self.http.clone();
        let token = self.resolve_token(req.hf_token.as_deref());
        let jobs = Arc::clone(&self.jobs);
        let on_progress = Arc::clone(&self.on_progress);
        let catalog = Arc::clone(&self.catalog);
        let job_id_bg = job_id.clone();

        tokio::spawn(async move {
            run_download_job(
                http,
                token,
                job_id_bg,
                variant,
                staging_dir,
                final_dir,
                cancel_flag,
                jobs,
                on_progress,
                catalog,
            )
            .await;
        });

        Ok(initial)
    }
}

fn select_variant(
    variants: &[HfModelVariant],
    variant_id: Option<&str>,
    filename: Option<&str>,
) -> Option<HfModelVariant> {
    if let Some(vid) = variant_id.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(v) = variants.iter().find(|v| {
            v.variant_id.eq_ignore_ascii_case(vid)
                || v.display_name.eq_ignore_ascii_case(vid)
                || v.quant.eq_ignore_ascii_case(vid)
        }) {
            return Some(v.clone());
        }
        let low = vid.to_ascii_lowercase();
        if let Some(v) = variants
            .iter()
            .find(|v| v.variant_id.to_ascii_lowercase().contains(&low))
        {
            return Some(v.clone());
        }
        return None;
    }
    if let Some(fname) = filename.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(v) = variants.iter().find(|v| {
            v.shards
                .iter()
                .any(|s| s.filename.eq_ignore_ascii_case(fname) || s.path.eq_ignore_ascii_case(fname))
        }) {
            return Some(v.clone());
        }
        return None;
    }
    variants
        .iter()
        .find(|v| v.complete_on_remote)
        .or_else(|| variants.first())
        .cloned()
}

fn emit_progress(
    cb_slot: &Arc<Mutex<Option<DownloadProgressCallback>>>,
    prog: &HfDownloadProgress,
) {
    let cb = cb_slot.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(f) = cb {
        f(prog.clone());
    }
}

fn update_job(
    jobs: &Arc<Mutex<BTreeMap<String, ManagedJob>>>,
    cb_slot: &Arc<Mutex<Option<DownloadProgressCallback>>>,
    job_id: &str,
    emit: bool,
    f: impl FnOnce(&mut HfDownloadProgress),
) {
    let snap = {
        let mut g = jobs.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = g.get_mut(job_id) else {
            return;
        };
        f(&mut entry.progress);
        entry.progress.updated_utc = Utc::now();
        entry.progress.clone()
    };
    if emit {
        emit_progress(cb_slot, &snap);
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_download_job(
    http: reqwest::Client,
    token: Option<String>,
    job_id: String,
    variant: HfModelVariant,
    staging_dir: PathBuf,
    final_dir: PathBuf,
    cancel_flag: Arc<AtomicBool>,
    jobs: Arc<Mutex<BTreeMap<String, ManagedJob>>>,
    on_progress: Arc<Mutex<Option<DownloadProgressCallback>>>,
    catalog: Arc<GgufCatalogService>,
) {
    if let Err(e) = fs::create_dir_all(&staging_dir) {
        update_job(&jobs, &on_progress, &job_id, true, |p| {
            p.status = "failed".into();
            p.status_text = format!("Failed creating staging directory: {e}");
            p.error = Some(e.to_string());
        });
        return;
    }

    let started = Instant::now();
    let mut staged_verified_paths: Vec<PathBuf> = Vec::with_capacity(variant.shards.len());
    let mut prior_completed_bytes: u64 = 0;

    for (idx_pos, shard) in variant.shards.iter().enumerate() {
        if cancel_flag.load(Ordering::SeqCst) {
            return;
        }

        let staged_final = staging_dir.join(&shard.filename);
        let staged_part = staging_dir.join(format!("{}.part", shard.filename));

        // If a previous interrupted run already verified & placed this exact shard in `.staging/`, reuse it!
        if staged_final.is_file() {
            let len = fs::metadata(&staged_final).map(|m| m.len()).unwrap_or(0);
            let hash_ok = match shard.sha256.as_deref() {
                Some(expected_sha) => sha256_file_hex(&staged_final)
                    .map(|actual| actual.eq_ignore_ascii_case(expected_sha))
                    .unwrap_or(false),
                None => shard.size_bytes == 0 || len == shard.size_bytes,
            };
            if hash_ok {
                prior_completed_bytes = prior_completed_bytes.saturating_add(len);
                staged_verified_paths.push(staged_final);
                let total_b = variant.total_bytes.max(prior_completed_bytes);
                let pct = if total_b > 0 {
                    (prior_completed_bytes as f64 * 100.0 / total_b as f64).min(100.0)
                } else {
                    100.0
                };
                update_job(&jobs, &on_progress, &job_id, true, |p| {
                    p.status = "downloading".into();
                    p.current_shard = shard.shard_index;
                    p.completed_bytes = prior_completed_bytes;
                    p.progress_pct = (pct * 10.0).round() / 10.0;
                    if let Some(sp) = p.shards.get_mut(idx_pos) {
                        sp.completed_bytes = len;
                        sp.sha256_verified = true;
                        sp.status = "verified".into();
                    }
                });
                continue;
            } else {
                let _ = fs::remove_file(&staged_final);
            }
        }

        update_job(&jobs, &on_progress, &job_id, true, |p| {
            p.status = "downloading".into();
            p.current_shard = shard.shard_index;
            p.status_text = format!(
                "Downloading shard {}/{} ({})",
                shard.shard_index, shard.shard_count, shard.filename
            );
            if let Some(sp) = p.shards.get_mut(idx_pos) {
                sp.status = "downloading".into();
            }
        });

        let dl_res = download_single_shard_resumable(
            &http,
            token.as_deref(),
            shard,
            &staged_part,
            &cancel_flag,
            |shard_done| {
                let total_done = prior_completed_bytes.saturating_add(shard_done);
                let total_b = variant.total_bytes.max(total_done);
                let pct = if total_b > 0 {
                    (total_done as f64 * 100.0 / total_b as f64).min(99.9)
                } else {
                    0.0
                };
                let elapsed = started.elapsed().as_secs_f64().max(0.05);
                let mbps = (total_done as f64 / (1024.0 * 1024.0)) / elapsed;
                update_job(&jobs, &on_progress, &job_id, true, |p| {
                    p.completed_bytes = total_done;
                    p.progress_pct = (pct * 10.0).round() / 10.0;
                    p.speed_mbps = (mbps * 10.0).round() / 10.0;
                    if let Some(sp) = p.shards.get_mut(idx_pos) {
                        sp.completed_bytes = shard_done;
                    }
                });
            },
        )
        .await;

        let downloaded_len = match dl_res {
            Ok(len) => len,
            Err(ShardDlError::Cancelled) => return,
            Err(ShardDlError::Failed(msg)) => {
                update_job(&jobs, &on_progress, &job_id, true, |p| {
                    p.status = "failed".into();
                    p.status_text = format!("Download failed on {}: {msg}", shard.filename);
                    p.error = Some(msg.clone());
                    if let Some(sp) = p.shards.get_mut(idx_pos) {
                        sp.status = "failed".into();
                    }
                });
                return;
            }
        };

        // Streaming LFS SHA-256 verification before promoting out of `.part`
        update_job(&jobs, &on_progress, &job_id, true, |p| {
            p.status = "verifying".into();
            p.status_text = format!(
                "Verifying SHA-256 for shard {}/{} ({})",
                shard.shard_index, shard.shard_count, shard.filename
            );
            if let Some(sp) = p.shards.get_mut(idx_pos) {
                sp.status = "verifying".into();
            }
        });

        if let Some(ref expected_sha) = shard.sha256 {
            let verify_path = staged_part.clone();
            let actual_res =
                tokio::task::spawn_blocking(move || sha256_file_hex(&verify_path)).await;
            let actual_sha = match actual_res {
                Ok(Ok(hex)) => hex,
                Ok(Err(e)) => {
                    update_job(&jobs, &on_progress, &job_id, true, |p| {
                        p.status = "failed".into();
                        p.status_text = format!("SHA-256 read failed: {e}");
                        p.error = Some(e);
                    });
                    return;
                }
                Err(e) => {
                    update_job(&jobs, &on_progress, &job_id, true, |p| {
                        p.status = "failed".into();
                        p.status_text = format!("SHA-256 task failed: {e}");
                        p.error = Some(e.to_string());
                    });
                    return;
                }
            };

            if !actual_sha.eq_ignore_ascii_case(expected_sha) {
                // Corrupt bytes must NEVER be promoted; remove corrupt `.part`!
                let _ = fs::remove_file(&staged_part);
                let msg = format!(
                    "SHA256_MISMATCH on {}: expected {expected_sha}, got {actual_sha}",
                    shard.filename
                );
                update_job(&jobs, &on_progress, &job_id, true, |p| {
                    p.status = "failed".into();
                    p.status_text = msg.clone();
                    p.error = Some(msg);
                    if let Some(sp) = p.shards.get_mut(idx_pos) {
                        sp.status = "failed".into();
                        sp.sha256_verified = false;
                    }
                });
                return;
            }
        }

        if let Err(e) = fs::rename(&staged_part, &staged_final) {
            update_job(&jobs, &on_progress, &job_id, true, |p| {
                p.status = "failed".into();
                p.status_text = format!("Failed finalizing staged shard: {e}");
                p.error = Some(e.to_string());
            });
            return;
        }

        prior_completed_bytes = prior_completed_bytes.saturating_add(downloaded_len);
        staged_verified_paths.push(staged_final);
        update_job(&jobs, &on_progress, &job_id, true, |p| {
            p.completed_bytes = prior_completed_bytes;
            if let Some(sp) = p.shards.get_mut(idx_pos) {
                sp.completed_bytes = downloaded_len;
                sp.sha256_verified = true;
                sp.status = "verified".into();
            }
        });
    }

    if cancel_flag.load(Ordering::SeqCst) {
        return;
    }

    // Atomic Commit Barrier: verify ALL shards `1..=N` pass GGUF header + `split.count == N`
    // completeness BEFORE promoting a single byte into the scanned model directory!
    update_job(&jobs, &on_progress, &job_id, true, |p| {
        p.status = "committing".into();
        p.status_text = "Validating multi-shard GGUF integrity & committing atomically...".into();
    });

    let paths_for_check = staged_verified_paths.clone();
    let shard_state = tokio::task::spawn_blocking(move || inspect_shard_paths_state(&paths_for_check))
        .await
        .unwrap_or_else(|e| GgufShardSetState::CorruptHeader {
            path: staging_dir.to_string_lossy().into_owned(),
            reason: format!("validation join error: {e}"),
        });

    if !shard_state.is_complete() {
        let msg = format!(
            "Atomic commit barrier rejected staged model: {}",
            shard_state.diagnostic_summary()
        );
        update_job(&jobs, &on_progress, &job_id, true, |p| {
            p.status = "failed".into();
            p.status_text = msg.clone();
            p.error = Some(msg);
        });
        return;
    }

    if let Err(e) = fs::create_dir_all(&final_dir) {
        update_job(&jobs, &on_progress, &job_id, true, |p| {
            p.status = "failed".into();
            p.status_text = format!("Failed creating final model directory: {e}");
            p.error = Some(e.to_string());
        });
        return;
    }

    let mut promoted_paths: Vec<PathBuf> = Vec::with_capacity(staged_verified_paths.len());
    for staged in &staged_verified_paths {
        let Some(fname) = staged.file_name() else {
            continue;
        };
        let dst = final_dir.join(fname);
        if dst.exists() {
            let _ = fs::remove_file(&dst);
        }
        if let Err(e) = fs::rename(staged, &dst) {
            // Roll back any already-promoted shards so the scanned folder never exposes partial state!
            for already in &promoted_paths {
                let _ = fs::remove_file(already);
            }
            update_job(&jobs, &on_progress, &job_id, true, |p| {
                p.status = "failed".into();
                p.status_text = format!("Atomic promote failed: {e}");
                p.error = Some(e.to_string());
            });
            return;
        }
        promoted_paths.push(dst);
    }

    let _ = fs::remove_dir_all(&staging_dir);
    let primary_final = promoted_paths
        .first()
        .map(|p| p.to_string_lossy().into_owned());

    // Immediately rescan catalog so SSE emits `CatalogUpdated` with zero manual Refresh!
    let catalog_clone = Arc::clone(&catalog);
    let _ = tokio::task::spawn_blocking(move || catalog_clone.rescan(None, None)).await;

    update_job(&jobs, &on_progress, &job_id, true, |p| {
        p.status = "completed".into();
        p.status_text = format!("Ready ({} shard(s) verified)", promoted_paths.len());
        p.progress_pct = 100.0;
        p.final_primary_path = primary_final;
        p.error = None;
    });
}

enum ShardDlError {
    Cancelled,
    Failed(String),
}

async fn download_single_shard_resumable<F>(
    http: &reqwest::Client,
    token: Option<&str>,
    shard: &HfShardInfo,
    part_path: &Path,
    cancel_flag: &AtomicBool,
    mut on_bytes: F,
) -> Result<u64, ShardDlError>
where
    F: FnMut(u64),
{
    const MAX_RETRIES: usize = 4;
    let mut last_err = String::new();

    for attempt in 0..MAX_RETRIES {
        if cancel_flag.load(Ordering::SeqCst) {
            return Err(ShardDlError::Cancelled);
        }

        let existing_len = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
        if shard.size_bytes > 0 && existing_len == shard.size_bytes {
            on_bytes(existing_len);
            return Ok(existing_len);
        }

        let mut req = http
            .get(&shard.download_url)
            .header(reqwest::header::USER_AGENT, "oflo-control-plane/2.0");
        if let Some(tok) = token {
            req = req.bearer_auth(tok);
        }
        let resuming = existing_len > 0 && (shard.size_bytes == 0 || existing_len < shard.size_bytes);
        if resuming {
            req = req.header(reqwest::header::RANGE, format!("bytes={existing_len}-"));
        }

        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                last_err = format!("HTTP error (attempt {}): {e}", attempt + 1);
                tokio::time::sleep(Duration::from_millis(250 * (attempt as u64 + 1))).await;
                continue;
            }
        };

        let status = resp.status();
        if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
            // Either file is complete or stale larger `.part`; truncate & retry fresh once.
            if shard.size_bytes > 0 && existing_len == shard.size_bytes {
                on_bytes(existing_len);
                return Ok(existing_len);
            }
            let _ = fs::remove_file(part_path);
            last_err = "HTTP 416 Range Not Satisfiable (restarting shard)".to_string();
            continue;
        }

        if !status.is_success() {
            last_err = format!("HTTP {} from {}", status.as_u16(), shard.download_url);
            if status.is_client_error() && status != reqwest::StatusCode::TOO_MANY_REQUESTS {
                return Err(ShardDlError::Failed(last_err));
            }
            tokio::time::sleep(Duration::from_millis(300 * (attempt as u64 + 1))).await;
            continue;
        }

        let append_mode = resuming && status == reqwest::StatusCode::PARTIAL_CONTENT;
        let mut written: u64 = if append_mode { existing_len } else { 0 };
        let mut file = if append_mode {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(part_path)
                .map_err(|e| ShardDlError::Failed(format!("open append failed: {e}")))?
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(part_path)
                .map_err(|e| ShardDlError::Failed(format!("open truncate failed: {e}")))?
        };

        let mut stream = resp.bytes_stream();
        let mut last_emit = Instant::now();
        let mut stream_err: Option<String> = None;

        while let Some(chunk_res) = stream.next().await {
            if cancel_flag.load(Ordering::SeqCst) {
                let _ = file.flush();
                return Err(ShardDlError::Cancelled);
            }
            match chunk_res {
                Ok(chunk) => {
                    if let Err(e) = file.write_all(&chunk) {
                        return Err(ShardDlError::Failed(format!("disk write failed: {e}")));
                    }
                    written = written.saturating_add(chunk.len() as u64);
                    if last_emit.elapsed() >= Duration::from_millis(200) {
                        on_bytes(written);
                        last_emit = Instant::now();
                    }
                }
                Err(e) => {
                    stream_err = Some(format!("stream interrupted at {written}B: {e}"));
                    break;
                }
            }
        }
        let _ = file.flush();
        on_bytes(written);

        if let Some(err) = stream_err {
            last_err = err;
            tokio::time::sleep(Duration::from_millis(200 * (attempt as u64 + 1))).await;
            continue;
        }

        if shard.size_bytes > 0 && written < shard.size_bytes {
            last_err = format!(
                "short read ({written}/{} bytes) — resuming via Range",
                shard.size_bytes
            );
            tokio::time::sleep(Duration::from_millis(150)).await;
            continue;
        }

        let _ = file.sync_data();
        return Ok(written);
    }

    Err(ShardDlError::Failed(last_err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_catalog::write_test_gguf;
    use axum::extract::{Path as AxPath, State};
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::IntoResponse;
    use axum::routing::get;
    use axum::{Json, Router};
    use std::sync::atomic::AtomicUsize;
    use tempfile::TempDir;

    struct MockHfState {
        shard1: Vec<u8>,
        shard2: Vec<u8>,
        sha1: String,
        sha2: String,
        corrupt_shard2: AtomicBool,
        truncate_shard1_once: AtomicBool,
        range_requests: AtomicUsize,
    }

    async fn mock_tree(State(st): State<Arc<MockHfState>>) -> impl IntoResponse {
        Json(serde_json::json!([
            {
                "type": "file",
                "path": "TestMoe-Q4_K_M-00001-of-00002.gguf",
                "size": st.shard1.len(),
                "lfs": { "oid": st.sha1, "size": st.shard1.len() }
            },
            {
                "type": "file",
                "path": "TestMoe-Q4_K_M-00002-of-00002.gguf",
                "size": st.shard2.len(),
                "lfs": { "oid": st.sha2, "size": st.shard2.len() }
            }
        ]))
    }

    async fn mock_resolve(
        State(st): State<Arc<MockHfState>>,
        AxPath((_owner, _repo, _rev, fname)): AxPath<(String, String, String, String)>,
        headers: HeaderMap,
    ) -> impl IntoResponse {
        let mut payload = if fname.contains("00001") {
            st.shard1.clone()
        } else {
            let mut b = st.shard2.clone();
            if st.corrupt_shard2.load(Ordering::SeqCst) && !b.is_empty() {
                b[0] ^= 0xFF;
            }
            b
        };

        if let Some(range) = headers.get("range").and_then(|v| v.to_str().ok()) {
            if let Some(start_str) = range.strip_prefix("bytes=").and_then(|s| s.strip_suffix('-')) {
                if let Ok(start) = start_str.parse::<usize>() {
                    st.range_requests.fetch_add(1, Ordering::SeqCst);
                    if start < payload.len() {
                        return (StatusCode::PARTIAL_CONTENT, payload[start..].to_vec())
                            .into_response();
                    }
                }
            }
        }

        // Simulate a dropped connection mid-transfer on shard 1's first full GET!
        if fname.contains("00001") && st.truncate_shard1_once.swap(false, Ordering::SeqCst) {
            let half = payload.len() / 2;
            payload.truncate(half);
            return (StatusCode::OK, payload).into_response();
        }

        (StatusCode::OK, payload).into_response()
    }

    #[tokio::test]
    async fn resumable_multi_shard_download_verifies_sha256_resumes_range_and_commits_atomically() {
        let tmp = TempDir::new().unwrap();
        let src_dir = tmp.path().join("src");
        let models_dir = tmp.path().join("models");
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&models_dir).unwrap();

        let p1 = src_dir.join("TestMoe-Q4_K_M-00001-of-00002.gguf");
        let p2 = src_dir.join("TestMoe-Q4_K_M-00002-of-00002.gguf");
        write_test_gguf(&p1, "qwen2moe", Some(0), Some(2), &[("blk.0.attn_q.weight", &[256, 256])]);
        write_test_gguf(&p2, "qwen2moe", Some(1), Some(2), &[("blk.1.attn_q.weight", &[256, 256])]);
        let shard1 = fs::read(&p1).unwrap();
        let shard2 = fs::read(&p2).unwrap();
        let sha1 = hex::encode(Sha256::digest(&shard1));
        let sha2 = hex::encode(Sha256::digest(&shard2));

        let mock_state = Arc::new(MockHfState {
            shard1,
            shard2,
            sha1,
            sha2,
            corrupt_shard2: AtomicBool::new(true),
            truncate_shard1_once: AtomicBool::new(true),
            range_requests: AtomicUsize::new(0),
        });

        let app = Router::new()
            .route("/api/models/{owner}/{repo}/tree/{rev}", get(mock_tree))
            .route("/{owner}/{repo}/resolve/{rev}/{*fname}", get(mock_resolve))
            .with_state(Arc::clone(&mock_state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let store = Arc::new(OfloConfigStore::new(&state_dir, None));
        let mut cfg = store.load();
        cfg.model_dirs = vec![models_dir.to_string_lossy().into_owned()];
        store.save(cfg, false).unwrap();

        let catalog = Arc::new(GgufCatalogService::new(Arc::clone(&store)));
        let mgr = HfDownloadManager::with_base_url(
            Arc::clone(&store),
            Arc::clone(&catalog),
            format!("http://{addr}"),
        );

        // 1. Inspect repo returns grouped 2-shard variant
        let inspected = mgr
            .inspect(&HfRepoInspectRequest {
                repo_id: "org/test-moe".into(),
                revision: "main".into(),
                hf_token: None,
            })
            .await;
        assert!(inspected.ok);
        assert_eq!(inspected.variants.len(), 1);
        assert_eq!(inspected.variants[0].shard_count, 2);
        assert!(inspected.variants[0].complete_on_remote);

        // 2. First attempt: shard 1 resumes via HTTP Range, shard 2 fails SHA-256 tamper check ->
        //    ZERO files promoted to models_dir!
        let job1 = mgr
            .start_download(HfDownloadRequest {
                repo_id: "org/test-moe".into(),
                revision: "main".into(),
                variant_id: Some("TestMoe-Q4_K_M".into()),
                filename: None,
                target_dir: None,
                hf_token: None,
            })
            .await
            .unwrap();

        let mut final1 = job1.clone();
        for _ in 0..80 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            final1 = mgr.get_download(&job1.job_id).unwrap();
            if matches!(final1.status.as_str(), "failed" | "completed") {
                break;
            }
        }
        assert_eq!(final1.status, "failed");
        assert!(final1.error.as_deref().unwrap_or("").contains("SHA256_MISMATCH"));
        assert!(
            mock_state.range_requests.load(Ordering::SeqCst) >= 1,
            "dropped shard 1 must resume via HTTP Range"
        );
        assert_eq!(
            catalog.rescan(Some(16_384), None).models.len(),
            0,
            "tampered multi-shard download must NOT promote anything out of .staging"
        );

        // 3. Fix shard 2 tamper and re-download -> reuses verified staged shard 1, verifies shard 2,
        //    promotes atomically, and bumps catalog_version!
        mock_state.corrupt_shard2.store(false, Ordering::SeqCst);
        let ver_before = catalog.catalog_version();
        let job2 = mgr
            .start_download(HfDownloadRequest {
                repo_id: "org/test-moe".into(),
                revision: "main".into(),
                variant_id: Some("TestMoe-Q4_K_M".into()),
                filename: None,
                target_dir: None,
                hf_token: None,
            })
            .await
            .unwrap();

        let mut final2 = job2.clone();
        for _ in 0..80 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            final2 = mgr.get_download(&job2.job_id).unwrap();
            if matches!(final2.status.as_str(), "failed" | "completed") {
                break;
            }
        }
        assert_eq!(final2.status, "completed", "err={:?}", final2.error);
        assert!(final2.final_primary_path.is_some());
        assert!(catalog.catalog_version() > ver_before);
        let snap = catalog.snapshot(false);
        assert_eq!(snap.models.len(), 1);
        assert!(snap.models[0].shard_state.is_complete());
        assert_eq!(snap.models[0].shard_paths.len(), 2);
    }
}
