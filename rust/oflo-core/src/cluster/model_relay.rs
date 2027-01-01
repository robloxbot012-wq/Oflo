use axum::body::Body;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use chrono::{DateTime, Utc};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tokio::io::{AsyncReadExt, AsyncSeekExt};

pub const STREAM_CHUNK_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFileEntry {
    pub index: usize,
    pub relative_path: String,
    pub byte_length: u64,
    pub sha256: String,
    #[serde(skip)]
    pub local_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelManifest {
    pub digest: String,
    pub model_tag: String,
    pub format: String,
    pub total_bytes: u64,
    pub files: Vec<ModelFileEntry>,
    pub registered_utc: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingBundleManifest {
    pub version_sha256: String,
    pub byte_length: u64,
    pub file_count: usize,
    pub files: Vec<String>,
    pub created_utc: DateTime<Utc>,
    #[serde(default)]
    pub pip_wheel_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EngineBundleManifest {
    pub version_sha256: String,
    pub byte_length: u64,
    pub files: Vec<String>,
    pub has_rpc_server: bool,
    pub has_llama_server: bool,
    pub built_utc: String,
}

impl EngineBundleManifest {
    /// True when this engine bundle includes native Oflo v8 `oflo-engine.exe`.
    pub fn has_oflo_v8_engine(&self) -> bool {
        self.files.iter().any(|f| is_oflo_engine_exe_name(f))
    }

    /// True when this engine bundle includes native Oflo v8 `oflo-rpc.exe`.
    pub fn has_oflo_v8_rpc(&self) -> bool {
        self.files
            .iter()
            .any(|f| f.eq_ignore_ascii_case("oflo-rpc.exe") || f.eq_ignore_ascii_case("oflo-rpc"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RangeError {
    Malformed,
    Unsatisfiable,
}

pub fn parse_http_range(header_val: &str, total_len: u64) -> Result<(u64, u64), RangeError> {
    if total_len == 0 { return Err(RangeError::Unsatisfiable); }
    let spec = header_val.trim()
        .strip_prefix("bytes=").or_else(|| header_val.trim().strip_prefix("BYTES="))
        .ok_or(RangeError::Malformed)?.trim();
    if spec.contains(',') { return Err(RangeError::Malformed); }
    let (s_str, e_str) = spec.split_once('-').ok_or(RangeError::Malformed)?;
    if s_str.trim().is_empty() {
        let suf: u64 = e_str.trim().parse().map_err(|_| RangeError::Malformed)?;
        if suf == 0 { return Err(RangeError::Unsatisfiable); }
        return Ok((total_len.saturating_sub(suf), total_len - 1));
    }
    let start: u64 = s_str.trim().parse().map_err(|_| RangeError::Malformed)?;
    if start >= total_len { return Err(RangeError::Unsatisfiable); }
    let end = if e_str.trim().is_empty() { total_len - 1 } else {
        let p: u64 = e_str.trim().parse().map_err(|_| RangeError::Malformed)?;
        if p < start { return Err(RangeError::Unsatisfiable); }
        p.min(total_len - 1)
    };
    Ok((start, end))
}

pub fn streaming_file_sha256(path: &Path) -> io::Result<(String, u64)> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((hex::encode(hasher.finalize()), total))
}

pub async fn stream_file_response(
    path: PathBuf,
    expected_sha256: Option<String>,
    range_header: Option<&str>,
    content_type: &'static str,
) -> Response {
    let meta = match tokio::fs::metadata(&path).await {
        Ok(m) if m.is_file() => m,
        Ok(_) => return (StatusCode::NOT_FOUND, axum::Json(serde_json::json!({ "ok": false, "error": "not_a_file" }))).into_response(),
        Err(e) => return (StatusCode::NOT_FOUND, axum::Json(serde_json::json!({ "ok": false, "error": e.to_string() }))).into_response(),
    };
    let total_len = meta.len();
    let (status, start, end) = match range_header {
        Some(rh) if !rh.trim().is_empty() => match parse_http_range(rh, total_len) {
            Ok((s, e)) => (StatusCode::PARTIAL_CONTENT, s, e),
            Err(RangeError::Unsatisfiable) => {
                let mut resp = StatusCode::RANGE_NOT_SATISFIABLE.into_response();
                if let Ok(v) = HeaderValue::from_str(&format!("bytes */{total_len}")) {
                    resp.headers_mut().insert(header::CONTENT_RANGE, v);
                }
                return resp;
            }
            Err(RangeError::Malformed) => return (StatusCode::BAD_REQUEST, axum::Json(serde_json::json!({ "ok": false, "error": "malformed_range_header" }))).into_response(),
        },
        _ => (StatusCode::OK, 0, total_len.saturating_sub(1)),
    };
    let content_len = if total_len == 0 { 0 } else { (end - start) + 1 };
    let mut file = match tokio::fs::File::open(&path).await {
        Ok(f) => f,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, axum::Json(serde_json::json!({ "ok": false, "error": e.to_string() }))).into_response(),
    };
    if start > 0 {
        if let Err(e) = file.seek(io::SeekFrom::Start(start)).await {
            return (StatusCode::INTERNAL_SERVER_ERROR, axum::Json(serde_json::json!({ "ok": false, "error": e.to_string() }))).into_response();
        }
    }
    const RESPONSE_CHUNK_BYTES: usize = 1024 * 1024;
    let body_stream = stream::unfold((file, content_len), |(mut f, rem)| async move {
        if rem == 0 {
            return None;
        }
        let to_read = (rem as usize).min(RESPONSE_CHUNK_BYTES);
        let mut buf = Vec::with_capacity(to_read);
        match (&mut f).take(to_read as u64).read_buf(&mut buf).await {
            Ok(0) => None,
            Ok(n) => Some((Ok::<Vec<u8>, io::Error>(buf), (f, rem - n as u64))),
            Err(e) => Some((Err(e), (f, 0))),
        }
    });
    let mut resp = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, content_type)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::CONTENT_LENGTH, content_len.to_string())
        .header(header::CACHE_CONTROL, "immutable")
        .body(Body::from_stream(body_stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    if status == StatusCode::PARTIAL_CONTENT {
        if let Ok(cr) = HeaderValue::from_str(&format!("bytes {start}-{end}/{total_len}")) { resp.headers_mut().insert(header::CONTENT_RANGE, cr); }
    }
    if let Some(sha) = expected_sha256 {
        if let Ok(v) = HeaderValue::from_str(&sha) { resp.headers_mut().insert("X-Oflo-Sha256", v); }
    }
    resp
}

pub struct ModelRelayStore {
    cache_dir: PathBuf,
    models: Mutex<BTreeMap<String, ModelManifest>>,
    training_bundle: Mutex<Option<(TrainingBundleManifest, PathBuf)>>,
    engine_bundle: Mutex<Option<(EngineBundleManifest, PathBuf)>>,
    pip_wheel_dir: Mutex<Option<PathBuf>>,
}

impl ModelRelayStore {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            models: Mutex::new(BTreeMap::new()),
            training_bundle: Mutex::new(None),
            engine_bundle: Mutex::new(None),
            pip_wheel_dir: Mutex::new(None),
        }
    }

    pub fn set_pip_wheel_dir(&self, dir: Option<PathBuf>) {
        *self.pip_wheel_dir.lock().unwrap_or_else(|e| e.into_inner()) = dir;
    }

    pub fn register_model_paths(
        &self,
        model_tag: &str,
        explicit_digest: Option<&str>,
        format: &str,
        paths: &[(String, PathBuf)],
    ) -> io::Result<ModelManifest> {
        let mut entries = Vec::with_capacity(paths.len());
        let mut combined_hasher = Sha256::new();
        let mut total_bytes = 0u64;
        for (idx, (rel_path, abs_path)) in paths.iter().enumerate() {
            let (sha, len) = streaming_file_sha256(abs_path)?;
            combined_hasher.update(rel_path.as_bytes());
            combined_hasher.update(sha.as_bytes());
            total_bytes += len;
            entries.push(ModelFileEntry {
                index: idx, relative_path: rel_path.clone(), byte_length: len, sha256: sha, local_path: abs_path.clone(),
            });
        }
        let digest = explicit_digest.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty())
            .unwrap_or_else(|| hex::encode(combined_hasher.finalize()));
        let manifest = ModelManifest {
            digest: digest.clone(), model_tag: model_tag.to_string(), format: format.to_string(),
            total_bytes, files: entries, registered_utc: Utc::now(),
        };
        self.models.lock().unwrap_or_else(|e| e.into_inner()).insert(digest, manifest.clone());
        Ok(manifest)
    }

    pub fn register_hf_model_dir(&self, model_tag: &str, explicit_digest: Option<&str>, dir: &Path) -> io::Result<ModelManifest> {
        let mut collected = Vec::new();
        collect_dir_files_sorted(dir, dir, &mut collected)?;
        self.register_model_paths(model_tag, explicit_digest, "hf_safetensors", &collected)
    }

    /// Registers an explicit list of local GGUF shard paths cleanly under `model_tag`.
    pub fn register_gguf_shards(
        &self,
        model_tag: &str,
        explicit_digest: Option<&str>,
        shard_paths: &[PathBuf],
    ) -> io::Result<ModelManifest> {
        let pairs: Vec<(String, PathBuf)> = shard_paths
            .iter()
            .filter(|p| p.is_file())
            .enumerate()
            .map(|(i, p)| {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| format!("shard-{i}.gguf"));
                (name, p.clone())
            })
            .collect();
        if pairs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "No existing local GGUF shard files found to register",
            ));
        }
        self.register_model_paths(model_tag, explicit_digest, "gguf", &pairs)
    }

    /// Discovers and registers local training GGUF shards from `training_dir` (`config.json`'s
    /// `base_gguf_shards` / `local_gguf_shard1`, or `training_dir/base-gguf/*.gguf`).
    pub fn register_training_gguf_dir(
        &self,
        model_tag: &str,
        explicit_digest: Option<&str>,
        training_dir: &Path,
    ) -> io::Result<Option<ModelManifest>> {
        let shards = discover_local_training_gguf_shards(training_dir);
        if shards.is_empty() {
            return Ok(None);
        }
        let manifest = self.register_gguf_shards(model_tag, explicit_digest, &shards)?;
        Ok(Some(manifest))
    }

    pub fn get_model_manifest(&self, digest: &str) -> Option<ModelManifest> {
        self.models.lock().unwrap_or_else(|e| e.into_inner()).get(&digest.trim().to_ascii_lowercase()).cloned()
    }

    pub fn get_model_file(&self, digest: &str, index: usize) -> Option<ModelFileEntry> {
        self.models.lock().unwrap_or_else(|e| e.into_inner())
            .get(&digest.trim().to_ascii_lowercase())
            .and_then(|m| m.files.get(index).cloned())
    }

    pub fn list_digests(&self) -> Vec<String> {
        self.models.lock().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect()
    }

    pub fn build_training_bundle(&self, source_dir: &Path) -> io::Result<TrainingBundleManifest> {
        fs::create_dir_all(&self.cache_dir)?;
        let mut rel_files = Vec::new();
        collect_training_bundle_files(source_dir, source_dir, &mut rel_files)?;
        let archive_path = self.cache_dir.join("training-bundle.tar");
        let tmp_path = self.cache_dir.join("training-bundle.tar.tmp");
        write_ustar_archive(&tmp_path, &rel_files)?;
        let (sha256, byte_length) = streaming_file_sha256(&tmp_path)?;
        if archive_path.exists() { let _ = fs::remove_file(&archive_path); }
        fs::rename(&tmp_path, &archive_path)?;
        let pip_wheel_count = self.pip_wheel_dir.lock().unwrap_or_else(|e| e.into_inner())
            .as_ref().and_then(|d| fs::read_dir(d).ok())
            .map(|rd| rd.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "whl")).count())
            .unwrap_or(0);
        let manifest = TrainingBundleManifest {
            version_sha256: sha256, byte_length, file_count: rel_files.len(),
            files: rel_files.into_iter().map(|(r, _)| r).collect(),
            created_utc: Utc::now(), pip_wheel_count,
        };
        *self.training_bundle.lock().unwrap_or_else(|e| e.into_inner()) = Some((manifest.clone(), archive_path));
        Ok(manifest)
    }

    pub fn get_training_bundle_manifest(&self) -> Option<TrainingBundleManifest> {
        self.training_bundle.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(m, _)| m.clone())
    }

    pub fn get_training_bundle_archive(&self) -> Option<(String, PathBuf)> {
        self.training_bundle.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(m, p)| (m.version_sha256.clone(), p.clone()))
    }

    /// Searches `search_dirs` (and `<dir>/bin`, `<dir>/v8`) for the first directory containing
    /// native `oflo-rpc.exe` or `oflo-engine.exe`, stream-packages those executables plus all
    /// companion `*.dll` files into `<cache_dir>/engine-bundle.tar`, computes its streaming
    /// SHA-256, and caches the resulting manifest and archive path.
    pub fn build_or_refresh_engine_bundle(
        &self,
        search_dirs: &[PathBuf],
    ) -> Result<EngineBundleManifest, String> {
        let Some(engine_dir) = find_engine_binary_dir(search_dirs) else {
            return Err("no_engine_binaries_found".to_string());
        };
        let bundle_files = collect_engine_bundle_files(&engine_dir)
            .map_err(|e| format!("Failed scanning engine directory '{}': {e}", engine_dir.display()))?;
        let has_rpc_server = bundle_files.iter().any(|(name, _)| is_rpc_server_exe_name(name));
        let has_llama_server = bundle_files.iter().any(|(name, _)| is_llama_server_exe_name(name));
        let has_oflo_engine = bundle_files.iter().any(|(name, _)| is_oflo_engine_exe_name(name));
        if !has_rpc_server && !has_llama_server && !has_oflo_engine {
            return Err("no_engine_binaries_found".to_string());
        }

        fs::create_dir_all(&self.cache_dir)
            .map_err(|e| format!("Failed creating engine bundle cache dir: {e}"))?;
        let archive_path = self.cache_dir.join("engine-bundle.tar");
        let tmp_path = self
            .cache_dir
            .join(format!("engine-bundle.tar.tmp-{}", uuid::Uuid::new_v4().simple()));

        if let Err(e) = write_ustar_archive(&tmp_path, &bundle_files) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("Failed writing engine-bundle.tar: {e}"));
        }
        let (sha256, byte_length) = match streaming_file_sha256(&tmp_path) {
            Ok(v) => v,
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(format!("Failed hashing engine-bundle.tar: {e}"));
            }
        };
        if archive_path.exists() {
            let _ = fs::remove_file(&archive_path);
        }
        if let Err(e) = fs::rename(&tmp_path, &archive_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("Failed committing engine-bundle.tar: {e}"));
        }

        let manifest = EngineBundleManifest {
            version_sha256: sha256,
            byte_length,
            files: bundle_files.into_iter().map(|(name, _)| name).collect(),
            has_rpc_server,
            has_llama_server,
            built_utc: Utc::now().to_rfc3339(),
        };
        *self.engine_bundle.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((manifest.clone(), archive_path));
        Ok(manifest)
    }

    pub fn get_engine_bundle_manifest(&self) -> Option<EngineBundleManifest> {
        self.engine_bundle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|(m, _)| m.clone())
    }

    pub fn get_engine_bundle_archive(&self) -> Option<(PathBuf, EngineBundleManifest)> {
        self.engine_bundle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|(_, p)| p.is_file())
            .map(|(m, p)| (p.clone(), m.clone()))
    }
}

/// Expands `%VAR%` environment placeholders (such as `%USERPROFILE%`) inside Windows training config paths.
pub fn expand_env_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return PathBuf::new();
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut rest = trimmed;
    while let Some(start) = rest.find('%') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        if let Some(end) = after.find('%') {
            let var_name = &after[..end];
            if !var_name.is_empty() {
                if let Ok(val) = std::env::var(var_name) {
                    out.push_str(&val);
                } else {
                    out.push('%');
                    out.push_str(var_name);
                    out.push('%');
                }
            }
            rest = &after[end + 1..];
        } else {
            out.push('%');
            rest = after;
            break;
        }
    }
    out.push_str(rest);
    PathBuf::from(out)
}

/// Discovers local training GGUF shards from:
/// 1. `{training_dir}/config.json` -> `base_gguf_shards` (array of paths)
/// 2. `{training_dir}/config.json` -> `local_gguf_shard1` (+ sibling split shards in the same folder)
/// 3. `{training_dir}/base-gguf/*.gguf` (sorted)
pub fn discover_local_training_gguf_shards(training_dir: &Path) -> Vec<PathBuf> {
    fn push_unique(found: &mut Vec<PathBuf>, p: PathBuf) {
        if p.is_file() && !found.iter().any(|x| x == &p) {
            found.push(p);
        }
    }

    let mut found: Vec<PathBuf> = Vec::new();
    let cfg_path = training_dir.join("config.json");
    if let Ok(raw) = fs::read_to_string(&cfg_path) {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw.trim_start_matches('\u{feff}')) {
            if let Some(arr) = val.get("base_gguf_shards").and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        push_unique(&mut found, expand_env_path(s));
                    }
                }
            }
            if found.is_empty() {
                if let Some(s1) = val.get("local_gguf_shard1").and_then(|v| v.as_str()) {
                    let p1 = expand_env_path(s1);
                    if p1.is_file() {
                        if let (Some(parent), Some(fname)) = (p1.parent(), p1.file_name().and_then(|n| n.to_str())) {
                            if let Some(prefix_idx) = fname.find("-00001-of-") {
                                let prefix = &fname[..prefix_idx];
                                if let Ok(rd) = fs::read_dir(parent) {
                                    let mut siblings: Vec<PathBuf> = rd
                                        .flatten()
                                        .map(|e| e.path())
                                        .filter(|p| {
                                            p.is_file()
                                                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                                                && p.file_name()
                                                    .and_then(|n| n.to_str())
                                                    .is_some_and(|n| n.starts_with(prefix))
                                        })
                                        .collect();
                                    siblings.sort();
                                    for sib in siblings {
                                        push_unique(&mut found, sib);
                                    }
                                }
                            }
                        }
                        push_unique(&mut found, p1);
                    }
                }
            }
        }
    }

    if found.is_empty() {
        let base_gguf_dir = training_dir.join("base-gguf");
        if base_gguf_dir.is_dir() {
            if let Ok(rd) = fs::read_dir(&base_gguf_dir) {
                let mut ggufs: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_file()
                            && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    })
                    .collect();
                ggufs.sort();
                for g in ggufs {
                    push_unique(&mut found, g);
                }
            }
        }
    }

    found
}

fn collect_dir_files_sorted(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> io::Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        if path.is_dir() { collect_dir_files_sorted(root, &path, out)?; }
        else if path.is_file() {
            let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}

fn collect_training_bundle_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> io::Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if matches!(
            name,
            ".venv" | "venv" | "__pycache__" | ".git" | "checkpoints" | "runs" | "state" | "models" | "target" | "tests" | "logs"
        ) {
            continue;
        }
        let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        if rel.contains("/tools/tools/") || rel == "tools/tools" {
            continue;
        }
        if path.is_dir() {
            collect_training_bundle_files(root, &path, out)?;
        } else if path.is_file() {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            let is_benchmark_jsonl = rel.starts_with("benchmarks/") && ext == "jsonl";
            if is_benchmark_jsonl || matches!(ext.as_str(), "py" | "ps1" | "txt" | "json" | "toml" | "cfg" | "md") {
                out.push((rel, path));
            }
        }
    }
    Ok(())
}

const USTAR_MAX_FILE_SIZE: u64 = 0o77_777_777_777; // 8 GiB - 1 (11 octal digits)

fn is_rpc_server_exe_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("oflo-rpc.exe")
}

fn is_llama_server_exe_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("oflo-engine.exe")
}

fn is_oflo_engine_exe_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("oflo-engine.exe")
}

fn is_engine_executable_name(name: &str) -> bool {
    is_rpc_server_exe_name(name)
        || is_oflo_engine_exe_name(name)
        || name.eq_ignore_ascii_case("jstack-router.exe")
}

fn is_companion_dll_name(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
}

fn dir_contains_engine_binary(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if is_engine_executable_name(name) {
                return true;
            }
        }
    }
    false
}

fn find_engine_binary_dir(search_dirs: &[PathBuf]) -> Option<PathBuf> {
    for raw_dir in search_dirs {
        if raw_dir.as_os_str().is_empty() {
            continue;
        }
        let raw_lossy = raw_dir.to_string_lossy();
        let dir = if raw_lossy.contains('%') {
            expand_env_path(&raw_lossy)
        } else {
            raw_dir.clone()
        };
        if dir.as_os_str().is_empty() {
            continue;
        }
        for candidate in [dir.clone(), dir.join("bin"), dir.join("v8")] {
            if dir_contains_engine_binary(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

fn collect_engine_bundle_files(dir: &Path) -> io::Result<Vec<(String, PathBuf)>> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if is_engine_executable_name(name) || is_companion_dll_name(name) {
            entries.push((name.to_string(), path));
        }
    }
    entries.sort_by(|a, b| {
        a.0.to_ascii_lowercase()
            .cmp(&b.0.to_ascii_lowercase())
            .then_with(|| a.0.cmp(&b.0))
    });
    Ok(entries)
}

fn encode_ustar_size_octal(size: u64, rel_name: &str) -> io::Result<[u8; 12]> {
    if size > USTAR_MAX_FILE_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "File '{rel_name}' ({size} bytes) exceeds ustar 11-digit octal limit ({USTAR_MAX_FILE_SIZE} bytes)"
            ),
        ));
    }
    let size_oct = format!("{size:011o}\0");
    let mut out = [0u8; 12];
    out.copy_from_slice(size_oct.as_bytes());
    Ok(out)
}

fn decode_ustar_size_octal(field: &[u8]) -> io::Result<u64> {
    let before_nul = field.split(|&b| b == 0).next().unwrap_or(&[]);
    let raw = std::str::from_utf8(before_nul)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Invalid UTF-8 in ustar size field"))?
        .trim();
    if raw.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(raw, 8).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid octal size '{raw}' in ustar header: {e}"),
        )
    })
}

pub fn write_ustar_archive(dest: &Path, files: &[(String, PathBuf)]) -> io::Result<()> {
    let mut out = BufWriter::with_capacity(STREAM_CHUNK_BYTES, File::create(dest)?);
    let mut copy_buf = vec![0u8; STREAM_CHUNK_BYTES];
    for (rel_name, abs_path) in files {
        let size = fs::metadata(abs_path)?.len();
        let size_field = encode_ustar_size_octal(size, rel_name)?;
        let mut header = [0u8; 512];
        let nb = rel_name.as_bytes();
        header[..nb.len().min(100)].copy_from_slice(&nb[..nb.len().min(100)]);
        header[100..108].copy_from_slice(b"0000644\0");
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        header[124..136].copy_from_slice(&size_field);
        header[136..148].copy_from_slice(b"00000000000\0");
        header[148..156].copy_from_slice(b"        ");
        header[156] = b'0';
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        let chksum: u32 = header.iter().map(|&b| b as u32).sum();
        header[148..156].copy_from_slice(format!("{chksum:06o}\0 ").as_bytes());
        out.write_all(&header)?;
        let mut src = File::open(abs_path)?;
        let mut written = 0u64;
        loop {
            let n = src.read(&mut copy_buf)?;
            if n == 0 { break; }
            out.write_all(&copy_buf[..n])?;
            written += n as u64;
        }
        if written != size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("File '{rel_name}' changed size during archiving (expected {size}, wrote {written})"),
            ));
        }
        let rem = (written % 512) as usize;
        if rem > 0 { out.write_all(&[0u8; 512][..(512 - rem)])?; }
    }
    out.write_all(&[0u8; 1024])?;
    out.flush()?;
    Ok(())
}

pub fn extract_ustar_archive(archive_path: &Path, dest_dir: &Path) -> io::Result<Vec<PathBuf>> {
    fs::create_dir_all(dest_dir)?;
    let mut f = BufReader::with_capacity(STREAM_CHUNK_BYTES, File::open(archive_path)?);
    let mut extracted = Vec::new();
    let mut header = [0u8; 512];
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        match f.read_exact(&mut header) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        if header.iter().all(|&b| b == 0) { break; }
        let name_end = header[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let rel_name = std::str::from_utf8(&header[..name_end]).unwrap_or("").trim();
        let file_size = decode_ustar_size_octal(&header[124..136])?;
        if rel_name.is_empty() || rel_name.contains("..") || rel_name.starts_with('/') || rel_name.starts_with('\\') || rel_name.contains(':') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Unsafe tar entry path: '{rel_name}'")));
        }
        let target = dest_dir.join(rel_name.replace('/', std::path::MAIN_SEPARATOR_STR));
        if let Some(parent) = target.parent() { fs::create_dir_all(parent)?; }
        let mut out = BufWriter::with_capacity(
            file_size.min(64 * 1024) as usize,
            File::create(&target)?,
        );
        let mut remaining = file_size;
        while remaining > 0 {
            let chunk = remaining.min(buf.len() as u64) as usize;
            f.read_exact(&mut buf[..chunk])?;
            out.write_all(&buf[..chunk])?;
            remaining -= chunk as u64;
        }
        out.flush()?;
        extracted.push(target);
        let rem = (file_size % 512) as usize;
        if rem > 0 { let mut pad = [0u8; 512]; f.read_exact(&mut pad[..(512 - rem)])?; }
    }
    Ok(extracted)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CachedModelEntry {
    pub digest: String,
    pub model_tag: String,
    pub total_bytes: u64,
    pub last_accessed_utc: DateTime<Utc>,
    pub local_dir: PathBuf,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CacheIndexFile {
    entries: BTreeMap<String, CachedModelEntry>,
}

pub struct ModelCacheManager {
    root_dir: PathBuf,
    cap_bytes: u64,
    index: Mutex<CacheIndexFile>,
}

impl ModelCacheManager {
    pub fn compute_effective_cap_bytes(configured_cap_gb: u64, free_disk_bytes: u64) -> u64 {
        let cfg_bytes = configured_cap_gb.max(1).saturating_mul(1024 * 1024 * 1024);
        let pct_free = ((free_disk_bytes as f64) * 0.65) as u64;
        if free_disk_bytes == 0 { cfg_bytes } else { cfg_bytes.min(pct_free.max(1024 * 1024)) }
    }

    pub fn new(root_dir: impl Into<PathBuf>, cap_bytes: u64) -> Self {
        let root_dir = root_dir.into();
        let index = fs::read_to_string(root_dir.join("cache-index.json"))
            .ok().and_then(|raw| serde_json::from_str::<CacheIndexFile>(&raw).ok()).unwrap_or_default();
        Self { root_dir, cap_bytes: cap_bytes.max(1024), index: Mutex::new(index) }
    }

    pub fn root_dir(&self) -> &Path { &self.root_dir }
    pub fn cap_bytes(&self) -> u64 { self.cap_bytes }

    pub fn digest_dir(&self, digest: &str) -> PathBuf {
        let clean: String = digest.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
        self.root_dir.join(if clean.is_empty() { "unknown" } else { &clean })
    }

    pub fn record_cached(&self, digest: &str, model_tag: &str, total_bytes: u64, now: DateTime<Utc>) -> io::Result<Vec<String>> {
        let dir = self.digest_dir(digest);
        fs::create_dir_all(&dir)?;
        {
            let mut idx = self.index.lock().unwrap_or_else(|e| e.into_inner());
            idx.entries.insert(digest.to_string(), CachedModelEntry {
                digest: digest.to_string(), model_tag: model_tag.to_string(),
                total_bytes, last_accessed_utc: now, local_dir: dir,
            });
        }
        let evicted = self.enforce_lru_cap(Some(digest))?;
        self.persist_index()?;
        Ok(evicted)
    }

    pub fn touch(&self, digest: &str, now: DateTime<Utc>) {
        let mut changed = false;
        if let Some(e) = self.index.lock().unwrap_or_else(|e| e.into_inner()).entries.get_mut(digest) {
            e.last_accessed_utc = now;
            changed = true;
        }
        if changed {
            let _ = self.persist_index();
        }
    }

    /// Drops index rows whose on-disk digest directory is gone so a later sync
    /// cannot treat a deleted model as still cached.
    pub fn prune_missing_entries(&self) -> Vec<String> {
        let mut removed = Vec::new();
        {
            let mut idx = self.index.lock().unwrap_or_else(|e| e.into_inner());
            idx.entries.retain(|digest, entry| {
                let dir = if entry.local_dir.as_os_str().is_empty() {
                    self.digest_dir(digest)
                } else {
                    entry.local_dir.clone()
                };
                if dir.is_dir() {
                    true
                } else {
                    removed.push(digest.clone());
                    false
                }
            });
        }
        if !removed.is_empty() {
            let _ = self.persist_index();
        }
        removed
    }

    pub fn list_cached_digests(&self) -> Vec<String> {
        self.index.lock().unwrap_or_else(|e| e.into_inner()).entries.keys().cloned().collect()
    }

    pub fn total_cached_bytes(&self) -> u64 {
        self.index.lock().unwrap_or_else(|e| e.into_inner()).entries.values().map(|e| e.total_bytes).sum()
    }

    pub fn enforce_lru_cap(&self, pinned_digest: Option<&str>) -> io::Result<Vec<String>> {
        let mut evicted = Vec::new();
        let mut dirs_to_remove = Vec::new();
        {
            let mut idx = self.index.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                let total: u64 = idx.entries.values().map(|e| e.total_bytes).sum();
                if total <= self.cap_bytes {
                    break;
                }
                let victim = idx
                    .entries
                    .values()
                    .filter(|e| Some(e.digest.as_str()) != pinned_digest)
                    .min_by_key(|e| (e.last_accessed_utc, e.digest.clone()))
                    .map(|e| (e.digest.clone(), e.local_dir.clone()));
                let Some((v_digest, v_dir)) = victim else {
                    break;
                };
                idx.entries.remove(&v_digest);
                evicted.push(v_digest);
                dirs_to_remove.push(v_dir);
            }
        }
        for v_dir in dirs_to_remove {
            if v_dir.exists() {
                let _ = fs::remove_dir_all(&v_dir);
            }
        }
        Ok(evicted)
    }

    fn persist_index(&self) -> io::Result<()> {
        fs::create_dir_all(&self.root_dir)?;
        let idx = self.index.lock().unwrap_or_else(|e| e.into_inner());
        let json = serde_json::to_string_pretty(&*idx).map_err(|e| io::Error::other(e.to_string()))?;
        crate::resilience::write_atomic_str_safe(
            &self.root_dir.join("cache-index.json"),
            &format!("{json}\n"),
        )
    }
}

fn sha256_short_prefix(expected_sha256: &str) -> String {
    let trimmed = expected_sha256.trim();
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
        "nosha".to_string()
    } else {
        prefix
    }
}

pub fn resumable_part_path(dest_path: &Path, expected_sha256: &str) -> PathBuf {
    let file_name = dest_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("download.bin");
    let sha8 = sha256_short_prefix(expected_sha256);
    dest_path.with_file_name(format!("{file_name}.{sha8}.part"))
}

fn cleanup_stale_part_files(dest_path: &Path, keep_part: Option<&Path>) {
    let legacy_part = dest_path.with_extension(format!(
        "{}.part",
        dest_path.extension().and_then(|e| e.to_str()).unwrap_or("bin")
    ));
    if keep_part != Some(legacy_part.as_path()) && legacy_part.exists() {
        let _ = fs::remove_file(&legacy_part);
    }
    let Some(parent) = dest_path.parent() else {
        return;
    };
    let Some(file_name) = dest_path.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let prefix = format!("{file_name}.");
    let Ok(entries) = fs::read_dir(parent) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if keep_part == Some(path.as_path()) || !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with(&prefix) && name.ends_with(".part") {
            let _ = fs::remove_file(&path);
        }
    }
}

pub async fn download_file_resumable<F: FnMut(u64, u64)>(
    client: &reqwest::Client, url: &str, auth_token: &str, dest_path: &Path,
    expected_sha256: &str, expected_total_bytes: u64, mut on_progress: F,
) -> Result<u64, String> {
    if dest_path.is_file() {
        let meta_len = fs::metadata(dest_path).map(|m| m.len()).ok();
        let size_plausible = expected_total_bytes == 0
            || meta_len.is_some_and(|l| l == expected_total_bytes);
        if size_plausible {
            let dest_for_hash = dest_path.to_path_buf();
            let verified_len = tokio::task::spawn_blocking(move || streaming_file_sha256(&dest_for_hash))
                .await
                .ok()
                .and_then(Result::ok)
                .and_then(|(sha, len)| {
                    (sha.eq_ignore_ascii_case(expected_sha256)
                        && (expected_total_bytes == 0 || len == expected_total_bytes))
                        .then_some(len)
                });
            if let Some(len) = verified_len {
                cleanup_stale_part_files(dest_path, None);
                on_progress(len, expected_total_bytes);
                return Ok(len);
            }
        }
        // Stale or mismatched file on disk must be removed rather than kept or resumed.
        let _ = fs::remove_file(dest_path);
    }
    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating parent dir: {e}"))?;
    }
    let part_path = resumable_part_path(dest_path, expected_sha256);
    cleanup_stale_part_files(dest_path, Some(&part_path));

    let existing_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let mut resume_offset = if existing_len > 0 && expected_total_bytes > 0 && existing_len == expected_total_bytes {
        let part_for_hash = part_path.clone();
        let already_complete =
            tokio::task::spawn_blocking(move || streaming_file_sha256(&part_for_hash))
                .await
                .ok()
                .and_then(Result::ok)
                .is_some_and(|(sha, len)| {
                    sha.eq_ignore_ascii_case(expected_sha256) && len == expected_total_bytes
                });
        if already_complete {
            if dest_path.exists() { let _ = fs::remove_file(dest_path); }
            fs::rename(&part_path, dest_path).map_err(|e| e.to_string())?;
            on_progress(existing_len, expected_total_bytes);
            return Ok(existing_len);
        }
        let _ = fs::remove_file(&part_path);
        0
    } else if existing_len > 0 && (expected_total_bytes == 0 || existing_len < expected_total_bytes) {
        existing_len
    } else {
        if existing_len > 0 {
            let _ = fs::remove_file(&part_path);
        }
        0
    };

    let mut resp = {
        let mut req = client.get(url);
        if !auth_token.trim().is_empty() {
            req = req.header("Authorization", format!("Bearer {}", auth_token.trim()));
        }
        if resume_offset > 0 {
            req = req.header(header::RANGE, format!("bytes={resume_offset}-"));
        }
        req.send().await.map_err(|e| format!("Failed requesting '{url}': {e}"))?
    };
    if resp.status() == StatusCode::RANGE_NOT_SATISFIABLE && resume_offset > 0 {
        let _ = fs::remove_file(&part_path);
        resume_offset = 0;
        let mut req = client.get(url);
        if !auth_token.trim().is_empty() {
            req = req.header("Authorization", format!("Bearer {}", auth_token.trim()));
        }
        resp = req.send().await.map_err(|e| format!("Failed requesting '{url}': {e}"))?;
    }
    let status = resp.status();
    if status != StatusCode::OK && status != StatusCode::PARTIAL_CONTENT {
        return Err(format!("HTTP {status} downloading '{url}'"));
    }
    let is_partial_resume = status == StatusCode::PARTIAL_CONTENT && resume_offset > 0;
    let raw_file = if is_partial_resume {
        tokio::fs::OpenOptions::new().create(true).append(true).open(&part_path).await.map_err(|e| e.to_string())?
    } else {
        tokio::fs::File::create(&part_path).await.map_err(|e| e.to_string())?
    };
    let mut file = tokio::io::BufWriter::with_capacity(STREAM_CHUNK_BYTES, raw_file);
    let mut written = if is_partial_resume { resume_offset } else { 0 };
    let mut inline_hasher = (!is_partial_resume).then(Sha256::new);
    use tokio::io::AsyncWriteExt;
    while let Some(chunk) = resp.chunk().await.map_err(|e| format!("Stream read error: {e}"))? {
        if let Some(ref mut h) = inline_hasher {
            h.update(&chunk);
        }
        file.write_all(&chunk).await.map_err(|e| format!("Disk write error: {e}"))?;
        written += chunk.len() as u64;
        on_progress(written, expected_total_bytes);
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    let (actual_sha, actual_len) = if let Some(h) = inline_hasher {
        (hex::encode(h.finalize()), written)
    } else {
        let part_for_hash = part_path.clone();
        tokio::task::spawn_blocking(move || streaming_file_sha256(&part_for_hash))
            .await
            .map_err(|e| format!("SHA-256 blocking task failed: {e}"))?
            .map_err(|e| e.to_string())?
    };
    if !actual_sha.eq_ignore_ascii_case(expected_sha256)
        || (expected_total_bytes > 0 && actual_len != expected_total_bytes)
    {
        let _ = fs::remove_file(&part_path);
        return Err(format!(
            "SHA-256/length mismatch for '{url}': expected {expected_sha256} ({expected_total_bytes}B), got {actual_sha} ({actual_len}B)"
        ));
    }
    if dest_path.exists() { let _ = fs::remove_file(dest_path); }
    fs::rename(&part_path, dest_path).map_err(|e| e.to_string())?;
    Ok(actual_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::Path as AxumPath;
    use axum::http::HeaderMap;
    use axum::routing::get;
    use axum::Router;
    use std::sync::Arc;
    use tempfile::tempdir;

    #[test]
    fn http_range_parser_and_ustar_roundtrip() {
        assert_eq!(parse_http_range("bytes=0-99", 1000), Ok((0, 99)));
        assert_eq!(parse_http_range("bytes=500-", 1000), Ok((500, 999)));
        assert_eq!(parse_http_range("bytes=-100", 1000), Ok((900, 999)));
        assert_eq!(parse_http_range("bytes=1000-", 1000), Err(RangeError::Unsatisfiable));
        assert_eq!(parse_http_range("items=0-10", 1000), Err(RangeError::Malformed));

        let tmp = tempdir().unwrap();
        let staging = tmp.path().join("staging");
        fs::create_dir_all(staging.join("sub")).unwrap();
        fs::write(staging.join("train_lora.py"), b"print('ok')").unwrap();
        fs::write(staging.join("sub").join("helper.py"), b"x = 1").unwrap();
        fs::create_dir_all(staging.join(".venv")).unwrap();
        fs::write(staging.join(".venv").join("skip.py"), b"no").unwrap();

        let store = ModelRelayStore::new(tmp.path().join("relay"));
        let manifest = store.build_training_bundle(&staging).unwrap();
        assert_eq!(manifest.file_count, 2);
        let (_, tar_path) = store.get_training_bundle_archive().unwrap();
        let out = tmp.path().join("extracted");
        assert_eq!(extract_ustar_archive(&tar_path, &out).unwrap().len(), 2);
        assert_eq!(fs::read_to_string(out.join("train_lora.py")).unwrap(), "print('ok')");
    }

    #[tokio::test]
    async fn streaming_range_resume_sha256_tamper_rejection_and_lru_eviction() {
        let tmp = tempdir().unwrap();
        let payload: Vec<u8> = (0..(1024 * 1024)).map(|i| ((i * 31) % 251) as u8).collect();
        let blob_path = tmp.path().join("model.gguf");
        fs::write(&blob_path, &payload).unwrap();

        let store = Arc::new(ModelRelayStore::new(tmp.path().join("relay")));
        let manifest = store.register_model_paths("m:q4", Some("d1"), "gguf", &[("model.gguf".into(), blob_path)]).unwrap();
        let expected_sha = manifest.files[0].sha256.clone();
        let st = Arc::clone(&store);
        let app = Router::new().route("/files/{index}", get(move |h: HeaderMap, AxumPath(idx): AxumPath<usize>| {
            let st = Arc::clone(&st);
            async move {
                let e = st.get_model_file("d1", idx).unwrap();
                stream_file_response(e.local_path, Some(e.sha256), h.get(header::RANGE).and_then(|v| v.to_str().ok()), "application/octet-stream").await
            }
        }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let srv = tokio::spawn(async move { let _ = axum::serve(l, app).await; });

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/files/0");
        let dest = tmp.path().join("w").join("model.gguf");
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(dest.with_extension("gguf.part"), &payload[..262_144]).unwrap();
        let n = download_file_resumable(&client, &url, "", &dest, &expected_sha, payload.len() as u64, |_, _| {}).await.unwrap();
        assert_eq!(n, payload.len() as u64);
        assert_eq!(fs::read(&dest).unwrap(), payload);

        let bad = tmp.path().join("w").join("bad.gguf");
        assert!(download_file_resumable(&client, &url, "", &bad, &"0".repeat(64), payload.len() as u64, |_, _| {}).await.is_err());
        assert!(!bad.exists());

        let cache = ModelCacheManager::new(tmp.path().join("lru"), 2_000_000);
        let t0 = Utc::now();
        let _ = cache.record_cached("old", "m1", 1_200_000, t0).unwrap();
        let ev = cache.record_cached("new", "m2", 1_200_000, t0 + chrono::Duration::seconds(5)).unwrap();
        assert_eq!(ev, vec!["old".to_string()]);
        assert_eq!(cache.list_cached_digests(), vec!["new".to_string()]);
        srv.abort();
    }

    #[test]
    fn discovers_and_registers_local_training_gguf_shards() {
        let tmp = tempfile::tempdir().unwrap();
        let train_dir = tmp.path().join("qwen4-lora");
        let base_dir = train_dir.join("base-gguf");
        fs::create_dir_all(&base_dir).unwrap();
        let s1 = base_dir.join("Qwen4-35B-A3B-DMix-IQ4_XS-00001-of-00002.gguf");
        let s2 = base_dir.join("Qwen4-35B-A3B-DMix-IQ4_XS-00002-of-00002.gguf");
        fs::write(&s1, b"shard-one-bytes").unwrap();
        fs::write(&s2, b"shard-two-bytes").unwrap();

        // Fallback base-gguf directory discovery
        let found_dir = discover_local_training_gguf_shards(&train_dir);
        assert_eq!(found_dir, vec![s1.clone(), s2.clone()]);

        // config.json local_gguf_shard1 + sibling shard discovery
        fs::write(
            train_dir.join("config.json"),
            serde_json::json!({ "local_gguf_shard1": s1.to_string_lossy() }).to_string(),
        )
        .unwrap();
        let found_s1 = discover_local_training_gguf_shards(&train_dir);
        assert_eq!(found_s1, vec![s1.clone(), s2.clone()]);

        // Register cleanly in ModelRelayStore
        let store = ModelRelayStore::new(tmp.path().join("relay"));
        let manifest = store
            .register_training_gguf_dir("qwen4-35b-a3b:iq4xs", None, &train_dir)
            .unwrap()
            .expect("should register training gguf shards");
        assert_eq!(manifest.format, "gguf");
        assert_eq!(manifest.files.len(), 2);
        assert_eq!(manifest.total_bytes, (b"shard-one-bytes".len() + b"shard-two-bytes".len()) as u64);
    }

    #[test]
    fn engine_bundle_packages_extracts_and_supports_large_ustar_octal_sizes() {
        let tmp = tempdir().unwrap();
        let store = ModelRelayStore::new(tmp.path().join("relay"));

        // Initially empty and missing directories return no_engine_binaries_found
        assert!(store.get_engine_bundle_manifest().is_none());
        assert!(store.get_engine_bundle_archive().is_none());
        let empty_dir = tmp.path().join("empty");
        fs::create_dir_all(&empty_dir).unwrap();
        assert_eq!(
            store.build_or_refresh_engine_bundle(std::slice::from_ref(&empty_dir)),
            Err("no_engine_binaries_found".to_string())
        );

        // Place mock binaries in <search_dir>/bin alongside an unrelated non-DLL file
        let engine_root = tmp.path().join("engine-root");
        let bin_dir = engine_root.join("bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let rpc_bytes = b"mock-oflo-rpc-exe-payload";
        let engine_bytes = b"mock-oflo-engine-exe-payload";
        // Multi-chunk (> STREAM_CHUNK_BYTES) mock DLL to exercise streaming copy & SHA-256
        let dll_bytes: Vec<u8> = (0..(STREAM_CHUNK_BYTES * 2 + 1234))
            .map(|i| ((i * 17 + 5) % 251) as u8)
            .collect();
        fs::write(bin_dir.join("oflo-rpc.exe"), rpc_bytes).unwrap();
        fs::write(bin_dir.join("oflo-engine.exe"), engine_bytes).unwrap();
        fs::write(bin_dir.join("jstack_graph_engine.dll"), &dll_bytes).unwrap();
        fs::write(bin_dir.join("README.txt"), b"should-not-be-bundled").unwrap();

        let manifest = store
            .build_or_refresh_engine_bundle(&[empty_dir, engine_root])
            .expect("should build engine bundle from <dir>/bin");
        assert!(manifest.has_rpc_server);
        assert!(manifest.has_llama_server);
        assert!(manifest.has_oflo_v8_engine());
        assert!(manifest.has_oflo_v8_rpc());
        assert_eq!(
            manifest.files,
            vec![
                "jstack_graph_engine.dll".to_string(),
                "oflo-engine.exe".to_string(),
                "oflo-rpc.exe".to_string(),
            ]
        );
        assert_eq!(manifest.version_sha256.len(), 64);
        assert!(manifest.version_sha256.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(!manifest.built_utc.is_empty());

        // Cached getters match exact archive & SHA-256 on disk
        assert_eq!(store.get_engine_bundle_manifest(), Some(manifest.clone()));
        let (tar_path, cached_manifest) = store
            .get_engine_bundle_archive()
            .expect("archive should be cached");
        assert_eq!(cached_manifest, manifest);
        assert_eq!(tar_path, tmp.path().join("relay").join("engine-bundle.tar"));
        let (disk_sha, disk_len) = streaming_file_sha256(&tar_path).unwrap();
        assert_eq!(disk_sha, manifest.version_sha256);
        assert_eq!(disk_len, manifest.byte_length);

        // Extracts cleanly via extract_ustar_archive with byte-exact payloads
        let out_dir = tmp.path().join("extracted-engine");
        let extracted = extract_ustar_archive(&tar_path, &out_dir).unwrap();
        assert_eq!(extracted.len(), 3);
        assert_eq!(fs::read(out_dir.join("oflo-rpc.exe")).unwrap(), rpc_bytes);
        assert_eq!(fs::read(out_dir.join("oflo-engine.exe")).unwrap(), engine_bytes);
        assert_eq!(
            fs::read(out_dir.join("jstack_graph_engine.dll")).unwrap(),
            dll_bytes
        );
        assert!(!out_dir.join("README.txt").exists());

        // Also recognizes native oflo-rpc.exe inside <dir>/v8 alongside companion DLL
        let alt_root = tmp.path().join("alt");
        let alt_v8 = alt_root.join("v8");
        fs::create_dir_all(&alt_v8).unwrap();
        fs::write(alt_v8.join("oflo-rpc.exe"), b"native-rpc").unwrap();
        fs::write(alt_v8.join("cudart64_12.DLL"), b"cuda-rt").unwrap();
        let alt_manifest = store
            .build_or_refresh_engine_bundle(&[alt_root])
            .expect("should discover oflo-rpc.exe in <dir>/v8");
        assert!(alt_manifest.has_rpc_server);
        assert!(!alt_manifest.has_llama_server);
        assert_eq!(
            alt_manifest.files,
            vec!["cudart64_12.DLL".to_string(), "oflo-rpc.exe".to_string()]
        );

        // Also recognizes native oflo-engine.exe + oflo-rpc.exe (zero DLLs required)
        let v8_root = tmp.path().join("v8-engine");
        let v8_bin = v8_root.join("bin");
        fs::create_dir_all(&v8_bin).unwrap();
        fs::write(v8_bin.join("oflo-engine.exe"), b"oflo-v8-engine").unwrap();
        fs::write(v8_bin.join("oflo-rpc.exe"), b"oflo-v8-rpc").unwrap();
        let v8_manifest = store
            .build_or_refresh_engine_bundle(&[v8_root])
            .expect("should bundle oflo-engine.exe + oflo-rpc.exe");
        assert!(v8_manifest.has_rpc_server);
        assert!(v8_manifest.has_llama_server);
        assert!(v8_manifest.has_oflo_v8_engine());
        assert!(v8_manifest.has_oflo_v8_rpc());
        assert_eq!(
            v8_manifest.files,
            vec!["oflo-engine.exe".to_string(), "oflo-rpc.exe".to_string()]
        );

        // Verify 11-digit octal encoding/decoding cleanly handles >100 MB & multi-GB CUDA DLLs
        for sample_size in [0u64, 13, 250 * 1024 * 1024, 1_500_000_000, USTAR_MAX_FILE_SIZE] {
            let encoded = encode_ustar_size_octal(sample_size, "cublasLt64_12.dll").unwrap();
            assert_eq!(decode_ustar_size_octal(&encoded).unwrap(), sample_size);
        }
        assert!(encode_ustar_size_octal(USTAR_MAX_FILE_SIZE + 1, "too-big.dll").is_err());
    }

    #[tokio::test]
    async fn download_file_resumable_replaces_stale_dest_and_stale_part_without_range_corruption() {
        let tmp = tempdir().unwrap();
        let old_payload: Vec<u8> = (0..(200 * 1024)).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let new_payload: Vec<u8> = (0..(320 * 1024)).map(|i| ((i * 19 + 11) % 251) as u8).collect();
        let new_path = tmp.path().join("bundle-v260.tar");
        fs::write(&new_path, &new_payload).unwrap();
        let (new_sha, new_len) = streaming_file_sha256(&new_path).unwrap();
        let old_sha = hex::encode(Sha256::digest(&old_payload));

        let range_headers = Arc::new(Mutex::new(Vec::<Option<String>>::new()));
        let rh_clone = Arc::clone(&range_headers);
        let serve_path = new_path.clone();
        let serve_sha = new_sha.clone();
        let app = Router::new().route(
            "/bundle",
            get(move |h: HeaderMap| {
                let serve_path = serve_path.clone();
                let serve_sha = serve_sha.clone();
                let rh_clone = Arc::clone(&rh_clone);
                async move {
                    let r = h.get(header::RANGE).and_then(|v| v.to_str().ok()).map(str::to_string);
                    rh_clone.lock().unwrap().push(r.clone());
                    stream_file_response(serve_path, Some(serve_sha), r.as_deref(), "application/x-tar").await
                }
            }),
        );
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let srv = tokio::spawn(async move { let _ = axum::serve(l, app).await; });

        let client = reqwest::Client::new();
        let url = format!("http://{addr}/bundle");
        let dest = tmp.path().join("worker").join("training-bundle.tar");
        fs::create_dir_all(dest.parent().unwrap()).unwrap();

        // Seed stale dest (different size & SHA), stale legacy .part, stale old-SHA .part,
        // AND oversized corrupted new-SHA .part (>= expected_len).
        fs::write(&dest, &old_payload).unwrap();
        let legacy_part = dest.with_extension("tar.part");
        let old_sha_part = resumable_part_path(&dest, &old_sha);
        let new_sha_part = resumable_part_path(&dest, &new_sha);
        fs::write(&legacy_part, &old_payload[..64 * 1024]).unwrap();
        fs::write(&old_sha_part, &old_payload[..96 * 1024]).unwrap();
        fs::write(&new_sha_part, vec![0xAAu8; (new_len as usize) + 128]).unwrap();

        let n = download_file_resumable(&client, &url, "", &dest, &new_sha, new_len, |_, _| {})
            .await
            .expect("stale dest + stale parts must be replaced cleanly");
        assert_eq!(n, new_len);
        assert_eq!(fs::read(&dest).unwrap(), new_payload);
        assert!(!legacy_part.exists(), "legacy .part must be removed");
        assert!(!old_sha_part.exists(), "old-SHA .part must be removed");
        assert!(!new_sha_part.exists(), "committed .part must be moved to dest");
        assert_eq!(range_headers.lock().unwrap().as_slice(), &[None]);

        // Now verify valid same-SHA partial file DOES resume cleanly via HTTP Range!
        let dest2 = tmp.path().join("worker").join("resumed-bundle.tar");
        let valid_part = resumable_part_path(&dest2, &new_sha);
        fs::write(&valid_part, &new_payload[..128 * 1024]).unwrap();
        let n2 = download_file_resumable(&client, &url, "", &dest2, &new_sha, new_len, |_, _| {})
            .await
            .expect("valid same-SHA .part must resume via Range");
        assert_eq!(n2, new_len);
        assert_eq!(fs::read(&dest2).unwrap(), new_payload);
        assert_eq!(
            range_headers.lock().unwrap().last().and_then(|v| v.as_deref()),
            Some("bytes=131072-")
        );

        srv.abort();
    }

    #[test]
    fn model_cache_touch_persists_and_prune_drops_missing_dirs() {
        let tmp = tempdir().unwrap();
        let root = tmp.path().join("lru");
        let cache = ModelCacheManager::new(&root, 10_000_000);
        let t0 = Utc::now();
        fs::create_dir_all(cache.digest_dir("keep")).unwrap();
        fs::create_dir_all(cache.digest_dir("gone")).unwrap();
        cache.record_cached("keep", "m-keep", 1000, t0).unwrap();
        cache.record_cached("gone", "m-gone", 1000, t0).unwrap();

        let t1 = t0 + chrono::Duration::seconds(30);
        cache.touch("keep", t1);

        let reloaded = ModelCacheManager::new(&root, 10_000_000);
        let raw = fs::read_to_string(root.join("cache-index.json")).unwrap();
        let parsed: CacheIndexFile = serde_json::from_str(&raw).unwrap();
        assert_eq!(
            parsed.entries.get("keep").unwrap().last_accessed_utc,
            t1,
            "touch must persist last_accessed_utc so LRU survives process restart"
        );
        assert!(reloaded.list_cached_digests().iter().any(|d| d == "keep"));

        fs::remove_dir_all(cache.digest_dir("gone")).unwrap();
        let pruned = cache.prune_missing_entries();
        assert_eq!(pruned, vec!["gone".to_string()]);
        assert_eq!(cache.list_cached_digests(), vec!["keep".to_string()]);
    }
}
