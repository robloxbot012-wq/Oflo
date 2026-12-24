use axum::body::Body;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use chrono::{DateTime, Utc};
use futures_util::stream;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tokio::io::{AsyncReadExt, AsyncSeekExt};

pub const STREAM_CHUNK_BYTES: usize = 256 * 1024;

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
    let f = File::open(path)?;
    let mut reader = BufReader::with_capacity(STREAM_CHUNK_BYTES, f);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 { break; }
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
    let body_stream = stream::unfold((file, content_len), |(mut f, rem)| async move {
        if rem == 0 { return None; }
        let mut buf = vec![0u8; (rem as usize).min(STREAM_CHUNK_BYTES)];
        match f.read(&mut buf).await {
            Ok(0) => None,
            Ok(n) => { buf.truncate(n); Some((Ok::<Vec<u8>, io::Error>(buf), (f, rem - n as u64))) }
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
    pip_wheel_dir: Mutex<Option<PathBuf>>,
}

impl ModelRelayStore {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            models: Mutex::new(BTreeMap::new()),
            training_bundle: Mutex::new(None),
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
        if matches!(name, ".venv" | "venv" | "__pycache__" | ".git" | "checkpoints" | "runs" | "state" | "models" | "target") {
            continue;
        }
        if path.is_dir() { collect_training_bundle_files(root, &path, out)?; }
        else if path.is_file() {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            if matches!(ext.as_str(), "py" | "ps1" | "txt" | "json" | "toml" | "cfg" | "md") {
                let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().replace('\\', "/");
                out.push((rel, path));
            }
        }
    }
    Ok(())
}

pub fn write_ustar_archive(dest: &Path, files: &[(String, PathBuf)]) -> io::Result<()> {
    let mut out = File::create(dest)?;
    let mut copy_buf = vec![0u8; 64 * 1024];
    for (rel_name, abs_path) in files {
        let size = fs::metadata(abs_path)?.len();
        let mut header = [0u8; 512];
        let nb = rel_name.as_bytes();
        header[..nb.len().min(100)].copy_from_slice(&nb[..nb.len().min(100)]);
        header[100..108].copy_from_slice(b"0000644\0");
        header[108..116].copy_from_slice(b"0000000\0");
        header[116..124].copy_from_slice(b"0000000\0");
        let size_oct = format!("{size:011o}\0");
        header[124..136].copy_from_slice(&size_oct.as_bytes()[..12]);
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
        let rem = (written % 512) as usize;
        if rem > 0 { out.write_all(&[0u8; 512][..(512 - rem)])?; }
    }
    out.write_all(&[0u8; 1024])?;
    out.flush()?;
    Ok(())
}

pub fn extract_ustar_archive(archive_path: &Path, dest_dir: &Path) -> io::Result<Vec<PathBuf>> {
    fs::create_dir_all(dest_dir)?;
    let mut f = File::open(archive_path)?;
    let mut extracted = Vec::new();
    let mut header = [0u8; 512];
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        match f.read_exact(&mut header) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e),
        }
        if header.iter().all(|&b| b == 0) { break; }
        let name_end = header[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let rel_name = std::str::from_utf8(&header[..name_end]).unwrap_or("").trim();
        let sz_end = header[124..136].iter().position(|&b| b == 0 || b == b' ').unwrap_or(12);
        let file_size = u64::from_str_radix(std::str::from_utf8(&header[124..124 + sz_end]).unwrap_or("0").trim(), 8).unwrap_or(0);
        if rel_name.is_empty() || rel_name.contains("..") || rel_name.starts_with('/') || rel_name.starts_with('\\') || rel_name.contains(':') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("Unsafe tar entry path: '{rel_name}'")));
        }
        let target = dest_dir.join(rel_name.replace('/', std::path::MAIN_SEPARATOR_STR));
        if let Some(parent) = target.parent() { fs::create_dir_all(parent)?; }
        let mut out = File::create(&target)?;
        let mut remaining = file_size;
        while remaining > 0 {
            let chunk = (remaining as usize).min(buf.len());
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
        if let Some(e) = self.index.lock().unwrap_or_else(|e| e.into_inner()).entries.get_mut(digest) {
            e.last_accessed_utc = now;
        }
    }

    pub fn list_cached_digests(&self) -> Vec<String> {
        self.index.lock().unwrap_or_else(|e| e.into_inner()).entries.keys().cloned().collect()
    }

    pub fn total_cached_bytes(&self) -> u64 {
        self.index.lock().unwrap_or_else(|e| e.into_inner()).entries.values().map(|e| e.total_bytes).sum()
    }

    pub fn enforce_lru_cap(&self, pinned_digest: Option<&str>) -> io::Result<Vec<String>> {
        let mut evicted = Vec::new();
        let mut idx = self.index.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let total: u64 = idx.entries.values().map(|e| e.total_bytes).sum();
            if total <= self.cap_bytes { break; }
            let victim = idx.entries.values()
                .filter(|e| Some(e.digest.as_str()) != pinned_digest)
                .min_by_key(|e| (e.last_accessed_utc, e.digest.clone()))
                .map(|e| (e.digest.clone(), e.local_dir.clone()));
            let Some((v_digest, v_dir)) = victim else { break; };
            idx.entries.remove(&v_digest);
            if v_dir.exists() { let _ = fs::remove_dir_all(&v_dir); }
            evicted.push(v_digest);
        }
        Ok(evicted)
    }

    fn persist_index(&self) -> io::Result<()> {
        fs::create_dir_all(&self.root_dir)?;
        let idx = self.index.lock().unwrap_or_else(|e| e.into_inner());
        let json = serde_json::to_string_pretty(&*idx).map_err(|e| io::Error::new(io::ErrorKind::Other, e.to_string()))?;
        let tmp = self.root_dir.join("cache-index.json.tmp");
        let dst = self.root_dir.join("cache-index.json");
        fs::write(&tmp, json)?;
        if dst.exists() { let _ = fs::remove_file(&dst); }
        fs::rename(&tmp, &dst)?;
        Ok(())
    }
}

pub async fn download_file_resumable<F: FnMut(u64, u64)>(
    client: &reqwest::Client, url: &str, auth_token: &str, dest_path: &Path,
    expected_sha256: &str, expected_total_bytes: u64, mut on_progress: F,
) -> Result<u64, String> {
    if dest_path.is_file() {
        if let Ok((sha, len)) = streaming_file_sha256(dest_path) {
            if sha.eq_ignore_ascii_case(expected_sha256) && len == expected_total_bytes {
                on_progress(len, expected_total_bytes);
                return Ok(len);
            }
        }
    }
    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating parent dir: {e}"))?;
    }
    let part_path = dest_path.with_extension(format!("{}.part", dest_path.extension().and_then(|e| e.to_str()).unwrap_or("bin")));
    let existing_len = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
    let resume_offset = if existing_len > 0 && existing_len < expected_total_bytes { existing_len } else {
        if existing_len >= expected_total_bytes { let _ = fs::remove_file(&part_path); }
        0
    };
    let mut req = client.get(url);
    if !auth_token.trim().is_empty() { req = req.header("Authorization", format!("Bearer {}", auth_token.trim())); }
    if resume_offset > 0 { req = req.header(header::RANGE, format!("bytes={resume_offset}-")); }
    let mut resp = req.send().await.map_err(|e| format!("Failed requesting '{url}': {e}"))?;
    let status = resp.status();
    if status != StatusCode::OK && status != StatusCode::PARTIAL_CONTENT {
        return Err(format!("HTTP {status} downloading '{url}'"));
    }
    let mut file = if status == StatusCode::PARTIAL_CONTENT && resume_offset > 0 {
        tokio::fs::OpenOptions::new().create(true).append(true).open(&part_path).await.map_err(|e| e.to_string())?
    } else {
        tokio::fs::File::create(&part_path).await.map_err(|e| e.to_string())?
    };
    let mut written = if status == StatusCode::PARTIAL_CONTENT { resume_offset } else { 0 };
    use tokio::io::AsyncWriteExt;
    while let Some(chunk) = resp.chunk().await.map_err(|e| format!("Stream read error: {e}"))? {
        file.write_all(&chunk).await.map_err(|e| format!("Disk write error: {e}"))?;
        written += chunk.len() as u64;
        on_progress(written, expected_total_bytes);
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    let (actual_sha, actual_len) = streaming_file_sha256(&part_path).map_err(|e| e.to_string())?;
    if !actual_sha.eq_ignore_ascii_case(expected_sha256) {
        let _ = fs::remove_file(&part_path);
        return Err(format!("SHA-256 mismatch for '{url}': expected {expected_sha256}, got {actual_sha}"));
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
}
