use crate::strata::select_coordinator_drive;
use crate::cluster::models::{
    DriveSelectionResult, FastestDrivePolicy, LinkClass, StorageDriveProfile,
};
use crate::config::write_atomic;
use crate::lan_policy;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{self, Read};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

/// Pinned upstream `ggml-org/llama.cpp` Windows x64 CUDA 12.4 release revision (verified live).
pub const PINNED_LLAMA_BUILD_REV: &str = "b13642";
pub const PINNED_LLAMA_WIN_CUDA12_ASSET: &str = "llama-b13642-bin-win-cuda-12.4-x64.zip";
pub const PINNED_LLAMA_WIN_CUDA12_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b13642/llama-b13642-bin-win-cuda-12.4-x64.zip";
pub const PINNED_LLAMA_WIN_CUDA12_SHA256: &str =
    "0bd93a63cb6f7bdaf1e2d30bccce1588f92619a384e9ae48468dfacf44ab8087";

pub const PINNED_CUDART_WIN_CUDA12_ASSET: &str = "cudart-llama-bin-win-cuda-12.4-x64.zip";
pub const PINNED_CUDART_WIN_CUDA12_URL: &str = "https://github.com/ggml-org/llama.cpp/releases/download/b13642/cudart-llama-bin-win-cuda-12.4-x64.zip";
pub const PINNED_CUDART_WIN_CUDA12_SHA256: &str =
    "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6";

/// Accepted RPC server executable filenames across native Oflo v8 (`oflo-rpc.exe`) and
/// `llama.cpp` releases (`ggml-rpc-server.exe`, `rpc-server.exe`).
pub const RPC_SERVER_EXE_NAMES: &[&str] =
    &["oflo-rpc.exe", "ggml-rpc-server.exe", "rpc-server.exe"];
pub const LLAMA_SERVER_EXE_NAME: &str = "llama-server.exe";
pub const OFLO_ENGINE_EXE_NAME: &str = "oflo-engine.exe";
pub const OFLO_RPC_EXE_NAME: &str = "oflo-rpc.exe";

/// Returns `true` if `file_name` matches either `rpc-server.exe` or `ggml-rpc-server.exe`
/// (case-insensitive).
pub fn is_valid_rpc_server_exe(file_name: &str) -> bool {
    RPC_SERVER_EXE_NAMES
        .iter()
        .any(|candidate| file_name.eq_ignore_ascii_case(candidate))
}

/// Resolves a valid RPC server executable (`ggml-rpc-server.exe` or `rpc-server.exe`) inside
/// `dir`, `dir/bin`, or `dir/llama.cpp`.
pub fn find_rpc_server_exe(dir: &Path) -> Option<PathBuf> {
    for base in [dir.to_path_buf(), dir.join("bin"), dir.join("llama.cpp")] {
        for exe_name in RPC_SERVER_EXE_NAMES {
            let candidate = base.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn normalize_dir_dedup_key(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('/', "\\");
    let trimmed = raw.trim().trim_end_matches('\\');
    if cfg!(windows) {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

/// Returns deduplicated candidate local `llama.cpp` engine directories in priority order:
/// 1. `configured_engine_dir` (if provided)
/// 2. `%USERPROFILE%\local-aide\engine` and `%USERPROFILE%\local-aide\engine\bin`
/// 3. `%LOCALAPPDATA%\llama.cpp` and `%LOCALAPPDATA%\Programs\llama.cpp`
/// 4. `C:\llama.cpp` and `A:\llama.cpp`
/// 5. Any directory on `PATH` containing `llama-server.exe`, `rpc-server.exe`, or `ggml-rpc-server.exe`
pub fn discover_local_llama_engine_dirs(configured_engine_dir: Option<&Path>) -> Vec<PathBuf> {
    discover_local_llama_engine_dirs_with_env(
        configured_engine_dir,
        std::env::var("USERPROFILE").ok().as_deref(),
        std::env::var("LOCALAPPDATA").ok().as_deref(),
        std::env::var_os("PATH").as_deref(),
    )
}

fn discover_local_llama_engine_dirs_with_env(
    configured_engine_dir: Option<&Path>,
    userprofile: Option<&str>,
    localappdata: Option<&str>,
    path_var: Option<&OsStr>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut push_unique = |dir: PathBuf| {
        let key = normalize_dir_dedup_key(&dir);
        if !key.is_empty() && seen.insert(key) {
            out.push(dir);
        }
    };

    if let Some(cfg_dir) = configured_engine_dir {
        if !cfg_dir.as_os_str().is_empty() {
            push_unique(cfg_dir.to_path_buf());
        }
    }

    if let Some(up) = userprofile.map(str::trim).filter(|s| !s.is_empty()) {
        let up_path = PathBuf::from(up);
        let engine = up_path.join("local-aide").join("engine");
        let engine_bin = engine.join("bin");
        push_unique(engine);
        push_unique(engine_bin);
        push_unique(up_path.join("local-aide").join("llama-cpp"));
        push_unique(up_path.join("local-aide").join("llama-cpp").join("bin"));
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(repo_root) = exe.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            push_unique(repo_root.join("local-aide").join("llama-cpp"));
            push_unique(repo_root.join("local-aide").join("llama-cpp").join("bin"));
        }
    }

    if let Some(la) = localappdata.map(str::trim).filter(|s| !s.is_empty()) {
        let base = PathBuf::from(la);
        push_unique(base.join("llama.cpp"));
        push_unique(base.join("Programs").join("llama.cpp"));
    }

    push_unique(PathBuf::from(r"C:\llama.cpp"));
    push_unique(PathBuf::from(r"A:\llama.cpp"));

    if let Some(path_os) = path_var {
        for dir in std::env::split_paths(path_os) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let has_engine_exe = dir.join(LLAMA_SERVER_EXE_NAME).is_file()
                || dir.join(OFLO_ENGINE_EXE_NAME).is_file()
                || RPC_SERVER_EXE_NAMES
                    .iter()
                    .any(|exe| dir.join(exe).is_file());
            if has_engine_exe {
                push_unique(dir);
            }
        }
    }

    out
}

/// Pinned upstream release archive descriptor with SHA-256 lock and build revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LlamaReleaseAsset {
    pub asset_name: String,
    pub download_url: String,
    pub expected_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LlamaReleaseManifest {
    pub llama_build_rev: String,
    pub release_tag: String,
    pub primary_archive: LlamaReleaseAsset,
    #[serde(default)]
    pub runtime_archive: Option<LlamaReleaseAsset>,
    #[serde(default)]
    pub required_binaries: Vec<String>,
}

impl LlamaReleaseManifest {
    /// Default verified Windows x64 CUDA 12.4 release manifest (`b13642`).
    /// Note: upstream rolling binary releases carry `prerelease: true` on GitHub, so live lookup
    /// must query `/releases?per_page=10` matching `b\d+` tags rather than `/releases/latest`.
    pub fn default_windows_cuda12() -> Self {
        Self {
            llama_build_rev: PINNED_LLAMA_BUILD_REV.to_string(),
            release_tag: PINNED_LLAMA_BUILD_REV.to_string(),
            primary_archive: LlamaReleaseAsset {
                asset_name: PINNED_LLAMA_WIN_CUDA12_ASSET.to_string(),
                download_url: PINNED_LLAMA_WIN_CUDA12_URL.to_string(),
                expected_sha256: PINNED_LLAMA_WIN_CUDA12_SHA256.to_string(),
            },
            runtime_archive: Some(LlamaReleaseAsset {
                asset_name: PINNED_CUDART_WIN_CUDA12_ASSET.to_string(),
                download_url: PINNED_CUDART_WIN_CUDA12_URL.to_string(),
                expected_sha256: PINNED_CUDART_WIN_CUDA12_SHA256.to_string(),
            }),
            required_binaries: vec![
                "llama-server.exe".to_string(),
                "llama-server-impl.dll".to_string(),
                "ggml-rpc-server.exe".to_string(),
                "llama.dll".to_string(),
                "ggml.dll".to_string(),
                "ggml-base.dll".to_string(),
                "ggml-rpc.dll".to_string(),
            ],
        }
    }

    /// Returns any required binaries missing from `bin_dir`, accepting BOTH `rpc-server.exe` and
    /// `ggml-rpc-server.exe` as valid RPC server executables.
    pub fn missing_required_binaries(&self, bin_dir: &Path) -> Vec<String> {
        let mut missing = Vec::new();
        for req in &self.required_binaries {
            let satisfied = if is_valid_rpc_server_exe(req) {
                RPC_SERVER_EXE_NAMES
                    .iter()
                    .any(|exe| bin_dir.join(exe).is_file())
            } else {
                bin_dir.join(req).is_file()
            };
            if !satisfied {
                missing.push(req.clone());
            }
        }
        missing
    }
}

/// Lockfile written atomically into `engine_dir/bin/llama-build-rev.json` once staged & verified.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StagedBuildLock {
    pub llama_build_rev: String,
    pub archive_sha256: String,
    pub runtime_sha256: Option<String>,
    pub bin_dir: String,
    pub staged_at_utc: String,
}

/// Validates a 64-char lowercase hexadecimal SHA-256 digest (prevents path traversal on relay URLs).
pub fn is_valid_sha256_hex(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Streams a file from disk to compute its lowercase hex SHA-256 digest without buffering it in RAM.
pub fn compute_file_sha256(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Verifies that `path` matches `expected_sha256` (case-insensitive hex).
pub fn verify_file_sha256(path: &Path, expected_sha256: &str) -> Result<String, String> {
    let expected = expected_sha256
        .trim()
        .trim_start_matches("sha256:")
        .to_ascii_lowercase();
    if !is_valid_sha256_hex(&expected) {
        return Err(format!("Invalid expected SHA-256 digest '{expected_sha256}'."));
    }
    let actual = compute_file_sha256(path)
        .map_err(|e| format!("Failed hashing '{}': {e}", path.display()))?;
    if actual != expected {
        return Err(format!(
            "SHA-256 mismatch for '{}': expected {expected}, got {actual}",
            path.display()
        ));
    }
    Ok(actual)
}

/// Coordinator-to-Peer SHA-256 LAN artifact relay store (`engine_dir/artifacts/<sha256>.bin`).
/// Only serves strictly SHA-256-indexed files verified on ingest (zero arbitrary path reads).
#[derive(Debug, Clone)]
pub struct ArtifactRelayStore {
    root_dir: PathBuf,
}

impl ArtifactRelayStore {
    pub fn new(engine_dir: &Path) -> Self {
        Self {
            root_dir: engine_dir.join("artifacts"),
        }
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Registers a local file into the content-addressed relay store, returning its verified SHA-256.
    pub fn register_file(&self, src_path: &Path) -> Result<(String, PathBuf), String> {
        let sha = compute_file_sha256(src_path)
            .map_err(|e| format!("Failed hashing artifact '{}': {e}", src_path.display()))?;
        fs::create_dir_all(&self.root_dir).map_err(|e| e.to_string())?;
        let dst = self.root_dir.join(format!("{sha}.bin"));
        if !dst.is_file() {
            let tmp = self
                .root_dir
                .join(format!("{sha}.tmp-{}", uuid::Uuid::new_v4().simple()));
            fs::copy(src_path, &tmp).map_err(|e| format!("Failed copying artifact: {e}"))?;
            fs::rename(&tmp, &dst).map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!("Failed moving artifact into place: {e}")
            })?;
        }
        Ok((sha, dst))
    }

    /// Registers raw bytes directly into the content-addressed relay store, returning `(sha256, path)`.
    pub fn register_bytes(&self, bytes: &[u8]) -> Result<(String, PathBuf), String> {
        let sha = hex::encode(Sha256::digest(bytes));
        fs::create_dir_all(&self.root_dir).map_err(|e| e.to_string())?;
        let dst = self.root_dir.join(format!("{sha}.bin"));
        if !dst.is_file() {
            let tmp = self
                .root_dir
                .join(format!("{sha}.tmp-{}", uuid::Uuid::new_v4().simple()));
            fs::write(&tmp, bytes).map_err(|e| format!("Failed writing artifact: {e}"))?;
            fs::rename(&tmp, &dst).map_err(|e| {
                let _ = fs::remove_file(&tmp);
                format!("Failed committing artifact: {e}")
            })?;
        }
        Ok((sha, dst))
    }

    /// Resolves a verified artifact path for `GET /oflo/cluster/artifacts/{sha256}`.
    /// Strictly rejects non-hex or path-traversal inputs.
    pub fn resolve_verified(&self, raw_sha256: &str) -> Option<PathBuf> {
        let clean = raw_sha256
            .trim()
            .trim_start_matches("sha256:")
            .to_ascii_lowercase();
        if !is_valid_sha256_hex(&clean) {
            return None;
        }
        let candidate = self.root_dir.join(format!("{clean}.bin"));
        if !candidate.is_file() {
            return None;
        }
        verify_file_sha256(&candidate, &clean).ok()?;
        Some(candidate)
    }
}

/// Downloads an artifact over HTTP(S) into `dest_path` atomically and enforces exact SHA-256 parity.
pub async fn download_and_verify_artifact(
    url: &str,
    bearer_token: Option<&str>,
    dest_path: &Path,
    expected_sha256: &str,
) -> Result<String, String> {
    let expected = expected_sha256
        .trim()
        .trim_start_matches("sha256:")
        .to_ascii_lowercase();
    if !is_valid_sha256_hex(&expected) {
        return Err(format!("Invalid SHA-256 digest '{expected_sha256}'."));
    }

    // Fast path: already downloaded and verified on disk.
    if dest_path.is_file() && verify_file_sha256(dest_path, &expected).is_ok() {
        return Ok(expected);
    }

    if let Some(parent) = dest_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(600))
        .tcp_nodelay(true)
        .no_proxy()
        .tcp_keepalive(Some(Duration::from_secs(30)))
        .user_agent("oflo-cluster/2.0")
        .build()
        .map_err(|e| e.to_string())?;

    let mut req = client.get(url);
    if let Some(tok) = bearer_token.filter(|s| !s.trim().is_empty()) {
        req = req.bearer_auth(tok);
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("Failed fetching '{url}': {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Download '{url}' returned HTTP {}", resp.status()));
    }

    let tmp = dest_path.with_extension(format!("tmp-{}", uuid::Uuid::new_v4().simple()));
    let stream_res: Result<String, String> = async {
        let raw_file = tokio::fs::File::create(&tmp).await.map_err(|e| e.to_string())?;
        let mut writer = tokio::io::BufWriter::with_capacity(
            crate::cluster::model_relay::STREAM_CHUNK_BYTES,
            raw_file,
        );
        let mut hasher = Sha256::new();
        use tokio::io::AsyncWriteExt;
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("Failed reading body from '{url}': {e}"))?
        {
            hasher.update(&chunk);
            writer.write_all(&chunk).await.map_err(|e| e.to_string())?;
        }
        writer.flush().await.map_err(|e| e.to_string())?;
        Ok(hex::encode(hasher.finalize()))
    }
    .await;
    let actual = match stream_res {
        Ok(digest) => digest,
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
    };

    if actual != expected {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "Downloaded artifact from '{url}' failed SHA-256 check: expected {expected}, got {actual}"
        ));
    }

    if dest_path.exists() {
        let _ = fs::remove_file(dest_path);
    }
    fs::rename(&tmp, dest_path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        e.to_string()
    })?;
    Ok(actual)
}

/// Fetches a content-addressed binary archive from the Coordinator LAN relay
/// (`GET http://<coordinator_ip>:<port>/oflo/cluster/artifacts/{sha256}`), enforcing cluster LAN
/// boundary rules and verifying exact SHA-256 before committing to disk.
pub async fn fetch_artifact_from_coordinator(
    coordinator_ip: IpAddr,
    coordinator_port: u16,
    link_class: LinkClass,
    bearer_token: Option<&str>,
    expected_sha256: &str,
    dest_path: &Path,
) -> Result<String, String> {
    let norm = lan_policy::normalize_ip(coordinator_ip);
    if !lan_policy::is_trusted_cluster_lan_ip(norm, link_class) {
        return Err(format!(
            "Refusing to relay artifact from untrusted IP '{norm}' ({link_class:?})"
        ));
    }
    let clean_sha = expected_sha256
        .trim()
        .trim_start_matches("sha256:")
        .to_ascii_lowercase();
    if !is_valid_sha256_hex(&clean_sha) {
        return Err(format!("Invalid artifact SHA-256 '{expected_sha256}'."));
    }
    let url = format!("http://{norm}:{coordinator_port}/oflo/cluster/artifacts/{clean_sha}");
    download_and_verify_artifact(&url, bearer_token, dest_path, &clean_sha).await
}

/// Extracts one or more verified zip archives atomically into `engine_dir/bin/` and writes
/// `llama-build-rev.json`. On any failure, leaves existing `engine_dir/bin/` untouched.
pub fn extract_archives_atomic(
    engine_dir: &Path,
    archives: &[&Path],
    llama_build_rev: &str,
    primary_sha256: &str,
    runtime_sha256: Option<&str>,
) -> Result<StagedBuildLock, String> {
    if archives.is_empty() {
        return Err("No archives supplied to extract_archives_atomic.".to_string());
    }
    fs::create_dir_all(engine_dir).map_err(|e| e.to_string())?;
    let tmp_dir = engine_dir.join(format!("bin.tmp-{}", uuid::Uuid::new_v4().simple()));
    let bin_dir = engine_dir.join("bin");
    let prev_dir = engine_dir.join("bin.prev");
    fs::create_dir_all(&tmp_dir).map_err(|e| e.to_string())?;

    for zip_path in archives {
        if !zip_path.is_file() {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(format!("Archive '{}' does not exist.", zip_path.display()));
        }
        if let Err(e) = extract_zip_into(zip_path, &tmp_dir) {
            let _ = fs::remove_dir_all(&tmp_dir);
            return Err(e);
        }
    }

    let lock = StagedBuildLock {
        llama_build_rev: llama_build_rev.to_string(),
        archive_sha256: primary_sha256.to_string(),
        runtime_sha256: runtime_sha256.map(str::to_string),
        bin_dir: bin_dir.to_string_lossy().to_string(),
        staged_at_utc: Utc::now().to_rfc3339(),
    };
    let lock_json = serde_json::to_string_pretty(&lock).unwrap_or_default() + "\n";
    if let Err(e) = write_atomic(&tmp_dir.join("llama-build-rev.json"), &lock_json) {
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(e.to_string());
    }

    let _ = fs::remove_dir_all(&prev_dir);
    if bin_dir.exists() {
        fs::rename(&bin_dir, &prev_dir).map_err(|e| {
            let _ = fs::remove_dir_all(&tmp_dir);
            format!("Failed rotating previous bin dir: {e}")
        })?;
    }
    if let Err(e) = fs::rename(&tmp_dir, &bin_dir) {
        if prev_dir.exists() && !bin_dir.exists() {
            let _ = fs::rename(&prev_dir, &bin_dir);
        }
        let _ = fs::remove_dir_all(&tmp_dir);
        return Err(format!("Failed swapping staged bin dir: {e}"));
    }
    let _ = fs::remove_dir_all(&prev_dir);
    Ok(lock)
}

/// Reads the staged `llama_build_rev` lockfile from `engine_dir/bin/llama-build-rev.json`.
pub fn read_staged_build_lock(engine_dir: &Path) -> Option<StagedBuildLock> {
    let raw = fs::read_to_string(engine_dir.join("bin").join("llama-build-rev.json")).ok()?;
    serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()
}

fn extract_zip_into(zip_path: &Path, dst_dir: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = Command::new("powershell.exe");
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            &format!(
                "Expand-Archive -LiteralPath '{}' -DestinationPath '{}' -Force",
                zip_path.display().to_string().replace('\'', "''"),
                dst_dir.display().to_string().replace('\'', "''"),
            ),
        ]);
        cmd.creation_flags(0x0800_0000);
        let out = cmd
            .output()
            .map_err(|e| format!("Failed invoking Expand-Archive: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "Expand-Archive failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let out = Command::new("unzip")
            .args([
                "-o",
                "-q",
                &zip_path.to_string_lossy(),
                "-d",
                &dst_dir.to_string_lossy(),
            ])
            .output()
            .map_err(|e| format!("Failed invoking unzip: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "unzip failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        Ok(())
    }
}

/// Result of resolving the Main Server PC fastest-drive staging directory for a model & Engram table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FastestDriveStagePlan {
    pub selection: DriveSelectionResult,
    pub model_stage_dir: Option<PathBuf>,
    pub engram_stage_dir: Option<PathBuf>,
}

/// Resolves the model and Engram staging directories on the Main Server PC using
/// `FastestDrivePolicy` (`Auto` always picks the fastest eligible fixed drive and surfaces explicit
/// low-space advisories instead of silently falling back).
pub fn plan_fastest_drive_model_staging(
    drives: &[StorageDriveProfile],
    required_bytes: u64,
    policy: &FastestDrivePolicy,
    model_id: &str,
) -> FastestDriveStagePlan {
    let selection = select_coordinator_drive(drives, required_bytes, policy);
    let sanitized_id: String = model_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let slug = if sanitized_id.is_empty() {
        "active-model".to_string()
    } else {
        sanitized_id
    };

    if let Some(ref root) = selection.selected_drive_root {
        let base = PathBuf::from(root).join("OfloClusterCache").join(&slug);
        FastestDriveStagePlan {
            model_stage_dir: Some(base.join("weights")),
            engram_stage_dir: Some(base.join("engram")),
            selection,
        }
    } else {
        FastestDriveStagePlan {
            model_stage_dir: None,
            engram_stage_dir: None,
            selection,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::models::StorageBusType;
    use tempfile::TempDir;

    #[test]
    fn artifact_relay_store_hashes_verifies_and_blocks_path_traversal() {
        let tmp = TempDir::new().unwrap();
        let store = ArtifactRelayStore::new(tmp.path());
        let payload = b"pinned-llama-cpp-b13642-binary-payload";
        let (sha, path) = store.register_bytes(payload).unwrap();
        assert!(is_valid_sha256_hex(&sha));
        assert!(path.is_file());
        assert_eq!(store.resolve_verified(&sha), Some(path.clone()));

        // Path traversal / invalid hex strictly refused
        assert!(store.resolve_verified("../secret").is_none());
        assert!(store.resolve_verified("not-a-sha").is_none());

        // Corrupting the file on disk causes resolve_verified to reject it!
        fs::write(&path, b"tampered").unwrap();
        assert!(store.resolve_verified(&sha).is_none());
    }

    #[test]
    fn fastest_drive_staging_routes_to_fastest_nvme_and_flags_low_space() {
        let drives = vec![
            StorageDriveProfile {
                drive_root: "D:\\".into(),
                volume_label: "SATA".into(),
                bus_type: StorageBusType::SataSsd,
                seq_read_mbps: 540.0,
                rand4k_iops: 80_000.0,
                total_bytes: 2_000_000_000_000,
                free_bytes: 1_500_000_000_000,
                is_selected_fastest: false,
                provenance: "measured".into(),
            },
            StorageDriveProfile {
                drive_root: "C:\\".into(),
                volume_label: "NVME".into(),
                bus_type: StorageBusType::Nvme,
                seq_read_mbps: 7000.0,
                rand4k_iops: 950_000.0,
                total_bytes: 1_000_000_000_000,
                free_bytes: 150_000_000_000,
                is_selected_fastest: true,
                provenance: "measured".into(),
            },
        ];

        let plan_ok = plan_fastest_drive_model_staging(
            &drives,
            55_000_000_000,
            &FastestDrivePolicy::Auto,
            "glm-4.5-air:iq4_xs",
        );
        assert!(plan_ok.selection.is_fastest_drive);
        assert!(plan_ok.selection.low_space_advisory.is_none());
        assert!(plan_ok
            .model_stage_dir
            .unwrap()
            .to_string_lossy()
            .starts_with("C:\\"));

        let plan_low = plan_fastest_drive_model_staging(
            &drives,
            245_000_000_000,
            &FastestDrivePolicy::Auto,
            "deepseek-v4.1-flash-1214:ud-iq2_xxs",
        );
        assert!(!plan_low.selection.is_fastest_drive);
        assert!(plan_low.selection.low_space_advisory.is_some());
        assert!(plan_low
            .engram_stage_dir
            .unwrap()
            .to_string_lossy()
            .starts_with("D:\\"));
    }

    #[test]
    fn default_manifest_pins_verified_b13642_assets() {
        let m = LlamaReleaseManifest::default_windows_cuda12();
        assert_eq!(m.llama_build_rev, "b13642");
        assert!(is_valid_sha256_hex(&m.primary_archive.expected_sha256));
        assert!(m.required_binaries.contains(&"ggml-rpc-server.exe".to_string()));
        assert!(m.required_binaries.contains(&"llama-server-impl.dll".to_string()));
        assert!(m.required_binaries.contains(&"llama.dll".to_string()));
        assert!(m.required_binaries.contains(&"ggml-rpc.dll".to_string()));
    }

    #[test]
    fn recognizes_both_rpc_server_exe_and_ggml_rpc_server_exe() {
        assert!(is_valid_rpc_server_exe("rpc-server.exe"));
        assert!(is_valid_rpc_server_exe("ggml-rpc-server.exe"));
        assert!(is_valid_rpc_server_exe("RPC-SERVER.EXE"));
        assert!(!is_valid_rpc_server_exe("llama-server.exe"));

        let manifest = LlamaReleaseManifest::default_windows_cuda12();
        for rpc_name in ["rpc-server.exe", "ggml-rpc-server.exe"] {
            let tmp = TempDir::new().unwrap();
            let bin = tmp.path().join("bin");
            fs::create_dir_all(&bin).unwrap();
            for f in [
                "llama-server.exe",
                "llama-server-impl.dll",
                rpc_name,
                "llama.dll",
                "ggml.dll",
                "ggml-base.dll",
                "ggml-rpc.dll",
            ] {
                fs::write(bin.join(f), b"stub").unwrap();
            }
            assert!(
                manifest.missing_required_binaries(&bin).is_empty(),
                "expected {rpc_name} to satisfy manifest"
            );
            assert_eq!(find_rpc_server_exe(tmp.path()), Some(bin.join(rpc_name)));
        }
    }

    #[test]
    fn discovers_and_deduplicates_local_llama_engine_dirs_including_path() {
        let tmp = TempDir::new().unwrap();
        let configured = tmp.path().join("configured-engine");
        let path_rpc = tmp.path().join("path-rpc");
        let path_ggml_rpc = tmp.path().join("path-ggml-rpc");
        let path_llama = tmp.path().join("path-llama");
        let path_unrelated = tmp.path().join("path-unrelated");
        for d in [&path_rpc, &path_ggml_rpc, &path_llama, &path_unrelated] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(path_rpc.join("rpc-server.exe"), b"stub").unwrap();
        fs::write(path_ggml_rpc.join("ggml-rpc-server.exe"), b"stub").unwrap();
        fs::write(path_llama.join("llama-server.exe"), b"stub").unwrap();
        fs::write(path_unrelated.join("notepad.exe"), b"stub").unwrap();

        let fake_profile = tmp.path().join("UserHome");
        let fake_local_app = tmp.path().join("LocalAppData");
        let path_rpc_trailing = PathBuf::from(format!("{}\\", path_rpc.display()));
        let joined_path = std::env::join_paths([
            path_unrelated.as_path(),
            path_rpc.as_path(),
            path_ggml_rpc.as_path(),
            path_llama.as_path(),
            path_rpc_trailing.as_path(), // duplicate on PATH with trailing slash
        ])
        .unwrap();

        let dirs = discover_local_llama_engine_dirs_with_env(
            Some(&configured),
            Some(&fake_profile.to_string_lossy()),
            Some(&fake_local_app.to_string_lossy()),
            Some(joined_path.as_os_str()),
        );

        assert_eq!(dirs[0], configured);
        assert!(dirs.contains(&fake_profile.join("local-aide").join("engine")));
        assert!(dirs.contains(&fake_profile.join("local-aide").join("engine").join("bin")));
        assert!(dirs.contains(&fake_local_app.join("llama.cpp")));
        assert!(dirs.contains(&fake_local_app.join("Programs").join("llama.cpp")));
        assert!(dirs.contains(&PathBuf::from(r"C:\llama.cpp")));
        assert!(dirs.contains(&PathBuf::from(r"A:\llama.cpp")));
        assert!(dirs.contains(&path_rpc));
        assert!(dirs.contains(&path_ggml_rpc));
        assert!(dirs.contains(&path_llama));
        assert!(!dirs.contains(&path_unrelated));

        // Verify trailing-slash & case-insensitive deduplication against static C:\llama.cpp
        let dedup_static = discover_local_llama_engine_dirs_with_env(
            Some(Path::new(r"c:/llama.cpp/")),
            None,
            None,
            None,
        );
        assert_eq!(
            dedup_static
                .iter()
                .filter(|d| normalize_dir_dedup_key(d) == normalize_dir_dedup_key(Path::new(r"C:\llama.cpp")))
                .count(),
            1
        );

        // Verify exact deduplication
        let unique_keys: HashSet<String> = dirs.iter().map(|d| normalize_dir_dedup_key(d)).collect();
        assert_eq!(unique_keys.len(), dirs.len());

        // Public wrapper always returns configured dir first plus static candidates
        let pub_dirs = discover_local_llama_engine_dirs(Some(&configured));
        assert_eq!(pub_dirs.first(), Some(&configured));
        assert!(pub_dirs.contains(&PathBuf::from(r"C:\llama.cpp")));
        assert!(pub_dirs.contains(&PathBuf::from(r"A:\llama.cpp")));
    }

    #[test]
    fn recognizes_oflo_v8_rpc_and_engine_executables() {
        assert!(is_valid_rpc_server_exe("oflo-rpc.exe"));
        assert!(is_valid_rpc_server_exe("OFLO-RPC.EXE"));
        assert!(RPC_SERVER_EXE_NAMES.contains(&"oflo-rpc.exe"));

        let tmp = TempDir::new().unwrap();
        let bin = tmp.path().join("bin");
        fs::create_dir_all(&bin).unwrap();
        fs::write(bin.join("oflo-rpc.exe"), b"v8-rpc").unwrap();
        assert_eq!(find_rpc_server_exe(tmp.path()), Some(bin.join("oflo-rpc.exe")));

        let path_v8 = tmp.path().join("path-v8");
        fs::create_dir_all(&path_v8).unwrap();
        fs::write(path_v8.join("oflo-engine.exe"), b"v8-engine").unwrap();
        let joined = std::env::join_paths([path_v8.as_path()]).unwrap();
        let dirs = discover_local_llama_engine_dirs_with_env(None, None, None, Some(&joined));
        assert!(dirs.contains(&path_v8));
    }
}
