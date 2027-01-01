//! Unified self-healing & crash-safe persistence primitives for `oflo-core`.
//!
//! Provides:
//! - [`CircuitBreaker`]: `Closed -> Open -> HalfOpen { probe_in_flight }` state machine with
//!   jittered exponential cooldown, configurable failure threshold, and strict fail-fast bypass.
//! - [`write_atomic_file_safe`]: crash-safe atomic write (`<target>.tmp.<pid>.<nonce>` ->
//!   `sync_data()` -> Windows `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`
//!   with bounded retry on sharing violation / Unix `fs::rename`), NEVER pre-deleting `<target>`.
//! - [`write_atomic_with_backup`] / [`write_json_atomic_with_backup`]: validates existing
//!   `<target>` before rotating to `<target>.bak` so corrupt primaries never clobber valid backups.
//! - [`read_json_or_restore_backup`]: UTF-8 BOM-safe JSON loader that quarantines corrupt files
//!   to `<target>.corrupt.<ts>` (capped at 3 files) and atomically restores `<target>.bak`.
//! - [`CachedJsonFile`]: `(mtime, len)`-cached JSON file wrapper with backup recovery.
//! - [`with_file_lock`] & [`is_pid_alive`]: cross-process advisory lockfile with PID-liveness-verified
//!   stale lock reaping.

use rand::Rng;
use serde::de::DeserializeOwned;
use serde::Serialize;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_QUARANTINE_FILES: usize = 3;
const STALE_LOCK_SECS: u64 = 15;
const LOCK_MAX_WAIT_MS: u64 = 2000;

static ATOMIC_TMP_NONCE: AtomicU64 = AtomicU64::new(0);
static CORRUPT_SEQ: AtomicU64 = AtomicU64::new(0);

// ============================================================================
// CircuitBreaker (Closed -> Open -> HalfOpen { probe_in_flight })
// ============================================================================

/// Observable state of a [`CircuitBreaker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CircuitState {
    Closed { consecutive_failures: u32 },
    Open { opened_at: Instant, cooldown: Duration },
    HalfOpen { probe_in_flight: bool },
}

struct CircuitBreakerInner {
    state: CircuitState,
    open_trips: u32,
}

/// Thread-safe circuit breaker enforcing `Closed -> Open -> HalfOpen { probe_in_flight }`
/// with jittered exponential cooldown and strict fail-fast bypass.
pub struct CircuitBreaker {
    failure_threshold: u32,
    base_cooldown: Duration,
    max_cooldown: Duration,
    jitter_ratio: f64,
    inner: Mutex<CircuitBreakerInner>,
}

impl CircuitBreaker {
    pub fn new(failure_threshold: u32, base_cooldown: Duration, max_cooldown: Duration) -> Self {
        let base = base_cooldown.max(Duration::from_millis(1));
        let max_cd = max_cooldown.max(base);
        Self {
            failure_threshold: failure_threshold.max(1),
            base_cooldown: base,
            max_cooldown: max_cd,
            jitter_ratio: 0.20,
            inner: Mutex::new(CircuitBreakerInner {
                state: CircuitState::Closed {
                    consecutive_failures: 0,
                },
                open_trips: 0,
            }),
        }
    }

    pub fn with_jitter_ratio(mut self, jitter_ratio: f64) -> Self {
        self.jitter_ratio = jitter_ratio.clamp(0.0, 0.5);
        self
    }

    pub fn failure_threshold(&self) -> u32 {
        self.failure_threshold
    }

    pub fn state(&self) -> CircuitState {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).state
    }

    /// Returns `true` when the breaker is actively rejecting requests right now.
    pub fn is_open(&self) -> bool {
        self.is_open_at(Instant::now())
    }

    pub fn is_open_at(&self, now: Instant) -> bool {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.state {
            CircuitState::Closed { .. } => false,
            CircuitState::Open {
                opened_at,
                cooldown,
            } => now.saturating_duration_since(opened_at) < cooldown,
            CircuitState::HalfOpen { probe_in_flight } => probe_in_flight,
        }
    }

    /// Strict fail-fast gate: returns `true` iff the caller is permitted to execute a request.
    /// When transitioning from `Open` after cooldown expiry, admits exactly ONE probe request
    /// (`HalfOpen { probe_in_flight: true }`) and fails fast for all concurrent callers.
    pub fn allow_request(&self) -> bool {
        self.allow_request_at(Instant::now())
    }

    pub fn allow_request_at(&self, now: Instant) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.state {
            CircuitState::Closed { .. } => true,
            CircuitState::Open {
                opened_at,
                cooldown,
            } => {
                if now.saturating_duration_since(opened_at) >= cooldown {
                    guard.state = CircuitState::HalfOpen {
                        probe_in_flight: true,
                    };
                    true
                } else {
                    false
                }
            }
            CircuitState::HalfOpen { probe_in_flight } => {
                if probe_in_flight {
                    false
                } else {
                    guard.state = CircuitState::HalfOpen {
                        probe_in_flight: true,
                    };
                    true
                }
            }
        }
    }

    /// Records a successful request or probe, closing the circuit and resetting backoff.
    pub fn record_success(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.state = CircuitState::Closed {
            consecutive_failures: 0,
        };
        guard.open_trips = 0;
    }

    /// Records a failure; opens the circuit once `failure_threshold` is reached or immediately
    /// re-opens from `HalfOpen` with escalated jittered cooldown.
    pub fn record_failure(&self) {
        self.record_failure_at(Instant::now());
    }

    pub fn record_failure_at(&self, now: Instant) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match guard.state {
            CircuitState::Closed {
                consecutive_failures,
            } => {
                let next_failures = consecutive_failures.saturating_add(1);
                if next_failures >= self.failure_threshold {
                    guard.open_trips = guard.open_trips.saturating_add(1);
                    let cooldown = self.compute_jittered_cooldown(guard.open_trips);
                    guard.state = CircuitState::Open {
                        opened_at: now,
                        cooldown,
                    };
                } else {
                    guard.state = CircuitState::Closed {
                        consecutive_failures: next_failures,
                    };
                }
            }
            CircuitState::HalfOpen { .. } => {
                guard.open_trips = guard.open_trips.saturating_add(1);
                let cooldown = self.compute_jittered_cooldown(guard.open_trips);
                guard.state = CircuitState::Open {
                    opened_at: now,
                    cooldown,
                };
            }
            CircuitState::Open { cooldown, .. } => {
                guard.state = CircuitState::Open {
                    opened_at: now,
                    cooldown,
                };
            }
        }
    }

    pub fn reset(&self) {
        self.record_success();
    }

    fn compute_jittered_cooldown(&self, trip_count: u32) -> Duration {
        let shift = trip_count.saturating_sub(1).min(10);
        let factor = 1u64 << shift;
        let base_ms = self.base_cooldown.as_millis() as u64;
        let max_ms = self.max_cooldown.as_millis() as u64;
        let raw_ms = base_ms.saturating_mul(factor).min(max_ms).max(1);
        if self.jitter_ratio <= 0.0 {
            return Duration::from_millis(raw_ms);
        }
        let mut rng = rand::thread_rng();
        let lo = (1.0 - self.jitter_ratio).max(0.1);
        let hi = 1.0 + self.jitter_ratio;
        let mult: f64 = rng.gen_range(lo..=hi);
        let jittered_ms = ((raw_ms as f64) * mult).round().max(1.0) as u64;
        Duration::from_millis(jittered_ms.min(max_ms.saturating_mul(2).max(1)))
    }
}

// ============================================================================
// Crash-Safe Atomic Writes, Backups & BOM-Safe Corrupt Quarantine
// ============================================================================

/// Strips a leading UTF-8 BOM (`\u{feff}`) if present.
#[inline]
pub fn strip_utf8_bom(s: &str) -> &str {
    s.trim_start_matches('\u{feff}')
}

/// Computes `<target>.bak` adjacent to `path`.
pub fn backup_path_for(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| OsString::from("oflo"));
    name.push(".bak");
    path.with_file_name(name)
}

fn temp_path_for(path: &Path) -> PathBuf {
    let nonce = ATOMIC_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
    let mut name = path
        .file_name()
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| OsString::from("oflo"));
    name.push(format!(".tmp.{}.{nonce}", std::process::id()));
    path.with_file_name(name)
}

/// Crash-safe atomic file writer:
/// 1. Writes `<target>.tmp.<pid>.<atomic_nonce>` in the same directory.
/// 2. Calls `sync_data()` to flush bytes to storage before rename.
/// 3. Atomically replaces `<target>` WITHOUT pre-deleting `<target>`:
///    - Windows: `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` with bounded
///      retry on `ERROR_SHARING_VIOLATION` / `ERROR_ACCESS_DENIED`.
///    - Unix: direct `fs::rename`.
/// 4. Unlinks the temporary file on any error.
pub fn write_atomic_file_safe(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let tmp = temp_path_for(path);
    let write_res = (|| -> io::Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_data()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }

    if let Err(err) = atomic_replace_file(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

/// Convenience UTF-8 wrapper around [`write_atomic_file_safe`].
pub fn write_atomic_str_safe(path: &Path, content: &str) -> io::Result<()> {
    write_atomic_file_safe(path, content.as_bytes())
}

#[cfg(windows)]
fn atomic_replace_file(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION};
    use windows_sys::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };

    const BACKOFF_MS: [u64; 8] = [5, 10, 20, 40, 60, 80, 100, 120];
    let src_w: Vec<u16> = src.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let dst_w: Vec<u16> = dst.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let flags = MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH;

    for (attempt, &delay_ms) in BACKOFF_MS.iter().enumerate() {
        let ok = unsafe { MoveFileExW(src_w.as_ptr(), dst_w.as_ptr(), flags) };
        if ok != 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        let raw = err.raw_os_error().map(|c| c as u32);
        let retryable = matches!(raw, Some(ERROR_SHARING_VIOLATION | ERROR_ACCESS_DENIED));
        if !retryable || attempt + 1 == BACKOFF_MS.len() {
            return Err(err);
        }
        std::thread::sleep(Duration::from_millis(delay_ms));
    }
    Err(io::Error::other("atomic MoveFileExW retry budget exhausted"))
}

#[cfg(not(windows))]
fn atomic_replace_file(src: &Path, dst: &Path) -> io::Result<()> {
    fs::rename(src, dst)
}

/// Atomically writes `content` to `path`, first rotating an existing valid `<target>` to
/// `<target>.bak`. Existing bytes are checked with `validate_existing` so a corrupt primary file
/// NEVER overwrites a healthy `.bak`.
pub fn write_atomic_with_backup<F>(
    path: &Path,
    content: &[u8],
    validate_existing: F,
) -> io::Result<Option<PathBuf>>
where
    F: FnOnce(&[u8]) -> bool,
{
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let backup = backup_path_for(path);
    let created_backup = if path.is_file() {
        match fs::read(path) {
            Ok(existing) if validate_existing(&existing) => {
                write_atomic_file_safe(&backup, &existing)?;
                Some(backup)
            }
            _ => None,
        }
    } else {
        None
    };

    write_atomic_file_safe(path, content)?;
    Ok(created_backup)
}

/// Returns `true` when `bytes` is valid UTF-8 (BOM-safe) JSON.
pub fn is_valid_json_bytes(bytes: &[u8]) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(strip_utf8_bom(text)).is_ok()
}

/// Pretty-prints `value` as JSON (`+ "\n"`) and atomically writes it via [`write_atomic_with_backup`],
/// validating existing `<target>` as JSON before rotating to `<target>.bak`.
pub fn write_json_atomic_with_backup<T: Serialize>(
    path: &Path,
    value: &T,
) -> io::Result<Option<PathBuf>> {
    let json = serde_json::to_string_pretty(value)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    let payload = format!("{json}\n");
    write_atomic_with_backup(path, payload.as_bytes(), is_valid_json_bytes)
}

/// Restores `<target>` atomically from `<target>.bak` when `.bak` exists and passes `validate_backup`.
pub fn restore_backup_if_valid<F>(path: &Path, validate_backup: F) -> io::Result<bool>
where
    F: FnOnce(&[u8]) -> bool,
{
    let backup = backup_path_for(path);
    if !backup.is_file() {
        return Ok(false);
    }
    let bak_bytes = fs::read(&backup)?;
    if !validate_backup(&bak_bytes) {
        return Ok(false);
    }
    write_atomic_file_safe(path, &bak_bytes)?;
    Ok(true)
}

pub fn quarantine_corrupt_file(path: &Path, raw_bytes: &[u8]) {
    let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
        return;
    };
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let seq = CORRUPT_SEQ.fetch_add(1, Ordering::Relaxed);
    let corrupt_name = format!("{file_name}.corrupt.{ts_ms}.{seq}");
    let corrupt_path = path.with_file_name(corrupt_name);
    let _ = write_atomic_file_safe(&corrupt_path, raw_bytes);

    let Some(parent) = path.parent() else {
        return;
    };
    let prefix = format!("{file_name}.corrupt.");
    let Ok(rd) = fs::read_dir(parent) else {
        return;
    };
    let mut quarantined: Vec<(SystemTime, String, PathBuf)> = rd
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with(&prefix) {
                return None;
            }
            let mtime = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .unwrap_or(UNIX_EPOCH);
            Some((mtime, name, entry.path()))
        })
        .collect();

    if quarantined.len() > MAX_QUARANTINE_FILES {
        // Keep the newest MAX_QUARANTINE_FILES entries; remove oldest.
        quarantined.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (_, _, old_path) in quarantined.into_iter().skip(MAX_QUARANTINE_FILES) {
            let _ = fs::remove_file(old_path);
        }
    }
}

fn parse_json_bytes_bom_safe<T: DeserializeOwned>(bytes: &[u8]) -> Option<T> {
    let text = std::str::from_utf8(bytes).ok()?;
    serde_json::from_str::<T>(strip_utf8_bom(text)).ok()
}

/// Reads and deserializes JSON from `path` (UTF-8 BOM-safe).
/// If `path` is corrupt, quarantines it to `<target>.corrupt.<ts>` (capped at 3 files) and attempts
/// to restore `<target>.bak` atomically. Also restores `<target>.bak` when `<target>` is missing.
pub fn read_json_or_restore_backup<T: DeserializeOwned>(path: &Path) -> Option<T> {
    if path.is_file() {
        if let Ok(raw_bytes) = fs::read(path) {
            if let Some(parsed) = parse_json_bytes_bom_safe::<T>(&raw_bytes) {
                return Some(parsed);
            }
            quarantine_corrupt_file(path, &raw_bytes);
        }
    }

    let backup = backup_path_for(path);
    if backup.is_file() {
        if let Ok(bak_bytes) = fs::read(&backup) {
            if let Some(parsed) = parse_json_bytes_bom_safe::<T>(&bak_bytes) {
                let _ = write_atomic_file_safe(path, &bak_bytes);
                return Some(parsed);
            }
        }
    }
    None
}

// ============================================================================
// CachedJsonFile<T> (mtime + len cached with .bak self-healing)
// ============================================================================

type CachedEntry<T> = (Option<SystemTime>, u64, u64, T);

fn json_content_hash(bytes: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

/// Thread-safe JSON file accessor cached by `(mtime, len, content hash)` and backed by
/// [`read_json_or_restore_backup`] and [`write_json_atomic_with_backup`].
/// Content hashing catches same-second rewrites that keep the same byte length.
/// Cloning shares the underlying cache across clones.
pub struct CachedJsonFile<T> {
    path: PathBuf,
    cache: Arc<Mutex<Option<CachedEntry<T>>>>,
}

impl<T> Clone for CachedJsonFile<T> {
    fn clone(&self) -> Self {
        Self {
            path: self.path.clone(),
            cache: Arc::clone(&self.cache),
        }
    }
}

impl<T> std::fmt::Debug for CachedJsonFile<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedJsonFile")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl<T> CachedJsonFile<T> {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            cache: Arc::new(Mutex::new(None)),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn invalidate(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            *guard = None;
        }
    }

    /// Updates the in-memory cache with `value` keyed to the file's current identity.
    pub fn store_cached(&self, value: T) {
        if let (Ok(meta), Ok(bytes)) = (fs::metadata(&self.path), fs::read(&self.path)) {
            self.store_cached_sig(
                value,
                meta.modified().ok(),
                meta.len(),
                json_content_hash(&bytes),
            );
        } else {
            self.invalidate();
        }
    }

    fn store_cached_sig(&self, value: T, mtime: Option<SystemTime>, len: u64, hash: u64) {
        *self.cache.lock().unwrap_or_else(|e| e.into_inner()) = Some((mtime, len, hash, value));
    }
}

impl<T: DeserializeOwned + Clone> CachedJsonFile<T> {
    /// Loads `T` from cache if `(mtime, len)` matches, otherwise reads from disk (with BOM-safe
    /// parsing, corrupt quarantine, and `.bak` restore) and refreshes the cache.
    pub fn load_or_restore(&self) -> Option<T> {
        self.load_or_restore_with(|v| v)
    }

    /// Like [`Self::load_or_restore`], applying `post_load` (e.g. config sanitization) before
    /// storing in the cache.
    pub fn load_or_restore_with<F>(&self, post_load: F) -> Option<T>
    where
        F: FnOnce(T) -> T,
    {
        let before = fs::metadata(&self.path).ok();
        let bytes_before = fs::read(&self.path).ok();
        if let (Some(ref meta), Some(ref bytes)) = (&before, &bytes_before) {
            let mtime = meta.modified().ok();
            let len = meta.len();
            let hash = json_content_hash(bytes);
            {
                let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((cm, cl, ch, ref cached)) = *guard {
                    if cm == mtime && cl == len && ch == hash {
                        return Some(cached.clone());
                    }
                }
            }
        }

        let loaded = read_json_or_restore_backup::<T>(&self.path)?;
        let after = fs::metadata(&self.path).ok();
        let bytes_after = fs::read(&self.path).ok();
        let transformed = post_load(loaded);
        // Only publish the cache when the file identity stayed stable across the read.
        // Stamping a post-read mtime onto bytes loaded before a concurrent writer finished
        // would pin stale JSON until the next unrelated metadata change.
        match (before, after, bytes_after) {
            (Some(b), Some(a), Some(bytes))
                if b.modified().ok() == a.modified().ok() && b.len() == a.len() =>
            {
                self.store_cached_sig(
                    transformed.clone(),
                    a.modified().ok(),
                    a.len(),
                    json_content_hash(&bytes),
                );
            }
            _ => self.invalidate(),
        }
        Some(transformed)
    }
}

impl<T: Serialize + Clone> CachedJsonFile<T> {
    /// Atomically writes `value` with `.bak` rotation and refreshes the `(mtime, len)` cache.
    pub fn save_with_backup(&self, value: &T) -> io::Result<Option<PathBuf>> {
        let bak = write_json_atomic_with_backup(&self.path, value)?;
        self.store_cached(value.clone());
        Ok(bak)
    }
}

// ============================================================================
// PID-Liveness-Verified Cross-Process Advisory File Lock
// ============================================================================

/// Returns `true` iff OS process `pid` is currently alive.
#[cfg(windows)]
pub fn is_pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, ERROR_ACCESS_DENIED, STILL_ACTIVE,
    };
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    if pid == 0 {
        return false;
    }
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        // Elevated/protected process owned by another security context is still alive.
        return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
    }
    let mut exit_code: u32 = 0;
    let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
    unsafe { CloseHandle(handle) };
    ok != 0 && exit_code == STILL_ACTIVE as u32
}

/// Returns `true` iff OS process `pid` is currently alive.
#[cfg(not(windows))]
pub fn is_pid_alive(pid: u32) -> bool {
    pid > 0 && Path::new(&format!("/proc/{pid}")).exists()
}

/// Returns `true` iff OS process `pid` is currently alive.
pub fn is_process_alive(pid: u32) -> bool {
    is_pid_alive(pid)
}

/// Snapshot of local LoRA training lock / pause-for-query state migrated out of legacy `lan_server.rs`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrainingLockState {
    pub active_locked: bool,
    pub pid_alive: bool,
    pub live_pid: u32,
    pub paused_for_query: bool,
    pub reason: String,
}

const PIPE_RING_BUFFER_LINES: usize = 40;

/// Bounded ring buffer for child stdout/stderr draining without blocking OS pipes.
#[derive(Debug, Default)]
pub struct PipeRingBuffer {
    lines: Mutex<std::collections::VecDeque<String>>,
}

impl PipeRingBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, line: String) {
        let mut guard = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= PIPE_RING_BUFFER_LINES {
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
/// noisy daemons (>64 KB output) can NEVER fill Windows OS pipe buffers and deadlock.
pub fn spawn_child_pipe_drainers(
    child: &mut tokio::process::Child,
    ring: Arc<PipeRingBuffer>,
) -> Vec<tokio::task::JoinHandle<()>> {
    use tokio::io::{AsyncBufReadExt, BufReader};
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

fn parse_lock_pid(lock_path: &Path) -> Option<u32> {
    let raw = fs::read_to_string(lock_path).ok()?;
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("pid=") {
            if let Ok(pid) = rest.trim().parse::<u32>() {
                if pid > 0 {
                    return Some(pid);
                }
            }
        }
    }
    None
}

fn should_reap_stale_lock(lock_path: &Path) -> bool {
    if let Some(pid) = parse_lock_pid(lock_path) {
        // Never reap a lock held by a live process (including our own PID).
        return pid != std::process::id() && !is_pid_alive(pid);
    }
    // Unparseable or empty lockfile (e.g. writer crashed mid-create): reap only after grace period
    // so we never race a peer that just called create_new(true) and is writing its PID line.
    fs::metadata(lock_path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|mtime| SystemTime::now().duration_since(mtime).ok())
        .is_some_and(|age| age > Duration::from_secs(STALE_LOCK_SECS))
}

/// Windows-safe cross-process advisory lockfile guard using `create_new(true)` with
/// PID-liveness-verified stale lock reaping:
/// - Immediately reaps locks whose recorded `pid=<u32>` is verified dead.
/// - Never reaps a lock held by a live PID.
/// - Reaps empty/corrupt lockfiles only after 15 seconds.
/// - Guarantees lockfile removal on normal return or panic via RAII `Drop`.
/// - Fails open after bounded wait (~2s) so interactive hooks never deadlock.
pub fn with_file_lock<T>(lock_path: &Path, f: impl FnOnce() -> T) -> T {
    struct LockGuard<'a> {
        path: &'a Path,
        acquired: bool,
    }
    impl Drop for LockGuard<'_> {
        fn drop(&mut self) {
            if self.acquired {
                let _ = fs::remove_file(self.path);
            }
        }
    }

    if let Some(parent) = lock_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }

    let deadline = Instant::now() + Duration::from_millis(LOCK_MAX_WAIT_MS);
    let mut backoff_ms: u64 = 5;
    let mut acquired = false;

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "pid={}", std::process::id());
                let _ = file.flush();
                acquired = true;
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                if should_reap_stale_lock(lock_path) {
                    let _ = fs::remove_file(lock_path);
                    continue;
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(backoff_ms));
                backoff_ms = (backoff_ms + 5).min(40);
            }
            Err(_) => {
                break;
            }
        }
    }

    let _guard = LockGuard {
        path: lock_path,
        acquired,
    };
    f()
}

// ============================================================================
// Stale PID File Cleanup & Port-Squatter Detection / Remediation
// ============================================================================

/// Outcome of inspecting and cleaning a tracked service `*.pid` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PidFileCleanupResult {
    pub pid_path: PathBuf,
    pub removed_stale_pid: Option<u32>,
    pub live_pid: Option<u32>,
    pub was_corrupt: bool,
}

/// Inspects `pid_path` and automatically removes it if it is empty/corrupt or references a dead PID.
/// If the recorded PID is still alive, leaves the file intact and reports `live_pid: Some(pid)`.
pub fn cleanup_stale_pid_file(pid_path: &Path) -> PidFileCleanupResult {
    let mut res = PidFileCleanupResult {
        pid_path: pid_path.to_path_buf(),
        removed_stale_pid: None,
        live_pid: None,
        was_corrupt: false,
    };
    if !pid_path.is_file() {
        return res;
    }
    match fs::read_to_string(pid_path) {
        Ok(raw) => match raw.trim().parse::<u32>() {
            Ok(pid) if pid > 0 => {
                if is_pid_alive(pid) {
                    res.live_pid = Some(pid);
                } else {
                    let _ = fs::remove_file(pid_path);
                    res.removed_stale_pid = Some(pid);
                }
            }
            _ => {
                let _ = fs::remove_file(pid_path);
                res.was_corrupt = true;
            }
        },
        Err(_) => {
            let _ = fs::remove_file(pid_path);
            res.was_corrupt = true;
        }
    }
    res
}

/// Atomically writes a service PID file (`<pid>\n`).
pub fn write_pid_file(pid_path: &Path, pid: u32) -> io::Result<()> {
    write_atomic_str_safe(pid_path, &format!("{pid}\n"))
}

/// A process observed listening on a TCP port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortSquatterProcess {
    pub pid: u32,
    pub image_name: String,
}

/// Result of checking and remediating a TCP port before spawning a managed Oflo service.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PortRemediationOutcome {
    /// Port was already free and bindable.
    AlreadyFree,
    /// Port was held by stale Oflo/reclaimable processes which were terminated and cleared.
    ReclaimedFromOflo {
        port: u16,
        reclaimed: Vec<PortSquatterProcess>,
    },
    /// Port is held by an external (non-reclaimable) process or did not free within the timeout.
    BlockedByExternal {
        port: u16,
        blockers: Vec<PortSquatterProcess>,
    },
}

/// Fast `<0.1 ms` probe checking whether `host:port` can be bound right now.
pub fn probe_port_bindable(host: &str, port: u16) -> bool {
    std::net::TcpListener::bind((host, port)).is_ok()
}

/// Returns the process image name for `pid` on Windows (best-effort) or Unix (`/proc/<pid>/comm`).
#[cfg(windows)]
pub fn query_process_image_name(pid: u32) -> Option<String> {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    if pid == 0 {
        return None;
    }
    let mut tl = Command::new("tasklist");
    tl.args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(0x0800_0000);
    let out = tl.output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().next()?.trim();
    if !line.starts_with('"') {
        return None;
    }
    let first = line.trim_start_matches('"').split('"').next()?.trim();
    if first.is_empty() {
        None
    } else {
        Some(first.to_string())
    }
}

#[cfg(not(windows))]
pub fn query_process_image_name(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    fs::read_to_string(format!("/proc/{pid}/comm"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Discovers TCP `LISTENING` processes bound to `port`.
#[cfg(windows)]
pub fn list_listening_processes_on_port(port: u16) -> Vec<PortSquatterProcess> {
    use std::os::windows::process::CommandExt;
    use std::process::{Command, Stdio};
    let mut cmd = Command::new("netstat");
    cmd.args(["-ano", "-p", "TCP"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(0x0800_0000);
    let Ok(out) = cmd.output() else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let port_suffix = format!(":{port}");
    let mut pids = Vec::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 5
            && cols[0].eq_ignore_ascii_case("TCP")
            && cols[1].ends_with(&port_suffix)
            && cols[3].eq_ignore_ascii_case("LISTENING")
        {
            if let Ok(pid) = cols[4].parse::<u32>() {
                if pid > 0 && !pids.contains(&pid) {
                    pids.push(pid);
                }
            }
        }
    }
    pids.into_iter()
        .map(|pid| PortSquatterProcess {
            pid,
            image_name: query_process_image_name(pid).unwrap_or_else(|| "unknown".to_string()),
        })
        .collect()
}

#[cfg(not(windows))]
pub fn list_listening_processes_on_port(port: u16) -> Vec<PortSquatterProcess> {
    use std::process::{Command, Stdio};
    let Ok(out) = Command::new("lsof")
        .args(["-nP", &format!("-iTCP:{port}"), "-sTCP:LISTEN", "-t"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let mut pids = Vec::new();
    for line in text.lines() {
        if let Ok(pid) = line.trim().parse::<u32>() {
            if pid > 0 && !pids.contains(&pid) {
                pids.push(pid);
            }
        }
    }
    pids.into_iter()
        .map(|pid| PortSquatterProcess {
            pid,
            image_name: query_process_image_name(pid).unwrap_or_else(|| "unknown".to_string()),
        })
        .collect()
}

fn terminate_pid_fast(pid: u32) -> bool {
    if pid == 0 || pid == std::process::id() {
        return false;
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use std::process::{Command, Stdio};
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{
            OpenProcess, TerminateProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE,
            PROCESS_TERMINATE,
        };
        let handle = unsafe { OpenProcess(PROCESS_TERMINATE | PROCESS_SYNCHRONIZE, 0, pid) };
        if !handle.is_null() {
            let term_ok = unsafe { TerminateProcess(handle, 1) } != 0;
            if term_ok {
                let wait_rc = unsafe { WaitForSingleObject(handle, 1200) };
                unsafe { CloseHandle(handle) };
                if wait_rc == WAIT_OBJECT_0 || !is_pid_alive(pid) {
                    return true;
                }
            } else {
                unsafe { CloseHandle(handle) };
            }
        }
        let mut cmd = Command::new("taskkill");
        cmd.args(["/F", "/T", "/PID", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000);
        cmd.status().is_ok_and(|s| s.success())
    }
    #[cfg(not(windows))]
    {
        use std::process::{Command, Stdio};
        Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
    }
}

/// Checks whether `127.0.0.1:port` is free; if occupied, inspects the listening process(es) and
/// terminates ONLY those whose image name matches one of `reclaimable_images` (case-insensitive
/// substring match, never killing the current process or unknown external services).
pub fn remediate_port_squatter(
    port: u16,
    reclaimable_images: &[&str],
    wait_timeout: Duration,
) -> PortRemediationOutcome {
    if probe_port_bindable("127.0.0.1", port) {
        return PortRemediationOutcome::AlreadyFree;
    }

    let listeners = list_listening_processes_on_port(port);
    let self_pid = std::process::id();
    let mut reclaimed = Vec::new();
    let mut blockers = Vec::new();

    for proc_info in listeners {
        let lower_img = proc_info.image_name.to_ascii_lowercase();
        let is_reclaimable = proc_info.pid != self_pid
            && reclaimable_images
                .iter()
                .any(|pat| !pat.is_empty() && lower_img.contains(&pat.to_ascii_lowercase()));
        if is_reclaimable {
            if terminate_pid_fast(proc_info.pid) {
                reclaimed.push(proc_info);
            } else {
                blockers.push(proc_info);
            }
        } else {
            blockers.push(proc_info);
        }
    }

    if !blockers.is_empty() {
        return PortRemediationOutcome::BlockedByExternal { port, blockers };
    }

    let deadline = Instant::now() + wait_timeout;
    while Instant::now() < deadline {
        if probe_port_bindable("127.0.0.1", port) {
            return PortRemediationOutcome::ReclaimedFromOflo { port, reclaimed };
        }
        std::thread::sleep(Duration::from_millis(25));
    }

    if probe_port_bindable("127.0.0.1", port) {
        PortRemediationOutcome::ReclaimedFromOflo { port, reclaimed }
    } else {
        PortRemediationOutcome::BlockedByExternal {
            port,
            blockers: list_listening_processes_on_port(port),
        }
    }
}

// ============================================================================
// Bounded Crash Watchdog (Exponential Backoff + Circuit Breaker)
// ============================================================================

/// Configuration for [`CrashWatchdog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrashWatchdogConfig {
    /// Maximum consecutive crashes before tripping the circuit breaker open (default `5`).
    pub max_consecutive_crashes: u32,
    /// Initial restart backoff delay (default `2 s`).
    pub base_backoff: Duration,
    /// Maximum exponential backoff delay (default `30 s`).
    pub max_backoff: Duration,
    /// Minimum healthy uptime required to reset `consecutive_crashes` to 0 (default `60 s`).
    pub stable_run_reset: Duration,
    /// Cooldown duration while circuit is open before allowing a half-open recovery probe (default `120 s`).
    pub circuit_open_cooldown: Duration,
}

impl Default for CrashWatchdogConfig {
    fn default() -> Self {
        Self {
            max_consecutive_crashes: 5,
            base_backoff: Duration::from_secs(2),
            max_backoff: Duration::from_secs(30),
            stable_run_reset: Duration::from_secs(60),
            circuit_open_cooldown: Duration::from_secs(120),
        }
    }
}

/// Decision returned by [`CrashWatchdog::record_exit_at`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatchdogDecision {
    /// Restart the managed process after `delay`.
    RestartAfter {
        attempt: u32,
        max_attempts: u32,
        delay: Duration,
    },
    /// Crash threshold exceeded; circuit breaker is open until `cooldown` elapses.
    CircuitOpen {
        crashes: u32,
        cooldown: Duration,
        reason: String,
    },
}

/// Serializable diagnostic snapshot of a [`CrashWatchdog`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CrashWatchdogSnapshot {
    pub service: String,
    pub consecutive_crashes: u32,
    pub total_crashes: u64,
    pub total_restarts: u64,
    pub circuit_open: bool,
    pub cooldown_remaining_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_exit_reason: Option<String>,
}

struct CrashWatchdogInner {
    started_at: Option<Instant>,
    consecutive_crashes: u32,
    total_crashes: u64,
    total_restarts: u64,
    circuit_open_until: Option<Instant>,
    circuit_trips: u32,
    last_exit_reason: Option<String>,
}

/// Thread-safe bounded crash watchdog with exponential backoff and circuit breaker for managed
/// `oflo-engine`, `oflo-rpc`, or `WorkerAgent` processes.
pub struct CrashWatchdog {
    service: String,
    config: CrashWatchdogConfig,
    inner: Mutex<CrashWatchdogInner>,
}

impl CrashWatchdog {
    pub fn new(service: impl Into<String>, config: CrashWatchdogConfig) -> Self {
        Self {
            service: service.into(),
            config: CrashWatchdogConfig {
                max_consecutive_crashes: config.max_consecutive_crashes.max(1),
                base_backoff: config.base_backoff.max(Duration::from_millis(10)),
                max_backoff: config.max_backoff.max(config.base_backoff.max(Duration::from_millis(10))),
                stable_run_reset: config.stable_run_reset,
                circuit_open_cooldown: config.circuit_open_cooldown.max(Duration::from_millis(50)),
            },
            inner: Mutex::new(CrashWatchdogInner {
                started_at: None,
                consecutive_crashes: 0,
                total_crashes: 0,
                total_restarts: 0,
                circuit_open_until: None,
                circuit_trips: 0,
                last_exit_reason: None,
            }),
        }
    }

    pub fn record_start(&self) {
        self.record_start_at(Instant::now());
    }

    pub fn record_start_at(&self, now: Instant) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.started_at = Some(now);
        st.total_restarts = st.total_restarts.saturating_add(1);
    }

    /// Returns `true` when the circuit breaker is NOT currently blocking restarts.
    pub fn can_attempt_restart_at(&self, now: Instant) -> bool {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.circuit_open_until.is_none_or(|until| now >= until)
    }

    pub fn record_exit(&self, reason: impl Into<String>) -> WatchdogDecision {
        self.record_exit_at(Instant::now(), reason)
    }

    /// Records an unexpected exit of the supervised service and computes the next bounded
    /// backoff delay or trips the circuit breaker open.
    pub fn record_exit_at(&self, now: Instant, reason: impl Into<String>) -> WatchdogDecision {
        let reason_str = reason.into();
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(started) = st.started_at {
            if now.saturating_duration_since(started) >= self.config.stable_run_reset {
                st.consecutive_crashes = 0;
                st.circuit_trips = 0;
            }
        }
        st.started_at = None;
        st.total_crashes = st.total_crashes.saturating_add(1);
        st.consecutive_crashes = st.consecutive_crashes.saturating_add(1);
        st.last_exit_reason = Some(reason_str.clone());

        if st.consecutive_crashes > self.config.max_consecutive_crashes {
            st.circuit_trips = st.circuit_trips.saturating_add(1);
            let mult = 1u32 << st.circuit_trips.saturating_sub(1).min(3);
            let cooldown = self
                .config
                .circuit_open_cooldown
                .saturating_mul(mult)
                .min(self.config.circuit_open_cooldown.saturating_mul(4));
            st.circuit_open_until = Some(now + cooldown);
            // Reset consecutive counter so the half-open probe after cooldown gets one clean attempt.
            st.consecutive_crashes = self.config.max_consecutive_crashes;
            return WatchdogDecision::CircuitOpen {
                crashes: st.consecutive_crashes.saturating_add(1),
                cooldown,
                reason: format!(
                    "[OFLO_ERR_WATCHDOG_OPEN] '{}' crashed repeatedly ({reason_str}); pausing restarts for {}s",
                    self.service,
                    cooldown.as_secs()
                ),
            };
        }

        let shift = st.consecutive_crashes.saturating_sub(1).min(10);
        let delay = self
            .config
            .base_backoff
            .saturating_mul(1u32 << shift)
            .min(self.config.max_backoff);
        st.circuit_open_until = None;
        WatchdogDecision::RestartAfter {
            attempt: st.consecutive_crashes,
            max_attempts: self.config.max_consecutive_crashes,
            delay,
        }
    }

    pub fn reset(&self) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.consecutive_crashes = 0;
        st.circuit_open_until = None;
        st.circuit_trips = 0;
        st.last_exit_reason = None;
    }

    pub fn snapshot(&self) -> CrashWatchdogSnapshot {
        self.snapshot_at(Instant::now())
    }

    pub fn snapshot_at(&self, now: Instant) -> CrashWatchdogSnapshot {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let cooldown_remaining_ms = st
            .circuit_open_until
            .and_then(|until| until.checked_duration_since(now))
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        CrashWatchdogSnapshot {
            service: self.service.clone(),
            consecutive_crashes: st.consecutive_crashes,
            total_crashes: st.total_crashes,
            total_restarts: st.total_restarts,
            circuit_open: cooldown_remaining_ms > 0,
            cooldown_remaining_ms,
            last_exit_reason: st.last_exit_reason.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use tempfile::TempDir;

    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    struct SampleDoc {
        version: u32,
        name: String,
    }

    #[test]
    fn circuit_breaker_transitions_closed_open_half_open_and_strict_probe() {
        let cb = CircuitBreaker::new(2, Duration::from_secs(5), Duration::from_secs(60))
            .with_jitter_ratio(0.0);
        let t0 = Instant::now();

        assert!(cb.allow_request_at(t0));
        cb.record_failure_at(t0);
        assert!(matches!(
            cb.state(),
            CircuitState::Closed {
                consecutive_failures: 1
            }
        ));
        assert!(cb.allow_request_at(t0));

        // 2nd failure trips Open
        cb.record_failure_at(t0);
        assert!(matches!(cb.state(), CircuitState::Open { .. }));
        assert!(!cb.allow_request_at(t0 + Duration::from_secs(4)));
        assert!(cb.is_open_at(t0 + Duration::from_secs(4)));

        // Cooldown elapsed -> admits EXACTLY ONE HalfOpen probe, rejects concurrent callers
        let t1 = t0 + Duration::from_secs(5);
        assert!(cb.allow_request_at(t1));
        assert_eq!(
            cb.state(),
            CircuitState::HalfOpen {
                probe_in_flight: true
            }
        );
        assert!(!cb.allow_request_at(t1));

        // Probe failure immediately re-opens with doubled cooldown (10s)
        cb.record_failure_at(t1);
        assert!(matches!(
            cb.state(),
            CircuitState::Open { cooldown, .. } if cooldown == Duration::from_secs(10)
        ));
        assert!(!cb.allow_request_at(t1 + Duration::from_secs(9)));

        // Cooldown elapsed -> probe succeeds -> returns to Closed
        let t2 = t1 + Duration::from_secs(10);
        assert!(cb.allow_request_at(t2));
        cb.record_success();
        assert_eq!(
            cb.state(),
            CircuitState::Closed {
                consecutive_failures: 0
            }
        );
        assert!(cb.allow_request_at(t2));
    }

    #[test]
    fn write_atomic_with_backup_quarantine_and_bom_safe_restore() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("state.json");

        let v1 = SampleDoc {
            version: 1,
            name: "alpha".into(),
        };
        let v2 = SampleDoc {
            version: 2,
            name: "beta".into(),
        };

        // First write has no prior file -> no .bak yet
        assert!(write_json_atomic_with_backup(&target, &v1).unwrap().is_none());
        // Second write rotates v1 -> .bak
        let bak = write_json_atomic_with_backup(&target, &v2)
            .unwrap()
            .expect("expected .bak");
        assert!(bak.is_file());

        // Overwrite primary with corrupt JSON 5 times -> quarantine capped at 3, .bak restored every time
        for i in 0..5 {
            fs::write(&target, format!("{{corrupt-json-{i}")).unwrap();
            let recovered: SampleDoc = read_json_or_restore_backup(&target).expect("restored .bak");
            assert_eq!(recovered, v1);
        }
        let corrupt_count = fs::read_dir(tmp.path())
            .unwrap()
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("state.json.corrupt.")
            })
            .count();
        assert!(
            corrupt_count <= MAX_QUARANTINE_FILES,
            "expected <= {MAX_QUARANTINE_FILES} corrupt quarantine files, found {corrupt_count}"
        );

        // Corrupt primary must NOT overwrite healthy .bak when saving a new valid doc
        fs::write(&target, "{truncated").unwrap();
        let v3 = SampleDoc {
            version: 3,
            name: "gamma".into(),
        };
        assert!(write_json_atomic_with_backup(&target, &v3).unwrap().is_none());
        let bak_doc: SampleDoc =
            serde_json::from_str(&fs::read_to_string(&bak).unwrap()).unwrap();
        assert_eq!(bak_doc, v1, "corrupt primary must not clobber healthy .bak");

        // UTF-8 BOM-prefixed JSON loads cleanly via CachedJsonFile
        let bom_payload = format!("\u{feff}{}", serde_json::to_string(&v3).unwrap());
        write_atomic_str_safe(&target, &bom_payload).unwrap();
        let cached = CachedJsonFile::<SampleDoc>::new(&target);
        assert_eq!(cached.load_or_restore(), Some(v3.clone()));
        assert_eq!(cached.load_or_restore(), Some(v3));
    }

    #[test]
    fn cached_json_file_reload_sees_concurrent_writer() {
        let tmp = TempDir::new().unwrap();
        let target = tmp.path().join("cache.json");
        let v1 = SampleDoc {
            version: 1,
            name: "one".into(),
        };
        let v2 = SampleDoc {
            version: 2,
            name: "two".into(),
        };
        write_json_atomic_with_backup(&target, &v1).unwrap();
        let cached = CachedJsonFile::<SampleDoc>::new(&target);
        assert_eq!(cached.load_or_restore(), Some(v1));

        let cached_reader = cached.clone();
        let target_writer = target.clone();
        let writer = std::thread::spawn(move || {
            write_json_atomic_with_backup(&target_writer, &v2).unwrap();
        });
        writer.join().unwrap();
        assert_eq!(
            cached_reader.load_or_restore().map(|d| d.version),
            Some(2),
            "reader must observe the concurrent writer's document"
        );
    }

    #[test]
    fn with_file_lock_reaps_dead_pid_and_respects_live_pid() {
        let tmp = TempDir::new().unwrap();
        let lock_path = tmp.path().join("test.lock");

        // Dead PID (u32::MAX - 4 is not a valid running PID) gets reaped immediately
        fs::write(&lock_path, "pid=4294967290\n").unwrap();
        let ran = with_file_lock(&lock_path, || {
            let content = fs::read_to_string(&lock_path).unwrap_or_default();
            content.contains(&format!("pid={}", std::process::id()))
        });
        assert!(ran, "dead-PID lock should be reaped and re-acquired by current PID");
        assert!(!lock_path.exists(), "RAII LockGuard must remove lockfile on drop");
        assert!(is_pid_alive(std::process::id()));
        assert!(!is_pid_alive(0));
    }

    #[test]
    fn cleanup_stale_pid_file_removes_dead_and_corrupt_but_keeps_live() {
        let tmp = TempDir::new().unwrap();

        // 1. Dead PID -> removed
        let dead_path = tmp.path().join("oflo-engine.pid");
        fs::write(&dead_path, "4294967290\n").unwrap();
        let res_dead = cleanup_stale_pid_file(&dead_path);
        assert_eq!(res_dead.removed_stale_pid, Some(4294967290));
        assert!(res_dead.live_pid.is_none());
        assert!(!dead_path.exists());

        // 2. Corrupt PID -> removed
        let corrupt_path = tmp.path().join("jstack-router.pid");
        fs::write(&corrupt_path, "not-a-pid").unwrap();
        let res_corrupt = cleanup_stale_pid_file(&corrupt_path);
        assert!(res_corrupt.was_corrupt);
        assert!(!corrupt_path.exists());

        // 3. Live PID (current process) -> preserved
        let live_path = tmp.path().join("oflo-rpc.pid");
        write_pid_file(&live_path, std::process::id()).unwrap();
        let res_live = cleanup_stale_pid_file(&live_path);
        assert_eq!(res_live.live_pid, Some(std::process::id()));
        assert!(res_live.removed_stale_pid.is_none());
        assert!(live_path.exists());
    }

    #[test]
    fn remediate_port_squatter_reports_already_free_and_refuses_to_kill_external_self_listener() {
        // Bind an ephemeral loopback listener owned by THIS test process (non-reclaimable).
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let busy_port = listener.local_addr().unwrap().port();
        let outcome = remediate_port_squatter(
            busy_port,
            &["oflo-engine", "llama-server"],
            Duration::from_millis(200),
        );
        assert!(
            matches!(outcome, PortRemediationOutcome::BlockedByExternal { port, .. } if port == busy_port),
            "must never kill unknown/self process, got {outcome:?}"
        );
        drop(listener);

        // Now port is free -> AlreadyFree
        let free_outcome = remediate_port_squatter(
            busy_port,
            &["oflo-engine", "llama-server"],
            Duration::from_millis(200),
        );
        assert_eq!(free_outcome, PortRemediationOutcome::AlreadyFree);
    }

    #[test]
    fn crash_watchdog_exponential_backoff_circuit_breaker_and_stable_reset() {
        let wd = CrashWatchdog::new(
            "oflo-rpc",
            CrashWatchdogConfig {
                max_consecutive_crashes: 3,
                base_backoff: Duration::from_secs(2),
                max_backoff: Duration::from_secs(10),
                stable_run_reset: Duration::from_secs(60),
                circuit_open_cooldown: Duration::from_secs(30),
            },
        );
        let t0 = Instant::now();

        // Crash 1 -> 2s
        wd.record_start_at(t0);
        assert_eq!(
            wd.record_exit_at(t0 + Duration::from_secs(1), "segfault"),
            WatchdogDecision::RestartAfter {
                attempt: 1,
                max_attempts: 3,
                delay: Duration::from_secs(2),
            }
        );

        // Crash 2 -> 4s
        wd.record_start_at(t0 + Duration::from_secs(3));
        assert_eq!(
            wd.record_exit_at(t0 + Duration::from_secs(4), "oom"),
            WatchdogDecision::RestartAfter {
                attempt: 2,
                max_attempts: 3,
                delay: Duration::from_secs(4),
            }
        );

        // Crash 3 -> 8s
        wd.record_start_at(t0 + Duration::from_secs(8));
        assert_eq!(
            wd.record_exit_at(t0 + Duration::from_secs(9), "oom"),
            WatchdogDecision::RestartAfter {
                attempt: 3,
                max_attempts: 3,
                delay: Duration::from_secs(8),
            }
        );

        // Crash 4 -> exceeds max_consecutive_crashes -> CircuitOpen (30s)
        wd.record_start_at(t0 + Duration::from_secs(17));
        let dec4 = wd.record_exit_at(t0 + Duration::from_secs(18), "oom");
        assert!(matches!(
            dec4,
            WatchdogDecision::CircuitOpen { cooldown, .. } if cooldown == Duration::from_secs(30)
        ));
        assert!(!wd.can_attempt_restart_at(t0 + Duration::from_secs(30)));
        assert!(wd.can_attempt_restart_at(t0 + Duration::from_secs(49)));

        // Stable run (>= 60s) resets consecutive crashes back to 0!
        let t_stable = t0 + Duration::from_secs(50);
        wd.record_start_at(t_stable);
        let dec_after_stable = wd.record_exit_at(t_stable + Duration::from_secs(65), "transient");
        assert_eq!(
            dec_after_stable,
            WatchdogDecision::RestartAfter {
                attempt: 1,
                max_attempts: 3,
                delay: Duration::from_secs(2),
            }
        );
    }
}
