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

fn quarantine_corrupt_file(path: &Path, raw_bytes: &[u8]) {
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

type CachedEntry<T> = (Option<SystemTime>, u64, T);

/// Thread-safe `(mtime, len)`-cached JSON file accessor backed by
/// [`read_json_or_restore_backup`] and [`write_json_atomic_with_backup`].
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

    /// Updates the in-memory cache with `value` keyed to the file's current `(mtime, len)`.
    pub fn store_cached(&self, value: T) {
        if let Ok(meta) = fs::metadata(&self.path) {
            let entry = (meta.modified().ok(), meta.len(), value);
            *self.cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(entry);
        } else {
            self.invalidate();
        }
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
        if let Ok(meta) = fs::metadata(&self.path) {
            let mtime = meta.modified().ok();
            let len = meta.len();
            {
                let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((cm, cl, ref cached)) = *guard {
                    if cm == mtime && cl == len {
                        return Some(cached.clone());
                    }
                }
            }
        }

        let loaded = read_json_or_restore_backup::<T>(&self.path)?;
        let transformed = post_load(loaded);
        self.store_cached(transformed.clone());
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
}
