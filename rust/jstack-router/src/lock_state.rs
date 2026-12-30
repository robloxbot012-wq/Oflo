//! Training / quiet-hours lock detection for `jstack-router` with mtime+length stat caching.
//!
//! When neither `training-status.json` nor `run-lock.json` exists on disk (the normal
//! inference path), lock checks complete with two `stat()` syscalls and zero JSON parsing.

use oflo_core::OfloConfigStore;
use serde_json::Value;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

#[derive(Debug, Clone)]
pub(crate) struct LockState {
    pub(crate) locked: bool,
    pub(crate) reason: Option<String>,
    pub(crate) training_pid: u32,
    pub(crate) training_pid_alive: bool,
}

#[cfg(windows)]
pub(crate) fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(
            desired_access: u32,
            inherit_handle: i32,
            process_id: u32,
        ) -> *mut core::ffi::c_void;
        fn GetExitCodeProcess(process: *mut core::ffi::c_void, exit_code: *mut u32) -> i32;
        fn CloseHandle(object: *mut core::ffi::c_void) -> i32;
        fn GetLastError() -> u32;
    }
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return GetLastError() == ERROR_ACCESS_DENIED;
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(h, &mut code);
        let _ = CloseHandle(h);
        ok != 0 && code == STILL_ACTIVE
    }
}

#[cfg(not(windows))]
pub(crate) fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    Path::new(&format!("/proc/{pid}")).exists()
}

pub(crate) fn check_training_lock_paths(training_file: &Path, run_lock_file: &Path) -> LockState {
    let mut observed_pid: u32 = 0;

    if !run_lock_file.as_os_str().is_empty() {
        if let Ok(raw) = fs::read_to_string(run_lock_file) {
            if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                let pid = v.get("pid").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                if pid > 0 {
                    observed_pid = pid;
                    if is_pid_alive(pid) {
                        return LockState {
                            locked: true,
                            reason: Some(format!("lora_run_lock_pid_{pid}")),
                            training_pid: pid,
                            training_pid_alive: true,
                        };
                    }
                }
            }
        }
    }

    if !training_file.as_os_str().is_empty() {
        if let Ok(raw) = fs::read_to_string(training_file) {
            if let Ok(v) = serde_json::from_str::<Value>(raw.trim_start_matches('\u{feff}')) {
                let st = v
                    .get("state")
                    .or_else(|| v.get("status"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let pid = v.get("pid").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let child_pid = v.get("childPid").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let effective_pid = if pid > 0 { pid } else { child_pid };
                if effective_pid > 0 {
                    observed_pid = effective_pid;
                }
                if matches!(st.as_str(), "running" | "evaluating" | "training") {
                    let pid_alive = (pid > 0 && is_pid_alive(pid))
                        || (child_pid > 0 && is_pid_alive(child_pid));
                    if pid_alive {
                        return LockState {
                            locked: true,
                            reason: Some(format!("lora_training_{st}")),
                            training_pid: effective_pid,
                            training_pid_alive: true,
                        };
                    }
                }
            }
        }
    }

    LockState {
        locked: false,
        reason: None,
        training_pid: observed_pid,
        training_pid_alive: false,
    }
}

type LockFileStamp = (
    Option<(Option<SystemTime>, u64)>,
    Option<(Option<SystemTime>, u64)>,
);

fn stat_file_stamp(path: &Path) -> Option<(Option<SystemTime>, u64)> {
    fs::metadata(path)
        .ok()
        .map(|m| (m.modified().ok(), m.len()))
}

pub(crate) fn check_training_lock_paths_cached(
    training_path: &Path,
    run_lock_path: &Path,
) -> LockState {
    type LockStatCacheEntry = (PathBuf, PathBuf, LockFileStamp, Instant, LockState);
    static LOCK_STAT_CACHE: OnceLock<Mutex<Option<LockStatCacheEntry>>> = OnceLock::new();

    let stamp: LockFileStamp = (stat_file_stamp(training_path), stat_file_stamp(run_lock_path));
    if stamp.0.is_none() && stamp.1.is_none() {
        return LockState {
            locked: false,
            reason: None,
            training_pid: 0,
            training_pid_alive: false,
        };
    }

    let cache = LOCK_STAT_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock() {
        if let Some((ref tp, ref rp, ref cached_stamp, sampled_at, ref cached_state)) = *guard {
            if tp == training_path
                && rp == run_lock_path
                && *cached_stamp == stamp
                && sampled_at.elapsed() < Duration::from_millis(500)
            {
                return cached_state.clone();
            }
        }
    }

    let fresh = check_training_lock_paths(training_path, run_lock_path);
    if let Ok(mut guard) = cache.lock() {
        *guard = Some((
            training_path.to_path_buf(),
            run_lock_path.to_path_buf(),
            stamp,
            Instant::now(),
            fresh.clone(),
        ));
    }
    fresh
}

pub(crate) fn get_quiet_or_training_lock(oflo_store: &OfloConfigStore) -> LockState {
    if env::var("LOCAL_AIDE_FORCE_TRAINING").ok().as_deref() == Some("1") {
        return LockState {
            locked: true,
            reason: Some("forced_training_test".to_string()),
            training_pid: 0,
            training_pid_alive: false,
        };
    }
    if env::var("LOCAL_AIDE_FORCE_QUIET").ok().as_deref() == Some("1") {
        return LockState {
            locked: true,
            reason: Some("forced_quiet_test".to_string()),
            training_pid: 0,
            training_pid_alive: false,
        };
    }
    let training_env = env::var("LOCAL_AIDE_TRAINING_STATUS_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let default_state_dir = {
        let cfg = oflo_store.load_arc();
        oflo_store
            .resolve_training_dir(Some(cfg.as_ref()))
            .join("state")
    };
    let training_path = training_env
        .clone()
        .map(PathBuf::from)
        .unwrap_or_else(|| default_state_dir.join("training-status.json"));
    let run_lock_path = env::var("LOCAL_AIDE_RUN_LOCK_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if training_env.is_some() {
                training_path
                    .parent()
                    .map(|p| p.join("run-lock.json"))
                    .unwrap_or_else(|| PathBuf::from("run-lock.json"))
            } else {
                default_state_dir.join("run-lock.json")
            }
        });
    check_training_lock_paths_cached(&training_path, &run_lock_path)
}
