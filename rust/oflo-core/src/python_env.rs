//! Single authoritative Python interpreter locator and training-state disarm helpers.
//!
//! Consolidates all 7 former Rust Python locators into one policy:
//! - Strictly rejects Windows Store App Execution Alias stubs (`%LOCALAPPDATA%\Microsoft\WindowsApps\python*.exe`)
//!   without ever spawning them.
//! - Prefers an existing `.venv` with PyTorch installed across explicit `training_dir`, `repo_root`,
//!   install ancestors, `~/oflo/training`, and `~/local-aide/training-staging`.
//! - Never returns a bare `"python"` / `"python.exe"` string that could trigger Microsoft Store popups.

use crate::resilience::write_atomic_str_safe;
use chrono::Utc;
use serde_json::json;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Returns `true` when `path` points to a Windows Store App Execution Alias stub
/// (`...\Microsoft\WindowsApps\python*.exe`), which opens Microsoft Store or fails with
/// "Python was not found" instead of running a real interpreter.
pub fn is_windows_store_python_stub(path: &Path) -> bool {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    if lower.contains("\\microsoft\\windowsapps\\") || lower.contains("/microsoft/windowsapps/") {
        return true;
    }
    false
}

/// Pure filesystem check for PyTorch inside a Python interpreter's environment.
/// Avoids spawning `python -c "import torch"` during discovery/preflight.
pub fn python_venv_has_torch(python_exe: &Path) -> bool {
    if is_windows_store_python_stub(python_exe) || !python_exe.is_file() {
        return false;
    }
    let Some(scripts_dir) = python_exe.parent() else {
        return false;
    };
    let Some(venv_root) = scripts_dir.parent() else {
        return false;
    };
    if venv_root
        .join("Lib")
        .join("site-packages")
        .join("torch")
        .join("__init__.py")
        .is_file()
    {
        return true;
    }
    let lib_dir = venv_root.join("lib");
    if let Ok(entries) = fs::read_dir(&lib_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir()
                && p.join("site-packages")
                    .join("torch")
                    .join("__init__.py")
                    .is_file()
            {
                return true;
            }
        }
    }
    // System Python layouts where python.exe lives directly in the install root (e.g. Python312\python.exe)
    if scripts_dir
        .join("Lib")
        .join("site-packages")
        .join("torch")
        .join("__init__.py")
        .is_file()
    {
        return true;
    }
    false
}

fn rel_venv_python() -> PathBuf {
    if cfg!(windows) {
        PathBuf::from(".venv").join("Scripts").join("python.exe")
    } else {
        PathBuf::from(".venv").join("bin").join("python")
    }
}

fn push_unique_non_stub(out: &mut Vec<PathBuf>, candidate: PathBuf) {
    if is_windows_store_python_stub(&candidate) {
        return;
    }
    if !out.contains(&candidate) {
        out.push(candidate);
    }
}

fn collect_system_python_candidates(out: &mut Vec<PathBuf>) {
    #[cfg(windows)]
    {
        if let Ok(local_app_data) = env::var("LOCALAPPDATA") {
            let base = PathBuf::from(&local_app_data);
            // Official Python.org per-user installs (%LOCALAPPDATA%\Programs\Python\Python3xx)
            let programs_py = base.join("Programs").join("Python");
            if let Ok(entries) = fs::read_dir(&programs_py) {
                let mut dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.to_ascii_lowercase().starts_with("python3"))
                    })
                    .collect();
                // Prefer Python 3.12 > 3.11 > 3.10 > others (CUDA PyTorch wheel compatibility)
                dirs.sort_by(|a, b| {
                    let rank = |p: &Path| -> u8 {
                        let name = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        if name.contains("312") {
                            0
                        } else if name.contains("311") {
                            1
                        } else if name.contains("310") {
                            2
                        } else if name.contains("313") {
                            3
                        } else {
                            4
                        }
                    };
                    rank(a).cmp(&rank(b)).then_with(|| b.cmp(a))
                });
                for d in dirs {
                    push_unique_non_stub(out, d.join("python.exe"));
                }
            }
            // Modern Windows Python install manager (%LOCALAPPDATA%\Python\pythoncore-*\python.exe & bin\python.exe)
            let py_mgr = base.join("Python");
            if let Ok(entries) = fs::read_dir(&py_mgr) {
                let mut cores: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .is_some_and(|n| n.to_ascii_lowercase().starts_with("pythoncore-"))
                    })
                    .collect();
                cores.sort_by(|a, b| b.cmp(a));
                for c in cores {
                    push_unique_non_stub(out, c.join("python.exe"));
                }
            }
            push_unique_non_stub(out, py_mgr.join("bin").join("python.exe"));
        }
        for fixed in [
            r"C:\Python312\python.exe",
            r"C:\Program Files\Python312\python.exe",
            r"C:\Python311\python.exe",
            r"C:\Program Files\Python311\python.exe",
            r"C:\Python310\python.exe",
        ] {
            push_unique_non_stub(out, PathBuf::from(fixed));
        }
    }

    if let Some(path_var) = env::var_os("PATH") {
        let exe_names: &[&str] = if cfg!(windows) {
            &["python.exe", "python3.exe"]
        } else {
            &["python3", "python"]
        };
        for dir in env::split_paths(&path_var) {
            if is_windows_store_python_stub(&dir)
                || dir
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .contains("windowsapps")
            {
                continue;
            }
            for exe in exe_names {
                push_unique_non_stub(out, dir.join(exe));
            }
        }
    }
}

/// Resolves the best real Python interpreter for LoRA/cluster training.
///
/// Search order:
/// 1. Explicit env overrides (`OFLO_TRAIN_PYTHON`, `OFLO_TRAINING_PYTHON`) if real and non-stub.
/// 2. Existing `.venv` with PyTorch (`site-packages/torch/__init__.py`) across `training_dir`,
///    `repo_root`, install ancestors, `OFLO_INSTALL_ROOT`, `OFLO_TRAINING_DIR`, `~/oflo/training`,
///    `~/local-aide/training*`, `~/Offload/*`, and `C:\OfloClusterWorker`.
/// 3. Existing `.venv` (even if torch is not yet installed).
/// 4. Real non-stub system Python interpreter (`%LOCALAPPDATA%\Programs\Python`, `pythoncore-*`, `PATH` excluding `WindowsApps`).
pub fn resolve_training_python(
    training_dir: Option<&Path>,
    repo_root: Option<&Path>,
) -> Option<PathBuf> {
    for env_key in ["OFLO_TRAIN_PYTHON", "OFLO_TRAINING_PYTHON"] {
        if let Ok(env_py) = env::var(env_key) {
            let trimmed = env_py.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() && !is_windows_store_python_stub(&p) {
                    return Some(p);
                }
            }
        }
    }

    let rel_venv = rel_venv_python();
    let mut venv_candidates: Vec<PathBuf> = Vec::new();
    let mut push_venv_base = |base: PathBuf| {
        push_unique_non_stub(&mut venv_candidates, base.join(&rel_venv));
    };

    if let Some(td) = training_dir {
        push_venv_base(td.to_path_buf());
    }
    if let Some(root) = repo_root {
        push_venv_base(root.join("training-cluster"));
        push_venv_base(root.join("local-aide").join("training-staging"));
    }
    if let Ok(install_root) = env::var("OFLO_INSTALL_ROOT") {
        let trimmed = install_root.trim();
        if !trimmed.is_empty() {
            let root = PathBuf::from(trimmed);
            push_venv_base(root.join("training-cluster"));
            push_venv_base(root.join("local-aide").join("training-staging"));
        }
    }
    if let Ok(exe) = env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..8 {
            if let Some(dir) = cur {
                push_venv_base(dir.join("training-cluster"));
                push_venv_base(dir.join("local-aide").join("training-staging"));
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(td) = env::var("OFLO_TRAINING_DIR") {
        let trimmed = td.trim();
        if !trimmed.is_empty() {
            push_venv_base(PathBuf::from(trimmed));
        }
    }
    if let Ok(home) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        let hp = PathBuf::from(home);
        push_venv_base(hp.join("oflo").join("training"));
        push_venv_base(hp.join("local-aide").join("training"));
        push_venv_base(hp.join("local-aide").join("training-staging"));
        push_venv_base(hp.join("Offload").join("training-cluster"));
        push_venv_base(
            hp.join("Offload")
                .join("local-aide")
                .join("training-staging"),
        );
    }
    #[cfg(windows)]
    {
        push_venv_base(PathBuf::from(r"C:\OfloClusterWorker"));
        push_venv_base(PathBuf::from(r"C:\OfloClusterWorker\training"));
        for letter in b'A'..=b'Z' {
            let qlora = PathBuf::from(format!("{}:\\qwen4-lora", letter as char));
            if qlora.join(&rel_venv).is_file() {
                push_venv_base(qlora);
            }
        }
    }

    for cand in &venv_candidates {
        if cand.is_file() && python_venv_has_torch(cand) {
            return Some(cand.clone());
        }
    }
    for cand in &venv_candidates {
        if cand.is_file() {
            return Some(cand.clone());
        }
    }

    let mut sys_candidates = Vec::new();
    collect_system_python_candidates(&mut sys_candidates);
    for cand in &sys_candidates {
        if cand.is_file() && python_venv_has_torch(cand) {
            return Some(cand.clone());
        }
    }
    for cand in &sys_candidates {
        if cand.is_file() {
            return Some(cand.clone());
        }
    }
    None
}

/// Resolves a real non-stub Python interpreter for Graphify / AST tooling.
/// Returns `(path, is_venv)`.
pub fn resolve_graphify_python(
    repo_root: &Path,
    configured: Option<&str>,
) -> Option<(PathBuf, bool)> {
    if let Ok(env_py) = env::var("JSTACK_PYTHON_EXE") {
        let trimmed = env_py.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() && !is_windows_store_python_stub(&p) {
                let is_venv = p.to_string_lossy().to_ascii_lowercase().contains(".venv");
                return Some((p, is_venv));
            }
        }
    }
    if let Some(cfg) = configured.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(cfg);
        if p.is_file() && !is_windows_store_python_stub(&p) {
            let is_venv = p.to_string_lossy().to_ascii_lowercase().contains(".venv");
            return Some((p, is_venv));
        }
    }

    let rel_venv = rel_venv_python();
    for venv_cand in [
        repo_root.join("graphify").join(&rel_venv),
        repo_root.join(&rel_venv),
    ] {
        if venv_cand.is_file() && !is_windows_store_python_stub(&venv_cand) {
            return Some((venv_cand, true));
        }
    }

    if let Ok(raw) = fs::read_to_string(repo_root.join("jstack.local.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw.trim_start_matches('\u{feff}'))
        {
            if let Some(p) = v.get("python").and_then(|x| x.as_str()) {
                let pb = PathBuf::from(p.trim());
                if pb.is_file() && !is_windows_store_python_stub(&pb) {
                    let is_venv = pb.to_string_lossy().to_ascii_lowercase().contains(".venv");
                    return Some((pb, is_venv));
                }
            }
        }
    }

    let mut sys_candidates = Vec::new();
    collect_system_python_candidates(&mut sys_candidates);
    for cand in sys_candidates {
        if cand.is_file() {
            return Some((cand, false));
        }
    }
    None
}

/// Resolves any real, non-stub system Python interpreter (for `py_compile` or `python -m venv`).
pub fn resolve_any_real_python() -> Option<PathBuf> {
    let mut sys_candidates = Vec::new();
    collect_system_python_candidates(&mut sys_candidates);
    sys_candidates.into_iter().find(|p| p.is_file())
}

/// Disarms persisted continuous-training auto-resume state in `state_dir`:
/// sets `continuousEnabled: false` in `continuous-mode.json` (if present) and deletes
/// stale `pause-for-query.json` so neither reboot nor idle ticks can auto-start training.
pub fn disarm_continuous_training_state(state_dir: &Path, reason: &str) {
    let pause_path = state_dir.join("pause-for-query.json");
    let _ = fs::remove_file(&pause_path);

    let cont_path = state_dir.join("continuous-mode.json");
    if cont_path.is_file() {
        let payload = json!({
            "continuousEnabled": false,
            "pauseReason": reason,
            "updatedUtc": Utc::now().to_rfc3339(),
        });
        if let Ok(serialized) = serde_json::to_string_pretty(&payload) {
            let _ = write_atomic_str_safe(&cont_path, &(serialized + "\n"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn rejects_windows_apps_store_stub_without_executing() {
        let stub = Path::new(
            r"C:\Users\TestUser\AppData\Local\Microsoft\WindowsApps\python.exe",
        );
        assert!(is_windows_store_python_stub(stub));
        assert!(!python_venv_has_torch(stub));

        let real = Path::new(r"C:\Users\TestUser\local-aide\training-staging\.venv\Scripts\python.exe");
        assert!(!is_windows_store_python_stub(real));
    }

    #[test]
    fn resolve_training_python_prefers_venv_with_torch() {
        let tmp = TempDir::new().unwrap();
        let td = tmp.path().join("training");
        let repo = tmp.path().join("repo");

        let bare_venv_py = td.join(rel_venv_python());
        fs::create_dir_all(bare_venv_py.parent().unwrap()).unwrap();
        fs::write(&bare_venv_py, b"stub").unwrap();

        let torch_venv_py = repo
            .join("local-aide")
            .join("training-staging")
            .join(rel_venv_python());
        fs::create_dir_all(torch_venv_py.parent().unwrap()).unwrap();
        fs::write(&torch_venv_py, b"stub").unwrap();
        let torch_init = repo
            .join("local-aide")
            .join("training-staging")
            .join(".venv")
            .join("Lib")
            .join("site-packages")
            .join("torch")
            .join("__init__.py");
        fs::create_dir_all(torch_init.parent().unwrap()).unwrap();
        fs::write(&torch_init, b"# torch").unwrap();

        let picked = resolve_training_python(Some(&td), Some(&repo)).unwrap();
        assert_eq!(picked, torch_venv_py);
    }

    #[test]
    fn disarm_continuous_training_state_clears_continuous_and_pause_file() {
        let tmp = TempDir::new().unwrap();
        let state = tmp.path().join("state");
        fs::create_dir_all(&state).unwrap();
        fs::write(
            state.join("continuous-mode.json"),
            r#"{"continuousEnabled":true}"#,
        )
        .unwrap();
        fs::write(state.join("pause-for-query.json"), r#"{"wasContinuous":true}"#).unwrap();

        disarm_continuous_training_state(&state, "explicit_stop");

        assert!(!state.join("pause-for-query.json").exists());
        let parsed: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(state.join("continuous-mode.json")).unwrap())
                .unwrap();
        assert_eq!(parsed["continuousEnabled"], serde_json::Value::Bool(false));
        assert_eq!(parsed["pauseReason"], serde_json::Value::String("explicit_stop".into()));
    }
}
