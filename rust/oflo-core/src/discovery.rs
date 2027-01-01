use crate::config::OfloConfigStore;
use crate::gguf_catalog::resolve_configured_model_dirs;
use crate::harnesses::{EnvPathOverrides, HarnessRegistryService};
use crate::models::{DiscoveredPathItem, DiscoveryStatus, EnvironmentDiscoveryReport};
use crate::server_mode::ServerModeController;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Zero-config auto-detector & validator for all Oflo runtime paths and all 14 harnesses.
pub fn discover_environment(
    config_store: Arc<OfloConfigStore>,
    env_override: Option<EnvPathOverrides>,
) -> EnvironmentDiscoveryReport {
    let env_paths = env_override.unwrap_or_else(EnvPathOverrides::from_system);
    let cfg = config_store.load();
    let repo_root = config_store.resolve_repo_root();
    let home = env_paths
        .user_profile
        .clone()
        .unwrap_or_else(|| PathBuf::from("."));

    let mut items = Vec::new();

    // 1. Antigravity Brain
    let ag_brain = home.join(".gemini").join("antigravity").join("brain");
    items.push(classify_dir_item(
        "antigravity_brain",
        "Antigravity Brain",
        &ag_brain,
        false,
        "Found Antigravity transcripts directory",
        "Antigravity brain directory not found",
    ));

    // 2. Graphify Python
    let graphify_py = find_graphify_python(&env_paths, &repo_root);
    items.push(match graphify_py {
        Some((p, verified)) => DiscoveredPathItem {
            id: "graphify_python".to_string(),
            label: "Graphify Python".to_string(),
            path: p.to_string_lossy().to_string(),
            status: if verified {
                DiscoveryStatus::Verified
            } else {
                DiscoveryStatus::AutoDetected
            },
            detail: "Python interpreter detected for Graphify AST indexing".to_string(),
        },
        None => DiscoveredPathItem {
            id: "graphify_python".to_string(),
            label: "Graphify Python".to_string(),
            path: String::new(),
            status: DiscoveryStatus::NotFound,
            detail: "No python.exe found on PATH or venv".to_string(),
        },
    });

    // 3. Native GGUF Models Dir
    let model_dirs = resolve_configured_model_dirs(&cfg);
    let primary_models_dir = model_dirs
        .first()
        .cloned()
        .unwrap_or_else(crate::gguf_catalog::default_models_dir);
    let found_ggufs = crate::gguf_catalog::scan_gguf_directories(&model_dirs, 0, 0);
    items.push(DiscoveredPathItem {
        id: "gguf_models".to_string(),
        label: "GGUF Models Library".to_string(),
        path: primary_models_dir.to_string_lossy().to_string(),
        status: if !found_ggufs.is_empty() {
            DiscoveryStatus::Verified
        } else if primary_models_dir.is_dir() {
            DiscoveryStatus::AutoDetected
        } else {
            DiscoveryStatus::NotFound
        },
        detail: if !found_ggufs.is_empty() {
            format!(
                "Discovered {} GGUF model(s) across {} folder(s)",
                found_ggufs.len(),
                model_dirs.len()
            )
        } else if primary_models_dir.is_dir() {
            "GGUF models directory exists (no models downloaded yet)".to_string()
        } else {
            "GGUF models directory not created yet".to_string()
        },
    });

    // 4. Native Oflo Engine Executable (`oflo-engine`)
    let engine_dir = config_store.resolve_engine_dir();
    items.push(match crate::engine::resolve_oflo_engine_exe(&engine_dir) {
        Some(exe) => DiscoveredPathItem {
            id: "oflo_engine_exe".to_string(),
            label: "Oflo Inference Engine".to_string(),
            path: exe.to_string_lossy().to_string(),
            status: DiscoveryStatus::Verified,
            detail: "oflo-engine ready for isolated :11436 inference".to_string(),
        },
        None => DiscoveredPathItem {
            id: "oflo_engine_exe".to_string(),
            label: "Oflo Inference Engine".to_string(),
            path: String::new(),
            status: DiscoveryStatus::NotFound,
            detail: "oflo-engine not detected in engine or rust/bin directory".to_string(),
        },
    });

    // 5. Training Dir
    let training_dir = config_store.resolve_training_dir(Some(&cfg));
    let has_train_script = training_dir.join("run-training.ps1").is_file();
    items.push(DiscoveredPathItem {
        id: "training_dir".to_string(),
        label: "Training Directory".to_string(),
        path: training_dir.to_string_lossy().to_string(),
        status: if has_train_script {
            DiscoveryStatus::Verified
        } else if training_dir.is_dir() {
            DiscoveryStatus::AutoDetected
        } else {
            DiscoveryStatus::NotFound
        },
        detail: if has_train_script {
            "Verified run-training.ps1 & training staging".to_string()
        } else if training_dir.is_dir() {
            "Directory exists (staging scripts not copied yet)".to_string()
        } else {
            "Training directory not initialized".to_string()
        },
    });

    // 6. Server Mode Toolkit
    let sm = ServerModeController::new(None, None).with_repo_root(repo_root.clone());
    let (toolkit, _sm_state, helper_present) = sm.discover_paths();
    items.push(match toolkit {
        Some(tk) => DiscoveredPathItem {
            id: "server_mode".to_string(),
            label: "GPU Server Mode Toolkit".to_string(),
            path: tk.to_string_lossy().to_string(),
            status: if helper_present {
                DiscoveryStatus::Verified
            } else {
                DiscoveryStatus::AutoDetected
            },
            detail: if helper_present {
                "Installed helper tasks ready for 1-click toggle".to_string()
            } else {
                "Toolkit found (runs via UAC elevation fallback)".to_string()
            },
        },
        None => DiscoveredPathItem {
            id: "server_mode".to_string(),
            label: "GPU Server Mode Toolkit".to_string(),
            path: String::new(),
            status: DiscoveryStatus::NotFound,
            detail: "server-mode.ps1 not detected".to_string(),
        },
    });

    // 7. All 14 Harnesses
    let harness_svc = HarnessRegistryService::new(config_store).with_env_overrides(env_paths);
    let harnesses = harness_svc.scan_harnesses();

    EnvironmentDiscoveryReport { items, harnesses }
}

fn classify_dir_item(
    id: &str,
    label: &str,
    path: &Path,
    strict_verified: bool,
    ok_msg: &str,
    miss_msg: &str,
) -> DiscoveredPathItem {
    let exists = path.is_dir();
    DiscoveredPathItem {
        id: id.to_string(),
        label: label.to_string(),
        path: path.to_string_lossy().to_string(),
        status: if exists {
            if strict_verified {
                DiscoveryStatus::Verified
            } else {
                DiscoveryStatus::AutoDetected
            }
        } else {
            DiscoveryStatus::NotFound
        },
        detail: if exists {
            ok_msg.to_string()
        } else {
            miss_msg.to_string()
        },
    }
}

fn find_graphify_python(env_paths: &EnvPathOverrides, repo_root: &Path) -> Option<(PathBuf, bool)> {
    if let Some((path, is_venv)) = crate::python_env::resolve_graphify_python(repo_root, None) {
        return Some((path, is_venv));
    }
    for exe in ["python.exe", "python3.exe", "py.exe"] {
        if let Some(found) = env_paths.find_executable(exe) {
            if !crate::python_env::is_windows_store_python_stub(&found) {
                return Some((found, false));
            }
        }
    }
    None
}
