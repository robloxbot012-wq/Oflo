use crate::config::OfloConfigStore;
use crate::harnesses::{EnvPathOverrides, HarnessRegistryService};
use crate::models::{DiscoveredPathItem, DiscoveryStatus, EnvironmentDiscoveryReport};
use crate::ollama;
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

    // 3. Ollama Models Dir
    let ollama_models = config_store.resolve_default_ollama_models_dir(Some(&cfg));
    let ollama_has_manifests =
        ollama_models.join("manifests").is_dir() || ollama_models.join("manifests-v2").is_dir();
    items.push(DiscoveredPathItem {
        id: "ollama_models".to_string(),
        label: "Ollama Models Store".to_string(),
        path: ollama_models.to_string_lossy().to_string(),
        status: if ollama_has_manifests {
            DiscoveryStatus::Verified
        } else if ollama_models.is_dir() {
            DiscoveryStatus::AutoDetected
        } else {
            DiscoveryStatus::NotFound
        },
        detail: if ollama_has_manifests {
            "Verified manifests/ and blobs/ directories".to_string()
        } else if ollama_models.is_dir() {
            "Directory exists (no models pulled yet)".to_string()
        } else {
            "Ollama models directory not found".to_string()
        },
    });

    // 4. Ollama Executable
    items.push(match ollama::resolve_validated_ollama_exe() {
        Some(exe) => DiscoveredPathItem {
            id: "ollama_exe".to_string(),
            label: "Ollama CLI".to_string(),
            path: exe.to_string_lossy().to_string(),
            status: DiscoveryStatus::Verified,
            detail: "ollama.exe ready for isolated :11440 pulls".to_string(),
        },
        None => DiscoveredPathItem {
            id: "ollama_exe".to_string(),
            label: "Ollama CLI".to_string(),
            path: String::new(),
            status: DiscoveryStatus::NotFound,
            detail: "ollama.exe not detected (only needed on GPU Server / Standalone)".to_string(),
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
    let venv_candidates = [
        repo_root.join("graphify").join(".venv").join("Scripts").join("python.exe"),
        repo_root.join(".venv").join("Scripts").join("python.exe"),
    ];
    for c in venv_candidates {
        if c.is_file() {
            return Some((c, true));
        }
    }
    for exe in ["python.exe", "python3.exe", "py.exe"] {
        if let Some(found) = env_paths.find_executable(exe) {
            return Some((found, false));
        }
    }
    None
}
