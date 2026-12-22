use crate::models::{
    ServerModeActionKind, ServerModeLevel, ServerModeOperationResult, ServerModePhase,
    ServerModeSnapshot,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};

pub const PROGRAM_DATA_ROOT: &str = r"C:\ProgramData\LocalAideServerMode";

pub struct ServerModeController {
    toolkit_override: Option<PathBuf>,
    state_dir_override: Option<PathBuf>,
    repo_root: Option<PathBuf>,
    transitioning: AtomicBool,
}

impl ServerModeController {
    pub fn new(toolkit_override: Option<PathBuf>, state_dir_override: Option<PathBuf>) -> Self {
        Self {
            toolkit_override,
            state_dir_override,
            repo_root: None,
            transitioning: AtomicBool::new(false),
        }
    }

    pub fn with_repo_root(mut self, root: PathBuf) -> Self {
        self.repo_root = Some(root);
        self
    }

    pub fn is_transitioning(&self) -> bool {
        self.transitioning.load(Ordering::Acquire)
    }

    pub fn resolve_task_name(action: ServerModeActionKind) -> &'static str {
        match action {
            ServerModeActionKind::ApplySafe => "Apply-Safe",
            ServerModeActionKind::ApplyDedicatedAi => "Apply-DedicatedAI",
            ServerModeActionKind::RestoreLive => "Restore-Live",
            ServerModeActionKind::RestoreFull => "Restore-Full",
            ServerModeActionKind::Reconcile => "Reconcile",
        }
    }

    pub fn resolve_task_name_for_level(level: ServerModeLevel) -> &'static str {
        match level {
            ServerModeLevel::Low => "Apply-Low",
            ServerModeLevel::Medium => "Apply-Medium",
            ServerModeLevel::Aggressive => "Apply-Aggressive",
        }
    }

    pub fn parse_action(raw: &str) -> Option<ServerModeActionKind> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "applysafe" | "apply_safe" | "apply-safe" => Some(ServerModeActionKind::ApplySafe),
            "applydedicatedai" | "apply_dedicated_ai" | "apply-dedicatedai" => {
                Some(ServerModeActionKind::ApplyDedicatedAi)
            }
            "restorelive" | "restore_live" | "restore-live" => {
                Some(ServerModeActionKind::RestoreLive)
            }
            "restorefull" | "restore_full" | "restore-full" => {
                Some(ServerModeActionKind::RestoreFull)
            }
            "reconcile" => Some(ServerModeActionKind::Reconcile),
            _ => None,
        }
    }

    pub fn discover_paths(&self) -> (Option<PathBuf>, PathBuf, bool) {
        let prog_bin = PathBuf::from(PROGRAM_DATA_ROOT).join("bin");
        let prog_state = PathBuf::from(PROGRAM_DATA_ROOT).join("state");
        let helper_present = prog_bin.join("server-mode.ps1").is_file();

        if let Some(ref sd) = self.state_dir_override {
            let tk = self
                .toolkit_override
                .clone()
                .or_else(|| helper_present.then_some(prog_bin));
            return (tk, sd.clone(), helper_present);
        }

        if helper_present {
            return (Some(prog_bin), prog_state, true);
        }

        let mut candidates = Vec::new();
        if let Some(ref tk) = self.toolkit_override {
            candidates.push(tk.clone());
        }
        if let Ok(env_dir) = std::env::var("SERVER_MODE_DIR") {
            let p = PathBuf::from(env_dir.trim());
            if !env_dir.trim().is_empty() {
                candidates.push(p);
            }
        }
        if let Some(ref repo) = self.repo_root {
            candidates.push(repo.join("server-mode"));
        }
        if let Some(home) = dirs::home_dir() {
            candidates.push(home.join("local-aide-server"));
        }

        for c in candidates {
            if c.join("server-mode.ps1").is_file() {
                let state = c.join("state");
                return (Some(c), state, false);
            }
        }
        (None, prog_state, false)
    }

    pub fn read_status(&self) -> ServerModeSnapshot {
        let (toolkit_root, state_dir, helper_present) = self.discover_paths();
        let state_path = state_dir.join("server-mode-state.json");
        let mut snap = if state_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&state_path) {
                let mut parsed = parse_state_json(&raw);
                if helper_present {
                    parsed.helper_installed = true;
                }
                parsed
            } else {
                ServerModeSnapshot {
                    phase: "Unknown".to_string(),
                    helper_installed: helper_present,
                    failed_modules: vec!["Corrupt server-mode-state.json".to_string()],
                    ..ServerModeSnapshot::default()
                }
            }
        } else if toolkit_root.is_none() {
            ServerModeSnapshot {
                phase: "NotInstalled".to_string(),
                helper_installed: false,
                ..ServerModeSnapshot::default()
            }
        } else {
            ServerModeSnapshot {
                phase: "NormalDesktop".to_string(),
                enabled: false,
                helper_installed: helper_present,
                ..ServerModeSnapshot::default()
            }
        };

        if snap.active_level.trim().is_empty() {
            snap.active_level = if !snap.enabled {
                "desktop".to_string()
            } else if let Some(ref prof) = snap.active_profile {
                crate::models::ServerModeConfig::normalize_level(prof)
            } else {
                match snap.parsed_phase() {
                    ServerModePhase::ServerModeDedicatedAiActive
                    | ServerModePhase::ServerModeDedicatedAiRebootPending => {
                        "aggressive".to_string()
                    }
                    ServerModePhase::ServerModeSafe => "medium".to_string(),
                    _ => "desktop".to_string(),
                }
            };
        }
        let rec = snap.effective_reclaimed();
        if snap.stopped_service_count <= 0 && rec.services_suspended_count > 0 {
            snap.stopped_service_count = rec.services_suspended_count;
        }
        if snap.trimmed_process_count <= 0 && rec.processes_trimmed_count > 0 {
            snap.trimmed_process_count = rec.processes_trimmed_count;
        }
        snap
    }

    pub async fn execute_apply_level(&self, level: ServerModeLevel) -> ServerModeOperationResult {
        if self
            .transitioning
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return ServerModeOperationResult {
                ok: false,
                action: format!("Apply{}", level.ps_arg()),
                exit_code: 409,
                summary: "Another Server Mode transition is already in progress.".to_string(),
                ..ServerModeOperationResult::default()
            };
        }

        let res = self.execute_apply_level_inner(level).await;
        self.transitioning.store(false, Ordering::Release);
        res
    }

    async fn execute_apply_level_inner(&self, level: ServerModeLevel) -> ServerModeOperationResult {
        let (toolkit_root, state_dir, helper_present) = self.discover_paths();
        let task_name = Self::resolve_task_name_for_level(level);
        let last_op_path = state_dir.join("last-operation.json");

        if helper_present {
            let mut cmd = Command::new("schtasks.exe");
            cmd.args(["/Run", "/TN", &format!(r"\LocalAideServerMode\{task_name}")]);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            if let Ok(out) = cmd.output() {
                if out.status.success() {
                    if let Ok(raw) = fs::read_to_string(&last_op_path) {
                        if let Some(parsed) = parse_operation_result_json(&raw) {
                            return parsed;
                        }
                    }
                    return ServerModeOperationResult {
                        ok: true,
                        action: format!("Apply{}", level.ps_arg()),
                        exit_code: 0,
                        summary: format!("Scheduled task {task_name} triggered."),
                        ..ServerModeOperationResult::default()
                    };
                }
            }
        }

        let Some(tk) = toolkit_root else {
            return ServerModeOperationResult {
                ok: false,
                action: format!("Apply{}", level.ps_arg()),
                exit_code: 2,
                summary: "Server Mode toolkit is not installed on this machine.".to_string(),
                ..ServerModeOperationResult::default()
            };
        };

        let ctl = tk.join("server-mode.ps1");
        let temp_result = std::env::temp_dir()
            .join(format!("server-mode-result-{}.json", uuid::Uuid::new_v4().simple()));
        let args = build_powershell_args_for_level(level, &ctl, &state_dir, &temp_result);
        let output = tokio::process::Command::new("powershell.exe")
            .args(&args)
            .output()
            .await;

        let res = match output {
            Ok(out) => {
                if let Ok(raw) = fs::read_to_string(&temp_result) {
                    let _ = fs::remove_file(&temp_result);
                    if let Some(parsed) = parse_operation_result_json(&raw) {
                        return parsed;
                    }
                }
                let code = out.status.code().unwrap_or(-1);
                ServerModeOperationResult {
                    ok: code == 0,
                    action: format!("Apply{}", level.ps_arg()),
                    exit_code: code,
                    summary: if code == 0 {
                        format!("Server Mode level {} applied.", level.as_str())
                    } else {
                        format!(
                            "Server Mode level {} failed (exit {code}): {}",
                            level.as_str(),
                            String::from_utf8_lossy(&out.stderr).trim()
                        )
                    },
                    ..ServerModeOperationResult::default()
                }
            }
            Err(e) => ServerModeOperationResult {
                ok: false,
                action: format!("Apply{}", level.ps_arg()),
                exit_code: -1,
                summary: format!("Failed to invoke server-mode.ps1: {e}"),
                ..ServerModeOperationResult::default()
            },
        };
        let _ = fs::remove_file(&temp_result);
        res
    }

    pub async fn execute_action(&self, action: ServerModeActionKind) -> ServerModeOperationResult {
        if self
            .transitioning
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return ServerModeOperationResult {
                ok: false,
                action: format!("{action:?}"),
                exit_code: 409,
                summary: "Another Server Mode transition is already in progress.".to_string(),
                ..ServerModeOperationResult::default()
            };
        }

        let res = self.execute_action_inner(action).await;
        self.transitioning.store(false, Ordering::Release);
        res
    }

    async fn execute_action_inner(&self, action: ServerModeActionKind) -> ServerModeOperationResult {
        let (toolkit_root, state_dir, helper_present) = self.discover_paths();
        let task_name = Self::resolve_task_name(action);
        let last_op_path = state_dir.join("last-operation.json");

        if helper_present {
            let mut cmd = Command::new("schtasks.exe");
            cmd.args(["/Run", "/TN", &format!(r"\LocalAideServerMode\{task_name}")]);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            if let Ok(out) = cmd.output() {
                if out.status.success() {
                    if let Ok(raw) = fs::read_to_string(&last_op_path) {
                        if let Some(parsed) = parse_operation_result_json(&raw) {
                            return parsed;
                        }
                    }
                    return ServerModeOperationResult {
                        ok: true,
                        action: format!("{action:?}"),
                        exit_code: 0,
                        summary: format!("Scheduled task {task_name} triggered."),
                        ..ServerModeOperationResult::default()
                    };
                }
            }
        }

        let Some(tk) = toolkit_root else {
            return ServerModeOperationResult {
                ok: false,
                action: format!("{action:?}"),
                exit_code: 2,
                summary: "Server Mode toolkit is not installed on this machine.".to_string(),
                ..ServerModeOperationResult::default()
            };
        };

        let ctl = tk.join("server-mode.ps1");
        let temp_result = std::env::temp_dir()
            .join(format!("server-mode-result-{}.json", uuid::Uuid::new_v4().simple()));
        let args = build_powershell_args(action, &ctl, &state_dir, &temp_result);

        let output = tokio::process::Command::new("powershell.exe")
            .args(&args)
            .output()
            .await;

        let res = match output {
            Ok(out) => {
                if let Ok(raw) = fs::read_to_string(&temp_result) {
                    let _ = fs::remove_file(&temp_result);
                    if let Some(parsed) = parse_operation_result_json(&raw) {
                        return parsed;
                    }
                }
                let code = out.status.code().unwrap_or(-1);
                ServerModeOperationResult {
                    ok: code == 0,
                    action: format!("{action:?}"),
                    exit_code: code,
                    summary: if code == 0 {
                        format!("Server Mode action {action:?} completed.")
                    } else {
                        format!(
                            "Server Mode action {action:?} failed (exit {code}): {}",
                            String::from_utf8_lossy(&out.stderr).trim()
                        )
                    },
                    ..ServerModeOperationResult::default()
                }
            }
            Err(e) => ServerModeOperationResult {
                ok: false,
                action: format!("{action:?}"),
                exit_code: -1,
                summary: format!("Failed to invoke server-mode.ps1: {e}"),
                ..ServerModeOperationResult::default()
            },
        };
        let _ = fs::remove_file(&temp_result);
        res
    }
}

pub fn build_powershell_args(
    action: ServerModeActionKind,
    script_path: &Path,
    state_dir: &Path,
    result_file: &Path,
) -> Vec<String> {
    let mut args = vec![
        "-NoProfile".to_string(),
        "-NonInteractive".to_string(),
        "-ExecutionPolicy".to_string(),
        "Bypass".to_string(),
        "-File".to_string(),
        script_path.to_string_lossy().to_string(),
    ];
    match action {
        ServerModeActionKind::ApplySafe => {
            args.extend(["-Action", "Apply", "-Level", "Medium"].map(str::to_string));
        }
        ServerModeActionKind::ApplyDedicatedAi => {
            args.extend(["-Action", "Apply", "-Level", "Aggressive"].map(str::to_string));
        }
        ServerModeActionKind::RestoreLive => {
            args.extend(["-Action", "Restore", "-Scope", "All"].map(str::to_string));
        }
        ServerModeActionKind::RestoreFull => {
            args.extend(
                ["-Action", "Restore", "-Scope", "All", "-RevertBootTier"].map(str::to_string),
            );
        }
        ServerModeActionKind::Reconcile => {
            args.extend(["-Action", "Reconcile"].map(str::to_string));
        }
    }
    args.push("-StateDir".to_string());
    args.push(state_dir.to_string_lossy().to_string());
    args.push("-ResultFile".to_string());
    args.push(result_file.to_string_lossy().to_string());
    args
}

pub fn build_powershell_args_for_level(
    level: ServerModeLevel,
    script_path: &Path,
    state_dir: &Path,
    result_file: &Path,
) -> Vec<String> {
    vec![
        "-NoProfile".to_string(),
        "-NonInteractive".to_string(),
        "-ExecutionPolicy".to_string(),
        "Bypass".to_string(),
        "-File".to_string(),
        script_path.to_string_lossy().to_string(),
        "-Action".to_string(),
        "Apply".to_string(),
        "-Level".to_string(),
        level.ps_arg().to_string(),
        "-StateDir".to_string(),
        state_dir.to_string_lossy().to_string(),
        "-ResultFile".to_string(),
        result_file.to_string_lossy().to_string(),
    ]
}

pub fn parse_state_json(json: &str) -> ServerModeSnapshot {
    let trimmed = json.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return ServerModeSnapshot {
            phase: "Unknown".to_string(),
            ..ServerModeSnapshot::default()
        };
    }
    match serde_json::from_str::<ServerModeSnapshot>(trimmed) {
        Ok(mut snap) => {
            if snap.parsed_phase() == ServerModePhase::Unknown {
                snap.phase = "Unknown".to_string();
            }
            if snap.reclaimed.is_none()
                && (snap.ram_reclaimed_mb.is_some()
                    || snap.before_ram_used_mb.is_some()
                    || snap.gpu_vram_freed_mb.is_some()
                    || snap.processes_trimmed_count.is_some())
            {
                snap.reclaimed = Some(snap.effective_reclaimed());
            }
            snap
        }
        Err(_) => ServerModeSnapshot {
            phase: "Unknown".to_string(),
            failed_modules: vec!["Invalid JSON in server-mode-state.json".to_string()],
            ..ServerModeSnapshot::default()
        },
    }
}

pub fn parse_operation_result_json(json: &str) -> Option<ServerModeOperationResult> {
    let trimmed = json.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut res: ServerModeOperationResult = serde_json::from_str(trimmed).ok()?;
    res.ok = res.exit_code == 0;
    Some(res)
}
