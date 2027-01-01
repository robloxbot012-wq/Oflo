use crate::models::{
    ServerModeActionKind, ServerModeLevel, ServerModeOperationResult, ServerModePhase,
    ServerModeSnapshot,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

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
            ServerModeActionKind::ApplyClusterAppliance => "Apply-ClusterAppliance",
            ServerModeActionKind::SweepProcesses => "Sweep-Processes",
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
            "applyclusterappliance" | "apply_cluster_appliance" | "apply-cluster-appliance" => {
                Some(ServerModeActionKind::ApplyClusterAppliance)
            }
            "sweepprocesses" | "sweep_processes" | "sweep-processes" | "sweep" => {
                Some(ServerModeActionKind::SweepProcesses)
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
            let previous_mtime = last_operation_mtime(&last_op_path);
            let mut cmd = Command::new("schtasks.exe");
            cmd.args(["/Run", "/TN", &format!(r"\LocalAideServerMode\{task_name}")]);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            if let Ok(out) = cmd.output() {
                if out.status.success() {
                    if let Some(parsed) = wait_for_fresh_operation_result(
                        &last_op_path,
                        previous_mtime,
                        Duration::from_secs(90),
                    )
                    .await
                    {
                        return parsed;
                    }
                    return ServerModeOperationResult {
                        ok: false,
                        action: format!("Apply{}", level.ps_arg()),
                        exit_code: -1,
                        summary: format!(
                            "Timed out waiting for scheduled task \\LocalAideServerMode\\{task_name} to finish."
                        ),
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

    /// Invokes `server-mode.ps1` with `-ClusterAppliance` (Apply Aggressive or SweepProcesses)
    /// supporting explicit `dry_run` preview mode.
    pub async fn execute_cluster_appliance_action(
        &self,
        action: ServerModeActionKind,
        dry_run: bool,
    ) -> ServerModeOperationResult {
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

        let (toolkit_root, state_dir, _) = self.discover_paths();
        let Some(tk) = toolkit_root else {
            self.transitioning.store(false, Ordering::Release);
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
        let args = build_powershell_args_with_options(
            action,
            &ctl,
            &state_dir,
            &temp_result,
            true,
            dry_run,
        );

        let output = tokio::process::Command::new("powershell.exe")
            .args(&args)
            .output()
            .await;

        let res = match output {
            Ok(out) => {
                let code = out.status.code().unwrap_or(-1);
                let stdout = String::from_utf8_lossy(&out.stdout).to_string();
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                if let Ok(raw) = fs::read_to_string(&temp_result) {
                    let _ = fs::remove_file(&temp_result);
                    if let Some(mut parsed) = parse_operation_result_json(&raw) {
                        if parsed.exit_code == 0 && code != 0 {
                            parsed.exit_code = code;
                            parsed.ok = false;
                        }
                        self.transitioning.store(false, Ordering::Release);
                        return parsed;
                    }
                }
                if let Some(mut parsed) = parse_embedded_operation_result_json(&stdout, code) {
                    if parsed.summary.trim().is_empty() {
                        parsed.summary = if dry_run {
                            format!("ClusterAppliance {action:?} dry-run succeeded.")
                        } else {
                            format!("ClusterAppliance {action:?} completed.")
                        };
                    }
                    self.transitioning.store(false, Ordering::Release);
                    return parsed;
                }
                ServerModeOperationResult {
                    ok: code == 0,
                    action: format!("{action:?}"),
                    exit_code: code,
                    summary: if code == 0 {
                        let trimmed = stdout.trim();
                        if !trimmed.is_empty() {
                            trimmed.lines().last().unwrap_or("Completed").to_string()
                        } else if dry_run {
                            format!("ClusterAppliance {action:?} dry-run succeeded.")
                        } else {
                            format!("ClusterAppliance {action:?} completed.")
                        }
                    } else {
                        format!("ClusterAppliance {action:?} failed (exit {code}): {stderr}")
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
        self.transitioning.store(false, Ordering::Release);
        res
    }

    /// Executes `RestoreLive` / `RestoreFull` with explicit `dry_run` support.
    /// When `dry_run == true`, NEVER triggers `schtasks.exe`; always invokes PowerShell with `-DryRun`.
    pub async fn execute_restore_action(
        &self,
        revert_boot_tier: bool,
        dry_run: bool,
    ) -> ServerModeOperationResult {
        let action = if revert_boot_tier {
            ServerModeActionKind::RestoreFull
        } else {
            ServerModeActionKind::RestoreLive
        };
        if !dry_run {
            return self.execute_action(action).await;
        }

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

        let (toolkit_root, state_dir, _) = self.discover_paths();
        let Some(tk) = toolkit_root else {
            self.transitioning.store(false, Ordering::Release);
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
        let args =
            build_powershell_args_with_options(action, &ctl, &state_dir, &temp_result, false, true);

        let output = tokio::process::Command::new("powershell.exe")
            .args(&args)
            .output()
            .await;

        let res = match output {
            Ok(out) => {
                let code = out.status.code().unwrap_or(-1);
                let stdout = String::from_utf8_lossy(&out.stdout).to_string();
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                if let Ok(raw) = fs::read_to_string(&temp_result) {
                    let _ = fs::remove_file(&temp_result);
                    if let Some(parsed) = parse_operation_result_json(&raw) {
                        self.transitioning.store(false, Ordering::Release);
                        return parsed;
                    }
                }
                if let Some(parsed) = parse_embedded_operation_result_json(&stdout, code) {
                    self.transitioning.store(false, Ordering::Release);
                    return parsed;
                }
                ServerModeOperationResult {
                    ok: code == 0,
                    action: format!("{action:?}"),
                    exit_code: code,
                    summary: if code == 0 {
                        format!("Server Mode {action:?} dry-run preview completed.")
                    } else {
                        format!("Server Mode {action:?} dry-run failed (exit {code}): {stderr}")
                    },
                    ..ServerModeOperationResult::default()
                }
            }
            Err(e) => ServerModeOperationResult {
                ok: false,
                action: format!("{action:?}"),
                exit_code: -1,
                summary: format!("Failed to invoke server-mode.ps1 -DryRun: {e}"),
                ..ServerModeOperationResult::default()
            },
        };
        let _ = fs::remove_file(&temp_result);
        self.transitioning.store(false, Ordering::Release);
        res
    }

    async fn execute_action_inner(&self, action: ServerModeActionKind) -> ServerModeOperationResult {
        let (toolkit_root, state_dir, helper_present) = self.discover_paths();
        let task_name = Self::resolve_task_name(action);
        let last_op_path = state_dir.join("last-operation.json");

        if helper_present {
            let previous_mtime = last_operation_mtime(&last_op_path);
            let mut cmd = Command::new("schtasks.exe");
            cmd.args(["/Run", "/TN", &format!(r"\LocalAideServerMode\{task_name}")]);
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x0800_0000);
            }
            if let Ok(out) = cmd.output() {
                if out.status.success() {
                    if let Some(parsed) = wait_for_fresh_operation_result(
                        &last_op_path,
                        previous_mtime,
                        Duration::from_secs(90),
                    )
                    .await
                    {
                        return parsed;
                    }
                    return ServerModeOperationResult {
                        ok: false,
                        action: format!("{action:?}"),
                        exit_code: -1,
                        summary: format!(
                            "Timed out waiting for scheduled task \\LocalAideServerMode\\{task_name} to finish."
                        ),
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
    let cluster_appliance = matches!(
        action,
        ServerModeActionKind::ApplyClusterAppliance | ServerModeActionKind::SweepProcesses
    );
    build_powershell_args_with_options(
        action,
        script_path,
        state_dir,
        result_file,
        cluster_appliance,
        false,
    )
}

pub fn build_powershell_args_with_options(
    action: ServerModeActionKind,
    script_path: &Path,
    state_dir: &Path,
    result_file: &Path,
    cluster_appliance: bool,
    dry_run: bool,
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
        ServerModeActionKind::ApplyDedicatedAi | ServerModeActionKind::ApplyClusterAppliance => {
            args.extend(["-Action", "Apply", "-Level", "Aggressive"].map(str::to_string));
        }
        ServerModeActionKind::SweepProcesses => {
            args.extend(["-Action", "SweepProcesses"].map(str::to_string));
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
    if cluster_appliance
        && matches!(
            action,
            ServerModeActionKind::ApplyDedicatedAi
                | ServerModeActionKind::ApplyClusterAppliance
                | ServerModeActionKind::SweepProcesses
                | ServerModeActionKind::Reconcile
        )
    {
        args.push("-ClusterAppliance".to_string());
        if matches!(
            action,
            ServerModeActionKind::ApplyDedicatedAi
                | ServerModeActionKind::ApplyClusterAppliance
                | ServerModeActionKind::SweepProcesses
        ) {
            args.push("-ForceHost".to_string());
        }
    }
    if dry_run {
        args.push("-DryRun".to_string());
    }
    if cluster_appliance || dry_run {
        args.push("-Json".to_string());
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

fn last_operation_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn operation_result_is_fresh(
    previous_mtime: Option<SystemTime>,
    current_mtime: Option<SystemTime>,
) -> bool {
    match (previous_mtime, current_mtime) {
        (None, Some(_)) => true,
        (Some(prev), Some(cur)) => cur > prev,
        _ => false,
    }
}

async fn wait_for_fresh_operation_result(
    last_op_path: &Path,
    previous_mtime: Option<SystemTime>,
    timeout: Duration,
) -> Option<ServerModeOperationResult> {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(300)).await;
        let current_mtime = last_operation_mtime(last_op_path);
        if !operation_result_is_fresh(previous_mtime, current_mtime) {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(last_op_path) {
            if let Some(parsed) = parse_operation_result_json(&raw) {
                return Some(parsed);
            }
        }
    }
    None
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

/// Extracts and parses a JSON result payload embedded in `server-mode.ps1 -Json` stdout
/// (capturing top-level or nested `clusterSweep` metrics).
pub fn parse_embedded_operation_result_json(
    stdout: &str,
    exit_code: i32,
) -> Option<ServerModeOperationResult> {
    let first = stdout.find('{')?;
    let last = stdout.rfind('}')?;
    if last <= first {
        return None;
    }
    let slice = &stdout[first..=last];
    let mut res: ServerModeOperationResult = serde_json::from_str(slice).ok()?;
    if res.exit_code == 0 && exit_code != 0 {
        res.exit_code = exit_code;
    }
    res.ok = res.exit_code == 0;
    Some(res)
}

#[cfg(test)]
mod cluster_server_mode_tests {
    use super::*;

    #[test]
    fn server_mode_args_wire_cluster_appliance_force_host_sweep_and_dry_run_restore() {
        let script = Path::new("C:\\server-mode\\server-mode.ps1");
        let state = Path::new("C:\\server-mode\\state");
        let out = Path::new("C:\\tmp\\res.json");

        let apply_args = build_powershell_args_with_options(
            ServerModeActionKind::ApplyClusterAppliance,
            script,
            state,
            out,
            true,
            true,
        );
        assert!(apply_args.windows(2).any(|w| w[0] == "-Level" && w[1] == "Aggressive"));
        assert!(apply_args.contains(&"-ClusterAppliance".to_string()));
        assert!(apply_args.contains(&"-ForceHost".to_string()));
        assert!(apply_args.contains(&"-DryRun".to_string()));
        assert!(apply_args.contains(&"-Json".to_string()));

        let sweep_args = build_powershell_args_with_options(
            ServerModeActionKind::SweepProcesses,
            script,
            state,
            out,
            true,
            true,
        );
        assert!(sweep_args.windows(2).any(|w| w[0] == "-Action" && w[1] == "SweepProcesses"));
        assert!(!operation_result_is_fresh(None, None));
        let t0 = SystemTime::UNIX_EPOCH + Duration::from_secs(10);
        let t1 = SystemTime::UNIX_EPOCH + Duration::from_secs(11);
        assert!(operation_result_is_fresh(None, Some(t0)));
        assert!(!operation_result_is_fresh(Some(t0), Some(t0)));
        assert!(operation_result_is_fresh(Some(t0), Some(t1)));
        assert!(sweep_args.contains(&"-ClusterAppliance".to_string()));
        assert!(sweep_args.contains(&"-ForceHost".to_string()));
        assert!(sweep_args.contains(&"-DryRun".to_string()));

        let restore_dry_args = build_powershell_args_with_options(
            ServerModeActionKind::RestoreFull,
            script,
            state,
            out,
            false,
            true,
        );
        assert!(restore_dry_args.windows(2).any(|w| w[0] == "-Action" && w[1] == "Restore"));
        assert!(restore_dry_args.contains(&"-RevertBootTier".to_string()));
        assert!(restore_dry_args.contains(&"-DryRun".to_string()));

        assert_eq!(
            ServerModeController::parse_action("ApplyClusterAppliance"),
            Some(ServerModeActionKind::ApplyClusterAppliance)
        );
        assert_eq!(
            ServerModeController::parse_action("SweepProcesses"),
            Some(ServerModeActionKind::SweepProcesses)
        );
    }

    #[test]
    fn operation_result_parses_top_level_and_nested_cluster_sweep_metrics() {
        let top_level_json = r#"{
            "ok": true,
            "exitCode": 0,
            "action": "SweepProcesses",
            "summary": "Preview: 2 processes would be stopped.",
            "wouldKillCount": 2,
            "estimatedReclaimedMb": 1450.5,
            "wouldKill": [
                { "pid": 1111, "name": "chrome.exe", "ramMb": 950.0, "vramMb": 250.5 },
                { "pid": 2222, "name": "discord.exe", "ramMb": 250.0, "vramMb": 0.0 }
            ]
        }"#;
        let parsed = parse_operation_result_json(top_level_json).unwrap();
        assert_eq!(parsed.effective_would_kill_count(), 2);
        assert!((parsed.effective_estimated_reclaimed_mb() - 1450.5).abs() < 1e-6);
        let procs = parsed.effective_swept_processes(true);
        assert_eq!(procs.len(), 2);
        assert_eq!(procs[0].name, "chrome.exe");

        let nested_stdout = "INFO starting\n{\"exitCode\":0,\"summary\":\"Apply complete\",\"reclaimed\":{\"ramReclaimedMb\":320.0,\"gpuVramFreedMb\":128.0},\"metrics\":{\"ramReclaimedMb\":320.0,\"gpuVramFreedMb\":128.0},\"clusterSweep\":{\"wouldKillCount\":0,\"killedCount\":1,\"estimatedReclaimedMb\":512.0,\"killed\":[{\"pid\":3333,\"name\":\"spotify.exe\",\"ramMb\":512.0,\"vramMb\":0.0}]}}\n";
        let nested = parse_embedded_operation_result_json(nested_stdout, 0).unwrap();
        assert!(nested.ok);
        assert_eq!(nested.effective_would_kill_count(), 1);
        assert!((nested.effective_estimated_reclaimed_mb() - 512.0).abs() < 1e-6);
        let killed = nested.effective_swept_processes(false);
        assert_eq!(killed.len(), 1);
        assert_eq!(killed[0].pid, 3333);

        // State JSON containing both reclaimed and metrics (exact server-mode.ps1 v2 output)
        let dual_state_json = r#"{
            "schemaVersion": 2,
            "phase": "ServerModeAggressive",
            "enabled": true,
            "activeLevel": "aggressive",
            "reclaimed": { "ramReclaimedMb": 410.0, "gpuVramFreedMb": 200.0 },
            "metrics": { "ramReclaimedMb": 410.0, "gpuVramFreedMb": 200.0 }
        }"#;
        let state_parsed = parse_state_json(dual_state_json);
        assert!(state_parsed.enabled);
        assert!((state_parsed.effective_reclaimed().ram_reclaimed_mb - 410.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn restore_dry_run_invokes_powershell_with_dry_run_and_never_schtasks() {
        let tmp = tempfile::TempDir::new().unwrap();
        let tk_dir = tmp.path().join("toolkit");
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&tk_dir).unwrap();
        fs::create_dir_all(&state_dir).unwrap();

        let stub_ps1 = tk_dir.join("server-mode.ps1");
        fs::write(
            &stub_ps1,
            r#"param(
    [string]$Action,
    [string]$Scope,
    [switch]$RevertBootTier,
    [switch]$DryRun,
    [switch]$Json,
    [string]$StateDir,
    [string]$ResultFile
)
$payload = [ordered]@{
    ok = $true
    action = $Action
    dryRun = [bool]$DryRun
    exitCode = $(if ($DryRun -and $RevertBootTier) { 0 } else { 99 })
    summary = "stub action=$Action dryRun=$([bool]$DryRun) revert=$([bool]$RevertBootTier)"
}
$payload | ConvertTo-Json -Depth 4 | Set-Content -Path $ResultFile -Encoding UTF8
exit $payload.exitCode
"#,
        )
        .unwrap();

        let ctrl = ServerModeController::new(Some(tk_dir), Some(state_dir));
        let res = ctrl.execute_restore_action(true, true).await;
        assert!(res.ok, "expected dry-run restore ok, got: {:?}", res);
        assert_eq!(res.exit_code, 0);
        assert!(res.summary.contains("dryRun=True"));
        assert!(res.summary.contains("revert=True"));
    }
}
