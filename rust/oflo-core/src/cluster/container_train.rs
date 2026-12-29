//! Pure-Rust multi-node container training orchestrator for `Offload` (`Oflo`).
//!
//! Responsibilities:
//! - Cross-OS hardware vendor/device detection (`Cuda`, `Rocm`, `Xpu`, `Mps`, `Cpu`) and
//!   Docker runtime / GPU-passthrough flag probing (`--gpus all`, `--device=/dev/kfd --device=/dev/dri`,
//!   or clean native fallback for macOS MPS and hosts without Docker).
//! - Cross-OS physical NIC ranking (`DirectEthernet > LanEthernet > Wifi`, filtering out
//!   virtual/VPN/container bridge adapters) plus Windows Private+Public and Linux firewall preflight.
//! - Coordinated multi-PC pre-flight inference drain (`ollama`/`llama-server`/`rpc-server`) and
//!   RAII restore across the Coordinator and every paired Worker (`:11438`) strictly BEFORE
//!   container launch (eliminating `t=0s` VRAM poisoning).
//! - Fixed-port NAT-safe container launch spec (`29500`, `29510`, `29520`, private token env-file,
//!   `--host-pid`, volume mounts, `run-lock.json`, `workload`, `trainer_backend`).
//! - Concurrency-safe finite state machine (`ContainerTrainFsm`) with monotonic `run_epoch` fencing.
//! - Live `:29520/api/v1/events` SSE subscriber forwarding real per-device telemetry and loud
//!   `clusterError` / `degradedSoloReason` into `ClusterSupervisorState` and atomic `training-status.json`.

use crate::cluster::models::{
    ClusterTransportMode, LinkClass, ParallelismMode,
};
use crate::cluster::profiler;
use crate::cluster::supervisor::ZeroZombieChildGuard;
use crate::config::write_atomic;
use crate::lan_policy::{self, ClusterLanInterface};
use crate::models::TrainingStatus;
use chrono::{DateTime, Utc};
use futures_util::StreamExt;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::future::Future;
use std::net::{IpAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::watch;

// ============================================================================
// Constants & Parameter Normalizers
// ============================================================================

pub const DEFAULT_CONTROL_PORT: u16 = 29500;
pub const DEFAULT_TENSOR_PORT: u16 = 29510;
pub const DEFAULT_TELEMETRY_PORT: u16 = 29520;
pub const DEFAULT_COLLECTIVE_FAST_PORT: u16 = 29515;

pub const DEFAULT_IMAGE_CUDA: &str = "oflo-train-engine:cuda";
pub const DEFAULT_IMAGE_ROCM: &str = "oflo-train-engine:rocm";
pub const DEFAULT_IMAGE_XPU: &str = "oflo-train-engine:cpu";
pub const DEFAULT_IMAGE_CPU: &str = "oflo-train-engine:cpu";

pub const VALID_TRAINER_BACKENDS: &[&str] = &[
    "native",
    "trl",
    "unsloth",
    "llama_factory",
    "axolotl",
    "torchtune",
];

pub const VALID_WORKLOADS: &[&str] = &["sft", "dpo", "grpo"];

pub fn normalize_trainer_backend(raw: &str) -> String {
    let norm = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
    match norm.as_str() {
        "trl" | "hf_trl" | "hftrl" => "trl".to_string(),
        "unsloth" => "unsloth".to_string(),
        "llama_factory" | "llamafactory" => "llama_factory".to_string(),
        "axolotl" => "axolotl".to_string(),
        "torchtune" | "torch_tune" => "torchtune".to_string(),
        _ => "native".to_string(),
    }
}

pub fn normalize_workload(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
        "dpo" | "preference" | "preference_dpo" => "dpo".to_string(),
        "grpo" | "rl" | "rl_grpo" => "grpo".to_string(),
        _ => "sft".to_string(),
    }
}

pub fn normalize_container_parallelism(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().replace(['-', ' '], "_").as_str() {
        "solo" => "solo".to_string(),
        "pipeline_1f1b" | "pipeline1f1b" | "pipeline_model_parallel" | "pipelinemodelparallel"
        | "pipeline" | "model_parallel" | "pp" => "pipeline_1f1b".to_string(),
        "weighted_diloco" | "weighteddiloco" | "diloco" | "data_parallel" | "dataparallel"
        | "dp" => "weighted_diloco".to_string(),
        _ => "auto".to_string(),
    }
}

pub fn parallelism_mode_to_container_arg(mode: ParallelismMode) -> &'static str {
    match mode {
        ParallelismMode::Auto | ParallelismMode::Hybrid => "auto",
        ParallelismMode::DataParallel => "weighted_diloco",
        ParallelismMode::PipelineModelParallel => "pipeline_1f1b",
    }
}

// ============================================================================
// Cross-OS Hardware Vendor/Device Detection & Docker Runtime Probe
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum HardwareBackend {
    Cuda,
    Rocm,
    Xpu,
    Mps,
    #[default]
    Cpu,
}

impl HardwareBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            HardwareBackend::Cuda => "cuda",
            HardwareBackend::Rocm => "rocm",
            HardwareBackend::Xpu => "xpu",
            HardwareBackend::Mps => "mps",
            HardwareBackend::Cpu => "cpu",
        }
    }

    pub fn docker_image_tag(self) -> &'static str {
        match self {
            HardwareBackend::Cuda => DEFAULT_IMAGE_CUDA,
            HardwareBackend::Rocm => DEFAULT_IMAGE_ROCM,
            HardwareBackend::Xpu => DEFAULT_IMAGE_XPU,
            HardwareBackend::Mps | HardwareBackend::Cpu => DEFAULT_IMAGE_CPU,
        }
    }

    pub fn docker_gpu_flags(self) -> Vec<String> {
        match self {
            HardwareBackend::Cuda => vec!["--gpus".to_string(), "all".to_string()],
            HardwareBackend::Rocm => vec![
                "--device=/dev/kfd".to_string(),
                "--device=/dev/dri".to_string(),
                "--group-add=video".to_string(),
            ],
            HardwareBackend::Xpu => vec!["--device=/dev/dri".to_string()],
            HardwareBackend::Mps | HardwareBackend::Cpu => Vec::new(),
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cuda" | "nvidia" => HardwareBackend::Cuda,
            "rocm" | "amd" | "hip" => HardwareBackend::Rocm,
            "xpu" | "intel" => HardwareBackend::Xpu,
            "mps" | "apple" | "metal" => HardwareBackend::Mps,
            _ => HardwareBackend::Cpu,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ContainerRuntimeMode {
    DockerNat,
    DockerHost,
    #[default]
    Native,
}

impl ContainerRuntimeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ContainerRuntimeMode::DockerNat => "docker_nat",
            ContainerRuntimeMode::DockerHost => "docker_host",
            ContainerRuntimeMode::Native => "native",
        }
    }

    pub fn is_docker(self) -> bool {
        matches!(
            self,
            ContainerRuntimeMode::DockerNat | ContainerRuntimeMode::DockerHost
        )
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "docker_nat" | "dockernat" | "docker" | "bridge" => ContainerRuntimeMode::DockerNat,
            "docker_host" | "dockerhost" | "host" => ContainerRuntimeMode::DockerHost,
            _ => ContainerRuntimeMode::Native,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DetectedHardwareDevice {
    pub device_index: u32,
    pub backend: HardwareBackend,
    pub name: String,
    pub vram_total_mb: u64,
    pub vram_free_mb: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch_tag: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareProbeReport {
    pub primary_backend: HardwareBackend,
    pub os_family: String,
    pub devices: Vec<DetectedHardwareDevice>,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub ram_total_mb: u64,
    pub ram_free_mb: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DockerRuntimeProbe {
    pub docker_cli_found: bool,
    pub daemon_reachable: bool,
    pub gpu_passthrough_supported: bool,
    pub recommended_mode: ContainerRuntimeMode,
    pub gpu_flags: Vec<String>,
    pub image_present: bool,
    pub image_tag: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

pub fn current_os_family() -> &'static str {
    if cfg!(target_os = "windows") {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else {
        std::env::consts::OS
    }
}

/// Pure classifier mapping a GPU/accelerator adapter string to its `HardwareBackend`.
pub fn classify_gpu_vendor_name(name: &str) -> HardwareBackend {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return HardwareBackend::Cpu;
    }
    if lower.contains("nvidia")
        || lower.contains("geforce")
        || lower.contains("rtx")
        || lower.contains("gtx")
        || lower.contains("quadro")
        || lower.contains("tesla")
        || lower.contains("blackwell")
        || lower.contains("hopper")
        || lower.contains("ada lovelace")
        || lower.contains("h100")
        || lower.contains("h200")
        || lower.contains("a100")
        || lower.contains("l40")
    {
        return HardwareBackend::Cuda;
    }
    if lower.contains("amd")
        || lower.contains("radeon")
        || lower.contains("instinct")
        || lower.contains("mi210")
        || lower.contains("mi250")
        || lower.contains("mi300")
        || lower.contains("mi325")
        || lower.contains("rx ")
    {
        return HardwareBackend::Rocm;
    }
    if lower.contains("intel")
        && (lower.contains("arc")
            || lower.contains("data center gpu")
            || lower.contains("max")
            || lower.contains("flex")
            || lower.contains("xpu"))
    {
        return HardwareBackend::Xpu;
    }
    if lower.contains("apple m1")
        || lower.contains("apple m2")
        || lower.contains("apple m3")
        || lower.contains("apple m4")
        || lower.contains("apple m5")
        || lower.contains("apple silicon")
        || lower.contains("mps")
    {
        return HardwareBackend::Mps;
    }
    HardwareBackend::Cpu
}

/// Pure decision function choosing `(ContainerRuntimeMode, gpu_flags, fallback_reason)`
/// across Windows, Linux, and macOS for all 5 hardware backends.
pub fn select_runtime_mode(
    os_family: &str,
    backend: HardwareBackend,
    docker_available: bool,
    docker_gpu_ok: bool,
    prefer_host_net: bool,
    force_native: bool,
) -> (ContainerRuntimeMode, Vec<String>, Option<String>) {
    if force_native {
        return (
            ContainerRuntimeMode::Native,
            Vec::new(),
            Some("Native runtime explicitly requested (--native).".to_string()),
        );
    }
    if backend == HardwareBackend::Mps {
        return (
            ContainerRuntimeMode::Native,
            Vec::new(),
            Some("Apple Silicon MPS uses native macOS Metal runtime (Docker Desktop lacks MPS GPU passthrough).".to_string()),
        );
    }
    if !docker_available {
        return (
            ContainerRuntimeMode::Native,
            Vec::new(),
            Some("Docker daemon is unavailable; using native Python oflo-train runtime fallback.".to_string()),
        );
    }
    if matches!(
        backend,
        HardwareBackend::Cuda | HardwareBackend::Rocm | HardwareBackend::Xpu
    ) && !docker_gpu_ok
    {
        return (
            ContainerRuntimeMode::Native,
            Vec::new(),
            Some(format!(
                "Docker GPU passthrough for '{}' is unavailable; falling back to native runtime.",
                backend.as_str()
            )),
        );
    }

    let mode = if os_family.eq_ignore_ascii_case("linux") && prefer_host_net {
        ContainerRuntimeMode::DockerHost
    } else {
        ContainerRuntimeMode::DockerNat
    };
    (mode, backend.docker_gpu_flags(), None)
}

fn hide_window_if_windows(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

fn run_command_capture_bounded(program: &str, args: &[&str], timeout_ms: u64) -> Option<(bool, String)> {
    use std::io::Read;

    let mut cmd = Command::new(program);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_window_if_windows(&mut cmd);
    let mut child = cmd.spawn().ok()?;

    // Drain stdout and stderr concurrently so large outputs (e.g. Windows netsh rule dumps)
    // never fill the OS pipe buffer and deadlock try_wait().
    let stdout_handle = child.stdout.take().map(|mut r| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut r| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = r.read_to_end(&mut buf);
            buf
        })
    });

    let deadline = std::time::Instant::now() + Duration::from_millis(timeout_ms);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => return None,
        }
    };

    let stdout_bytes = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let mut combined = String::from_utf8_lossy(&stdout_bytes).to_string();
    if combined.trim().is_empty() {
        combined = String::from_utf8_lossy(&stderr_bytes).to_string();
    }
    Some((status.success(), combined))
}

fn probe_rocm_devices() -> Vec<DetectedHardwareDevice> {
    if let Some((true, out)) = run_command_capture_bounded(
        "rocm-smi",
        &["--showproductname", "--showmeminfo", "vram", "--csv"],
        2000,
    ) {
        let mut devices = Vec::new();
        for (idx, line) in out.lines().skip(1).enumerate() {
            let cols: Vec<&str> = line.split(',').map(str::trim).collect();
            if cols.len() < 2 {
                continue;
            }
            let name = cols.get(1).copied().unwrap_or("AMD ROCm GPU").to_string();
            let total_bytes = cols
                .get(2)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let used_bytes = cols
                .get(3)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let total_mb = total_bytes / (1024 * 1024);
            let free_mb = total_bytes.saturating_sub(used_bytes) / (1024 * 1024);
            devices.push(DetectedHardwareDevice {
                device_index: idx as u32,
                backend: HardwareBackend::Rocm,
                name,
                vram_total_mb: total_mb,
                vram_free_mb: free_mb,
                arch_tag: Some("rocm".to_string()),
            });
        }
        if !devices.is_empty() {
            return devices;
        }
    }

    #[cfg(target_os = "linux")]
    {
        if Path::new("/dev/kfd").exists() {
            return vec![DetectedHardwareDevice {
                device_index: 0,
                backend: HardwareBackend::Rocm,
                name: "AMD ROCm Device (/dev/kfd)".to_string(),
                vram_total_mb: 0,
                vram_free_mb: 0,
                arch_tag: Some("rocm".to_string()),
            }];
        }
    }

    Vec::new()
}

fn probe_xpu_devices() -> Vec<DetectedHardwareDevice> {
    if let Some((true, out)) = run_command_capture_bounded("xpu-smi", &["discovery", "--dump", "1,2"], 2000) {
        let mut devices = Vec::new();
        for (idx, line) in out.lines().skip(1).enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let name = trimmed
                .split(',')
                .nth(1)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Intel XPU")
                .to_string();
            devices.push(DetectedHardwareDevice {
                device_index: idx as u32,
                backend: HardwareBackend::Xpu,
                name,
                vram_total_mb: 0,
                vram_free_mb: 0,
                arch_tag: Some("xpu".to_string()),
            });
        }
        if !devices.is_empty() {
            return devices;
        }
    }
    Vec::new()
}

/// Cross-OS hardware vendor & accelerator probe returning normalized `HardwareProbeReport`.
pub fn detect_local_hardware() -> HardwareProbeReport {
    let os_family = current_os_family().to_string();
    let (ram_total_mb, ram_free_mb) = profiler::probe_total_and_free_ram_mb();

    // 1. NVIDIA CUDA via existing nvidia-smi / slots probe
    let nvidia_gpus = profiler::probe_gpus();
    if !nvidia_gpus.is_empty() {
        let devices: Vec<DetectedHardwareDevice> = nvidia_gpus
            .iter()
            .map(|g| DetectedHardwareDevice {
                device_index: g.index,
                backend: HardwareBackend::Cuda,
                name: g.name.clone(),
                vram_total_mb: g.vram_total_mb,
                vram_free_mb: g.vram_free_mb,
                arch_tag: Some("cuda".to_string()),
            })
            .collect();
        let total_vram_mb = devices.iter().map(|d| d.vram_total_mb).sum();
        let free_vram_mb = devices.iter().map(|d| d.vram_free_mb).sum();
        return HardwareProbeReport {
            primary_backend: HardwareBackend::Cuda,
            os_family,
            devices,
            total_vram_mb,
            free_vram_mb,
            ram_total_mb,
            ram_free_mb,
        };
    }

    // 2. AMD ROCm
    let rocm_devs = probe_rocm_devices();
    if !rocm_devs.is_empty() {
        let total_vram_mb = rocm_devs.iter().map(|d| d.vram_total_mb).sum();
        let free_vram_mb = rocm_devs.iter().map(|d| d.vram_free_mb).sum();
        return HardwareProbeReport {
            primary_backend: HardwareBackend::Rocm,
            os_family,
            devices: rocm_devs,
            total_vram_mb,
            free_vram_mb,
            ram_total_mb,
            ram_free_mb,
        };
    }

    // 3. Intel XPU
    let xpu_devs = probe_xpu_devices();
    if !xpu_devs.is_empty() {
        let total_vram_mb = xpu_devs.iter().map(|d| d.vram_total_mb).sum();
        let free_vram_mb = xpu_devs.iter().map(|d| d.vram_free_mb).sum();
        return HardwareProbeReport {
            primary_backend: HardwareBackend::Xpu,
            os_family,
            devices: xpu_devs,
            total_vram_mb,
            free_vram_mb,
            ram_total_mb,
            ram_free_mb,
        };
    }

    // 4. Apple Silicon MPS (macOS aarch64)
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        let mps_budget = (ram_total_mb as f64 * 0.75).round() as u64;
        let mps_free = (ram_free_mb as f64 * 0.75).round() as u64;
        return HardwareProbeReport {
            primary_backend: HardwareBackend::Mps,
            os_family,
            devices: vec![DetectedHardwareDevice {
                device_index: 0,
                backend: HardwareBackend::Mps,
                name: "Apple Silicon Unified GPU (MPS)".to_string(),
                vram_total_mb: mps_budget,
                vram_free_mb: mps_free,
                arch_tag: Some("mps".to_string()),
            }],
            total_vram_mb: mps_budget,
            free_vram_mb: mps_free,
            ram_total_mb,
            ram_free_mb,
        };
    }

    // 5. CPU fallback
    HardwareProbeReport {
        primary_backend: HardwareBackend::Cpu,
        os_family,
        devices: vec![DetectedHardwareDevice {
            device_index: 0,
            backend: HardwareBackend::Cpu,
            name: format!("CPU ({} threads)", std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)),
            vram_total_mb: 0,
            vram_free_mb: 0,
            arch_tag: Some(std::env::consts::ARCH.to_string()),
        }],
        total_vram_mb: 0,
        free_vram_mb: 0,
        ram_total_mb,
        ram_free_mb,
    }
}

/// Probes local Docker CLI, daemon reachability, GPU passthrough support, and image presence.
pub fn probe_docker_runtime(
    backend: HardwareBackend,
    prefer_host_net: bool,
    force_native: bool,
) -> DockerRuntimeProbe {
    let image_tag = backend.docker_image_tag().to_string();
    let cli_check = run_command_capture_bounded("docker", &["--version"], 1500);
    let docker_cli_found = cli_check.as_ref().is_some_and(|(ok, _)| *ok);

    let (daemon_reachable, server_version, runtimes_blob) = if docker_cli_found {
        match run_command_capture_bounded(
            "docker",
            &["info", "--format", "{{.ServerVersion}}|{{.Runtimes}}"],
            3000,
        ) {
            Some((true, text)) => {
                let trimmed = text.trim();
                let mut parts = trimmed.splitn(2, '|');
                let ver = parts.next().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
                let rt = parts.next().unwrap_or("").to_ascii_lowercase();
                (true, ver, rt)
            }
            _ => (false, None, String::new()),
        }
    } else {
        (false, None, String::new())
    };

    let image_present = if daemon_reachable {
        run_command_capture_bounded("docker", &["image", "inspect", &image_tag], 2000)
            .is_some_and(|(ok, _)| ok)
    } else {
        false
    };

    let gpu_passthrough_supported = match backend {
        HardwareBackend::Cuda => {
            if !daemon_reachable {
                false
            } else if cfg!(target_os = "windows") {
                // Docker Desktop WSL2 backend exposes `--gpus all` whenever NVIDIA driver is present.
                !profiler::probe_gpus().is_empty()
            } else {
                runtimes_blob.contains("nvidia") || Path::new("/usr/bin/nvidia-container-runtime").exists()
            }
        }
        HardwareBackend::Rocm => {
            daemon_reachable && Path::new("/dev/kfd").exists() && Path::new("/dev/dri").exists()
        }
        HardwareBackend::Xpu => daemon_reachable && Path::new("/dev/dri").exists(),
        HardwareBackend::Mps => false,
        HardwareBackend::Cpu => daemon_reachable,
    };

    let (mut recommended_mode, mut gpu_flags, mut fallback_reason) = select_runtime_mode(
        current_os_family(),
        backend,
        daemon_reachable,
        gpu_passthrough_supported,
        prefer_host_net,
        force_native,
    );
    if recommended_mode.is_docker() && !image_present {
        recommended_mode = ContainerRuntimeMode::Native;
        gpu_flags.clear();
        fallback_reason = Some(format!(
            "Docker image '{image_tag}' is not built locally; using native Python oflo-train runtime fallback."
        ));
    }

    DockerRuntimeProbe {
        docker_cli_found,
        daemon_reachable,
        gpu_passthrough_supported,
        recommended_mode,
        gpu_flags,
        image_present,
        image_tag,
        server_version,
        fallback_reason,
    }
}

// ============================================================================
// Cross-OS Physical NIC Ranking & Firewall Preflight Diagnostics
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhysicalLinkRank {
    DirectEthernet,
    LanEthernet,
    Wifi,
}

impl PhysicalLinkRank {
    pub fn priority(self) -> u8 {
        match self {
            PhysicalLinkRank::DirectEthernet => 3,
            PhysicalLinkRank::LanEthernet => 2,
            PhysicalLinkRank::Wifi => 1,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            PhysicalLinkRank::DirectEthernet => "direct_ethernet",
            PhysicalLinkRank::LanEthernet => "lan_ethernet",
            PhysicalLinkRank::Wifi => "wifi",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RankedNicEndpoint {
    pub ip: String,
    pub link_class: PhysicalLinkRank,
    pub adapter_name: String,
    pub description: String,
    pub link_speed_mbps: u64,
    pub is_link_local: bool,
}

/// Returns `true` when an interface is a virtual bridge, container network, hypervisor switch,
/// VPN tunnel, Tailscale CGNAT, or non-private IP that MUST be excluded from cluster advertising.
pub fn is_virtual_or_vpn_adapter(adapter_name: &str, description: &str, ip: IpAddr) -> bool {
    let norm_ip = lan_policy::normalize_ip(ip);
    if lan_policy::is_loopback(norm_ip) || lan_policy::is_tailscale_cgnat(norm_ip) {
        return true;
    }
    if let IpAddr::V4(v4) = norm_ip {
        let b = v4.octets();
        // Exclude Docker default bridge 172.17.0.0/16 and multicast/broadcast/unspecified.
        if (b[0] == 172 && b[1] == 17) || v4.is_multicast() || v4.is_unspecified() || v4.is_broadcast() {
            return true;
        }
    }
    if !lan_policy::is_rfc1918_lan(norm_ip) && !lan_policy::is_rfc3927_link_local(norm_ip) {
        return true;
    }

    let combined = format!("{adapter_name} {description}").to_ascii_lowercase();
    for needle in [
        "vethernet",
        "hyper-v",
        "wsl",
        "docker",
        "virtualbox",
        "vmware",
        "tailscale",
        "wireguard",
        "zerotier",
        "openvpn",
        "wintun",
        "nordlynx",
        "tap-windows",
        "cloudflare warp",
        "mullvad",
        "anyconnect",
        "vpn",
        "hamachi",
        "radmin",
        "bluetooth",
        "npcap",
        "loopback",
    ] {
        if combined.contains(needle) {
            return true;
        }
    }
    let name_lower = adapter_name.trim().to_ascii_lowercase();
    for prefix in ["docker", "veth", "br-", "virbr", "tailscale", "wg", "zt", "tun", "tap", "utun"] {
        if name_lower.starts_with(prefix) {
            return true;
        }
    }
    false
}

/// Pure physical NIC ranker: strictly `DirectEthernet > LanEthernet > Wifi`, then highest link speed.
pub fn rank_physical_nics_from(ifaces: &[ClusterLanInterface]) -> Vec<RankedNicEndpoint> {
    let mut ranked = Vec::new();
    for cand in ifaces {
        let ip = IpAddr::V4(cand.iface.address);
        if is_virtual_or_vpn_adapter(&cand.adapter_name, &cand.description, ip) {
            continue;
        }
        if !lan_policy::is_trusted_cluster_lan_ip(ip, cand.iface.link_class) {
            continue;
        }
        let link_class = if lan_policy::is_physical_wired_direct_ethernet_ip(ip, cand.iface.link_class) {
            PhysicalLinkRank::DirectEthernet
        } else if cand.iface.link_class == LinkClass::WiredEthernet {
            PhysicalLinkRank::LanEthernet
        } else if cand.iface.link_class == LinkClass::Wifi {
            PhysicalLinkRank::Wifi
        } else {
            continue;
        };

        let ip_str = cand.iface.address.to_string();
        if ranked.iter().any(|r: &RankedNicEndpoint| r.ip == ip_str) {
            continue;
        }
        ranked.push(RankedNicEndpoint {
            ip: ip_str,
            link_class,
            adapter_name: cand.adapter_name.clone(),
            description: cand.description.clone(),
            link_speed_mbps: cand.iface.link_speed_mbps,
            is_link_local: lan_policy::is_rfc3927_link_local(ip),
        });
    }

    ranked.sort_by(|a, b| {
        b.link_class
            .priority()
            .cmp(&a.link_class.priority())
            .then_with(|| b.link_speed_mbps.cmp(&a.link_speed_mbps))
            .then_with(|| a.ip.cmp(&b.ip))
    });
    ranked
}

/// Enumerates and ranks all physical NICs on this host (`DirectEthernet > LanEthernet > Wifi`).
pub fn discover_ranked_physical_nics(
    transport_mode: ClusterTransportMode,
    preferred_nic: Option<&str>,
) -> Vec<RankedNicEndpoint> {
    let ifaces = lan_policy::get_local_cluster_interfaces(ClusterTransportMode::Auto, preferred_nic);
    let mut ranked = rank_physical_nics_from(&ifaces);
    if transport_mode == ClusterTransportMode::WifiLan {
        ranked.retain(|n| n.link_class == PhysicalLinkRank::Wifi);
    } else if transport_mode == ClusterTransportMode::EthernetSwitch {
        ranked.retain(|n| !n.is_link_local);
    }
    ranked
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FirewallPortStatus {
    pub port: u16,
    pub protocol: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub private_profile_allowed: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_profile_allowed: Option<bool>,
    pub ok: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FirewallPreflightReport {
    pub os_family: String,
    pub ok: bool,
    pub checked_ports: Vec<FirewallPortStatus>,
    pub warnings: Vec<String>,
    pub remediation_commands: Vec<String>,
}

/// Pure parser for Windows `netsh advfirewall firewall show rule name=all dir=in` output.
/// Explicitly verifies BOTH `Private` AND `Public` profiles for each required port because
/// Windows classifies direct-cable Ethernet (`169.254.0.0/16`) as `Public` ("Unidentified network").
pub fn evaluate_windows_firewall_rules(netsh_output: &str, ports: &[u16]) -> FirewallPreflightReport {
    #[derive(Default)]
    struct RuleInfo {
        enabled: bool,
        allow: bool,
        profiles: String,
        protocol: String,
        local_port: String,
    }

    let mut rules: Vec<RuleInfo> = Vec::new();
    let mut cur = RuleInfo::default();
    let mut has_any = false;
    for raw_line in netsh_output.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            if has_any {
                rules.push(std::mem::take(&mut cur));
                has_any = false;
            }
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_ascii_lowercase();
            has_any = true;
            match key.as_str() {
                "enabled" => cur.enabled = val == "yes" || val == "true",
                "action" => cur.allow = val == "allow",
                "profiles" => cur.profiles = val,
                "protocol" => cur.protocol = val,
                "localport" => cur.local_port = val,
                _ => {}
            }
        }
    }
    if has_any {
        rules.push(cur);
    }

    let port_matches = |spec: &str, port: u16| -> bool {
        if spec == "any" {
            return true;
        }
        for tok in spec.split(',') {
            let t = tok.trim();
            if let Ok(p) = t.parse::<u16>() {
                if p == port {
                    return true;
                }
            } else if let Some((lo_s, hi_s)) = t.split_once('-') {
                if let (Ok(lo), Ok(hi)) = (lo_s.trim().parse::<u16>(), hi_s.trim().parse::<u16>()) {
                    if port >= lo && port <= hi {
                        return true;
                    }
                }
            }
        }
        false
    };

    let mut checked_ports = Vec::with_capacity(ports.len());
    let mut warnings = Vec::new();
    let mut remediation = Vec::new();

    for &port in ports {
        let mut priv_ok = false;
        let mut pub_ok = false;
        for r in &rules {
            if !r.enabled || !r.allow {
                continue;
            }
            if !r.protocol.is_empty() && r.protocol != "tcp" && r.protocol != "any" {
                continue;
            }
            if !port_matches(&r.local_port, port) {
                continue;
            }
            if r.profiles.contains("any") || r.profiles.contains("private") {
                priv_ok = true;
            }
            if r.profiles.contains("any") || r.profiles.contains("public") {
                pub_ok = true;
            }
        }
        let ok = priv_ok && pub_ok;
        let detail = if ok {
            "Inbound TCP allowed on Private + Public profiles".to_string()
        } else if priv_ok && !pub_ok {
            warnings.push(format!(
                "TCP :{port} is allowed on Private only — missing Public profile (Direct Ethernet 169.254.x.x will be blocked)."
            ));
            remediation.push(format!(
                "netsh advfirewall firewall add rule name=\"Oflo Train TCP {port}\" dir=in action=allow protocol=TCP localport={port} profile=private,public"
            ));
            "Allowed on Private only (MISSING Public profile for Direct Ethernet)".to_string()
        } else if !priv_ok && pub_ok {
            warnings.push(format!("TCP :{port} is allowed on Public only — missing Private LAN profile."));
            remediation.push(format!(
                "netsh advfirewall firewall add rule name=\"Oflo Train TCP {port}\" dir=in action=allow protocol=TCP localport={port} profile=private,public"
            ));
            "Allowed on Public only (MISSING Private profile)".to_string()
        } else {
            warnings.push(format!("No inbound Windows Firewall allow rule found for TCP :{port} (Private+Public)."));
            remediation.push(format!(
                "netsh advfirewall firewall add rule name=\"Oflo Train TCP {port}\" dir=in action=allow protocol=TCP localport={port} profile=private,public"
            ));
            "Missing inbound allow rule on Private + Public profiles".to_string()
        };

        checked_ports.push(FirewallPortStatus {
            port,
            protocol: "tcp".to_string(),
            private_profile_allowed: Some(priv_ok),
            public_profile_allowed: Some(pub_ok),
            ok,
            detail,
        });
    }

    let all_ok = checked_ports.iter().all(|p| p.ok);
    FirewallPreflightReport {
        os_family: "windows".to_string(),
        ok: all_ok,
        checked_ports,
        warnings,
        remediation_commands: remediation,
    }
}

/// Pure parser for Linux `ufw status` output.
pub fn evaluate_linux_ufw_output(ufw_output: &str, ports: &[u16]) -> FirewallPreflightReport {
    let lower = ufw_output.to_ascii_lowercase();
    if lower.contains("status: inactive") {
        let checked_ports = ports
            .iter()
            .map(|&port| FirewallPortStatus {
                port,
                protocol: "tcp".to_string(),
                private_profile_allowed: None,
                public_profile_allowed: None,
                ok: true,
                detail: "ufw inactive (ports unrestricted)".to_string(),
            })
            .collect();
        return FirewallPreflightReport {
            os_family: "linux".to_string(),
            ok: true,
            checked_ports,
            warnings: Vec::new(),
            remediation_commands: Vec::new(),
        };
    }

    let mut checked_ports = Vec::with_capacity(ports.len());
    let mut warnings = Vec::new();
    let mut remediation = Vec::new();

    for &port in ports {
        let p_str = port.to_string();
        let allowed = ufw_output.lines().any(|line| {
            let l = line.to_ascii_lowercase();
            if !l.contains("allow") {
                return false;
            }
            if l.contains(&format!("{p_str}/tcp")) || l.starts_with(&format!("{p_str} ")) {
                return true;
            }
            // Match range like `29500:29520/tcp`
            for token in l.split_whitespace() {
                let clean = token.trim_end_matches("/tcp");
                if let Some((lo_s, hi_s)) = clean.split_once(':') {
                    if let (Ok(lo), Ok(hi)) = (lo_s.parse::<u16>(), hi_s.parse::<u16>()) {
                        if port >= lo && port <= hi {
                            return true;
                        }
                    }
                }
            }
            false
        });
        if !allowed {
            warnings.push(format!("Linux ufw active and TCP :{port} is not explicitly allowed."));
            remediation.push(format!("sudo ufw allow {port}/tcp"));
        }
        checked_ports.push(FirewallPortStatus {
            port,
            protocol: "tcp".to_string(),
            private_profile_allowed: None,
            public_profile_allowed: None,
            ok: allowed,
            detail: if allowed {
                "Allowed by ufw".to_string()
            } else {
                "Blocked or unconfigured in active ufw".to_string()
            },
        });
    }

    let all_ok = checked_ports.iter().all(|p| p.ok);
    FirewallPreflightReport {
        os_family: "linux".to_string(),
        ok: all_ok,
        checked_ports,
        warnings,
        remediation_commands: remediation,
    }
}

/// Runs cross-OS inbound firewall diagnostics for the fixed cluster training ports.
pub fn run_firewall_preflight(ports: &[u16]) -> FirewallPreflightReport {
    #[cfg(windows)]
    {
        if let Some((true, out)) = run_command_capture_bounded(
            "netsh",
            &["advfirewall", "firewall", "show", "rule", "name=all", "dir=in"],
            4000,
        ) {
            return evaluate_windows_firewall_rules(&out, ports);
        }
        FirewallPreflightReport {
            os_family: "windows".to_string(),
            ok: false,
            checked_ports: ports
                .iter()
                .map(|&port| FirewallPortStatus {
                    port,
                    protocol: "tcp".to_string(),
                    private_profile_allowed: None,
                    public_profile_allowed: None,
                    ok: false,
                    detail: "Unable to query Windows Firewall via netsh".to_string(),
                })
                .collect(),
            warnings: vec!["Could not inspect Windows Firewall rules via netsh.".to_string()],
            remediation_commands: ports
                .iter()
                .map(|p| {
                    format!(
                        "netsh advfirewall firewall add rule name=\"Oflo Train TCP {p}\" dir=in action=allow protocol=TCP localport={p} profile=private,public"
                    )
                })
                .collect(),
        }
    }

    #[cfg(target_os = "linux")]
    {
        if let Some((true, out)) = run_command_capture_bounded("ufw", &["status"], 2000) {
            return evaluate_linux_ufw_output(&out, ports);
        }
        FirewallPreflightReport {
            os_family: "linux".to_string(),
            ok: true,
            checked_ports: ports
                .iter()
                .map(|&port| FirewallPortStatus {
                    port,
                    protocol: "tcp".to_string(),
                    private_profile_allowed: None,
                    public_profile_allowed: None,
                    ok: true,
                    detail: "ufw not active or not installed; verify nftables/firewalld if remote joins fail".to_string(),
                })
                .collect(),
            warnings: Vec::new(),
            remediation_commands: Vec::new(),
        }
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        FirewallPreflightReport {
            os_family: current_os_family().to_string(),
            ok: true,
            checked_ports: ports
                .iter()
                .map(|&port| FirewallPortStatus {
                    port,
                    protocol: "tcp".to_string(),
                    private_profile_allowed: None,
                    public_profile_allowed: None,
                    ok: true,
                    detail: "Non-Windows/Linux host firewall check skipped (verify Application Firewall if remote joins fail)".to_string(),
                })
                .collect(),
            warnings: Vec::new(),
            remediation_commands: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PortAvailabilityCheck {
    pub port: u16,
    pub available: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContainerTrainDoctorReport {
    pub ok: bool,
    pub checked_at_utc: String,
    pub hardware: HardwareProbeReport,
    pub docker: DockerRuntimeProbe,
    pub ranked_nics: Vec<RankedNicEndpoint>,
    pub recommended_advertise_ip: Option<String>,
    pub firewall: FirewallPreflightReport,
    pub ports: Vec<PortAvailabilityCheck>,
    pub training_cluster_dir: Option<String>,
    pub native_python_exe: Option<String>,
    pub supported_trainer_backends: Vec<String>,
    pub warnings: Vec<String>,
}

pub fn check_tcp_port_available(port: u16) -> bool {
    TcpListener::bind(("0.0.0.0", port)).is_ok()
}

/// Runs the complete `oflo-mcp train doctor` diagnostic suite.
pub fn run_train_doctor(repo_root: Option<&Path>) -> ContainerTrainDoctorReport {
    let hardware = detect_local_hardware();
    let docker = probe_docker_runtime(hardware.primary_backend, true, false);
    let ranked_nics = discover_ranked_physical_nics(ClusterTransportMode::Auto, None);
    let recommended_advertise_ip = ranked_nics.first().map(|n| n.ip.clone());
    let ports_to_check = [DEFAULT_CONTROL_PORT, DEFAULT_TENSOR_PORT, DEFAULT_TELEMETRY_PORT];
    let firewall = run_firewall_preflight(&ports_to_check);
    let ports: Vec<PortAvailabilityCheck> = ports_to_check
        .iter()
        .map(|&port| PortAvailabilityCheck {
            port,
            available: check_tcp_port_available(port),
        })
        .collect();
    let tc_dir = resolve_training_cluster_dir(repo_root);
    let native_py = resolve_native_python_exe(repo_root);

    let mut warnings = Vec::new();
    if let Some(ref fb) = docker.fallback_reason {
        warnings.push(fb.clone());
    }
    if ranked_nics.is_empty() {
        warnings.push("No physical private LAN or Direct Ethernet NIC detected (loopback solo only).".to_string());
    }
    warnings.extend(firewall.warnings.clone());
    for p in &ports {
        if !p.available {
            warnings.push(format!("Fixed TCP port :{} is currently in use.", p.port));
        }
    }

    let ok = !hardware.devices.is_empty() && (docker.recommended_mode.is_docker() || native_py.is_some() || tc_dir.is_some());
    ContainerTrainDoctorReport {
        ok,
        checked_at_utc: Utc::now().to_rfc3339(),
        hardware,
        docker,
        ranked_nics,
        recommended_advertise_ip,
        firewall,
        ports,
        training_cluster_dir: tc_dir.map(|p| p.to_string_lossy().into_owned()),
        native_python_exe: native_py.map(|p| p.to_string_lossy().into_owned()),
        supported_trainer_backends: VALID_TRAINER_BACKENDS.iter().map(|s| s.to_string()).collect(),
        warnings,
    }
}

// ============================================================================
// Coordinated Multi-PC Pre-Flight Inference Drain & RAII Restore
// ============================================================================

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WorkerDrainTarget {
    pub node_id: String,
    pub peer_ip: String,
    pub port: u16,
    pub bearer_token: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InferenceDrainResult {
    pub node_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ip: Option<String>,
    pub ok: bool,
    #[serde(default)]
    pub stopped_processes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_free_mb_after: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ClusterDrainReceipt {
    pub coordinator_drain: InferenceDrainResult,
    pub worker_drains: Vec<InferenceDrainResult>,
    pub all_ok: bool,
    pub drained_at_utc: DateTime<Utc>,
}

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub trait InferenceDrainHooks: Send + Sync {
    fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult>;
    fn drain_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult>;
    fn restore_local(&self) -> BoxFuture<'_, Result<(), String>>;
    fn restore_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>>;
}

/// Safe no-op inference drain hooks for offline/unit-test environments that must not touch
/// host processes.
#[derive(Debug, Default)]
pub struct NoopInferenceDrainHooks;

impl InferenceDrainHooks for NoopInferenceDrainHooks {
    fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
        Box::pin(async {
            InferenceDrainResult {
                node_id: "coordinator".to_string(),
                target_ip: Some("127.0.0.1".to_string()),
                ok: true,
                stopped_processes: Vec::new(),
                vram_free_mb_after: None,
                error: None,
            }
        })
    }

    fn drain_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
        Box::pin(async move {
            InferenceDrainResult {
                node_id: target.node_id,
                target_ip: Some(target.peer_ip),
                ok: true,
                stopped_processes: Vec::new(),
                vram_free_mb_after: None,
                error: None,
            }
        })
    }

    fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }

    fn restore_remote_worker(&self, _target: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
        Box::pin(async { Ok(()) })
    }
}

/// Production inference drain hooks that unload Ollama models, stop local `llama-server` /
/// `rpc-server` / `ollama` / `jstack-router` processes, and call `:11438` drain/restore RPCs on
/// every paired remote worker BEFORE container preflight begins.
pub struct LiveInferenceDrainHooks {
    pub coordinator_node_id: String,
    http: reqwest::Client,
    on_local_restore: Option<Arc<dyn Fn() + Send + Sync>>,
}

fn shared_train_control_client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .pool_max_idle_per_host(4)
            .pool_idle_timeout(Duration::from_secs(60))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new())
    })
}

impl LiveInferenceDrainHooks {
    pub fn new(
        coordinator_node_id: impl Into<String>,
        on_local_restore: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Self {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(8))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            coordinator_node_id: coordinator_node_id.into(),
            http,
            on_local_restore,
        }
    }
}

/// Drains local inference daemons (`ollama`, `llama-server`, `rpc-server`, `jstack-router`)
/// and waits briefly for GPU VRAM reclamation.
pub async fn drain_local_inference_processes(node_id: &str) -> InferenceDrainResult {
    // 1. Best-effort graceful Ollama model unload (`keep_alive: 0`) before stopping daemons.
    let client = shared_train_control_client();
    if let Ok(resp) = client
        .get("http://127.0.0.1:11434/api/ps")
        .timeout(Duration::from_secs(2))
        .send()
        .await
    {
        if let Ok(val) = resp.json::<serde_json::Value>().await {
            if let Some(models) = val.get("models").and_then(|m| m.as_array()) {
                for m in models {
                    if let Some(name) = m.get("name").and_then(|n| n.as_str()) {
                        let _ = client
                            .post("http://127.0.0.1:11434/api/generate")
                            .timeout(Duration::from_secs(2))
                            .json(&serde_json::json!({
                                "model": name,
                                "prompt": "",
                                "keep_alive": 0
                            }))
                            .send()
                            .await;
                    }
                }
            }
        }
    }

    // 2. Stop local inference stack (llama-server, rpc-server, ggml-rpc-server, jstack-router, ollama).
    let stop_res = tokio::task::spawn_blocking(crate::engine::stop_engine_stack)
        .await
        .unwrap_or_else(|e| crate::engine::EngineStopResult {
            ok: false,
            stopped_images: Vec::new(),
            warnings: vec![format!("drain join error: {e}")],
        });

    // 3. Give GPU driver up to 1.5s to reclaim freed VRAM pages before preflight probes memory.
    tokio::time::sleep(Duration::from_millis(400)).await;
    let vram_free_mb_after = tokio::task::spawn_blocking(|| {
        let gpus = profiler::probe_gpus();
        if gpus.is_empty() {
            None
        } else {
            Some(gpus.iter().map(|g| g.vram_free_mb).sum())
        }
    })
    .await
    .ok()
    .flatten();

    InferenceDrainResult {
        node_id: node_id.to_string(),
        target_ip: Some("127.0.0.1".to_string()),
        ok: stop_res.ok,
        stopped_processes: stop_res.stopped_images,
        vram_free_mb_after,
        error: if stop_res.ok {
            None
        } else {
            Some(stop_res.warnings.join("; "))
        },
    }
}

impl InferenceDrainHooks for LiveInferenceDrainHooks {
    fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
        let node_id = self.coordinator_node_id.clone();
        Box::pin(async move { drain_local_inference_processes(&node_id).await })
    }

    fn drain_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
        let http = self.http.clone();
        Box::pin(async move {
            let drain_url = format!(
                "http://{}:{}/oflo/cluster/worker/drain-inference",
                target.peer_ip.trim(),
                target.port
            );
            let mut req = http
                .post(&drain_url)
                .json(&serde_json::json!({ "reason": "container_train_preflight" }));
            if !target.bearer_token.trim().is_empty() {
                req = req.header("Authorization", format!("Bearer {}", target.bearer_token.trim()));
            }
            match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    let body = resp.json::<serde_json::Value>().await.unwrap_or_default();
                    let stopped = body
                        .get("stoppedProcesses")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();
                    let vram_free = body.get("vramFreeMb").and_then(|v| v.as_u64());
                    InferenceDrainResult {
                        node_id: target.node_id,
                        target_ip: Some(target.peer_ip),
                        ok: true,
                        stopped_processes: stopped,
                        vram_free_mb_after: vram_free,
                        error: None,
                    }
                }
                Ok(resp) => {
                    let code = resp.status();
                    let text = resp.text().await.unwrap_or_default();
                    InferenceDrainResult {
                        node_id: target.node_id,
                        target_ip: Some(target.peer_ip),
                        ok: false,
                        stopped_processes: Vec::new(),
                        vram_free_mb_after: None,
                        error: Some(format!(
                            "Remote worker drain RPC {drain_url} failed (HTTP {code}): {text}"
                        )),
                    }
                }
                Err(e) => InferenceDrainResult {
                    node_id: target.node_id,
                    target_ip: Some(target.peer_ip),
                    ok: false,
                    stopped_processes: Vec::new(),
                    vram_free_mb_after: None,
                    error: Some(format!("Remote worker drain RPC {drain_url} unreachable: {e}")),
                },
            }
        })
    }

    fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
        let cb = self.on_local_restore.clone();
        Box::pin(async move {
            if let Some(f) = cb {
                f();
            }
            Ok(())
        })
    }

    fn restore_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
        let http = self.http.clone();
        Box::pin(async move {
            let restore_url = format!(
                "http://{}:{}/oflo/cluster/worker/restore-inference",
                target.peer_ip.trim(),
                target.port
            );
            let mut req = http
                .post(&restore_url)
                .json(&serde_json::json!({ "reason": "container_train_stopped" }));
            if !target.bearer_token.trim().is_empty() {
                req = req.header("Authorization", format!("Bearer {}", target.bearer_token.trim()));
            }
            match req.send().await {
                Ok(resp) if resp.status().is_success() => Ok(()),
                Ok(resp) => Err(format!(
                    "Remote restore {restore_url} returned HTTP {}",
                    resp.status()
                )),
                Err(e) => Err(format!("Remote restore {restore_url} failed: {e}")),
            }
        })
    }
}

/// RAII guard guaranteeing that drained inference across the Coordinator AND every drained Worker
/// is always restored — either explicitly via `restore_now().await` or automatically on `Drop`
/// (even across panics, early errors, or task cancellations).
pub struct InferenceDrainGuard {
    hooks: Arc<dyn InferenceDrainHooks>,
    drained_workers: Vec<WorkerDrainTarget>,
    restored: AtomicBool,
}

impl InferenceDrainGuard {
    pub fn new(
        hooks: Arc<dyn InferenceDrainHooks>,
        drained_workers: Vec<WorkerDrainTarget>,
    ) -> Self {
        Self {
            hooks,
            drained_workers,
            restored: AtomicBool::new(false),
        }
    }

    pub fn is_restored(&self) -> bool {
        self.restored.load(Ordering::SeqCst)
    }

    /// Idempotently restores inference on Coordinator + all drained workers.
    pub async fn restore_now(&self) -> Vec<String> {
        if self.restored.swap(true, Ordering::SeqCst) {
            return Vec::new();
        }
        let mut errs = Vec::new();
        if let Err(e) = self.hooks.restore_local().await {
            errs.push(format!("coordinator restore: {e}"));
        }
        for target in &self.drained_workers {
            if let Err(e) = self.hooks.restore_remote_worker(target.clone()).await {
                errs.push(format!("worker {} restore: {e}", target.node_id));
            }
        }
        errs
    }
}

impl Drop for InferenceDrainGuard {
    fn drop(&mut self) {
        if self.restored.swap(true, Ordering::SeqCst) {
            return;
        }
        let hooks = Arc::clone(&self.hooks);
        let workers = self.drained_workers.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = hooks.restore_local().await;
                for w in workers {
                    let _ = hooks.restore_remote_worker(w).await;
                }
            });
        }
    }
}

/// Executes coordinated multi-PC inference drain on Coordinator AND every paired Worker
/// concurrently BEFORE container launch. Returns `(ClusterDrainReceipt, InferenceDrainGuard)`
/// so even if a subsequent preflight or launch step fails, dropping the guard automatically
/// restores inference on all nodes that were drained!
pub async fn drain_cluster_inference_before_launch(
    hooks: Arc<dyn InferenceDrainHooks>,
    workers: Vec<WorkerDrainTarget>,
) -> (ClusterDrainReceipt, InferenceDrainGuard) {
    let coord_fut = hooks.drain_local();
    let mut worker_futs = Vec::with_capacity(workers.len());
    for w in &workers {
        worker_futs.push(hooks.drain_remote_worker(w.clone()));
    }

    let coordinator_drain = coord_fut.await;
    let mut worker_drains = Vec::with_capacity(worker_futs.len());
    for fut in worker_futs {
        worker_drains.push(fut.await);
    }

    let drained_targets: Vec<WorkerDrainTarget> = workers
        .into_iter()
        .filter(|w| {
            worker_drains
                .iter()
                .any(|r| r.node_id == w.node_id && r.ok)
        })
        .collect();

    let all_ok = coordinator_drain.ok && worker_drains.iter().all(|r| r.ok);
    let receipt = ClusterDrainReceipt {
        coordinator_drain,
        worker_drains,
        all_ok,
        drained_at_utc: Utc::now(),
    };
    let guard = InferenceDrainGuard::new(hooks, drained_targets);
    (receipt, guard)
}

// ============================================================================
// Fixed-Port NAT-Safe Container Launch Spec, Token Env-File & Run-Lock
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContainerLaunchRole {
    Coordinator,
    Worker,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContainerRunLock {
    pub pid: u32,
    pub run_id: String,
    pub started_utc: String,
    pub mode: String,
}

fn default_steps_per_round_ct() -> u32 {
    20
}

fn default_max_consecutive_restarts_ct() -> u32 {
    5
}

fn default_restart_backoff_base_ms_ct() -> u64 {
    2000
}

fn default_restart_backoff_max_ms_ct() -> u64 {
    30000
}

fn default_rollback_eval_tolerance_ct() -> f64 {
    0.05
}

fn default_eval_every_rounds_ct() -> u32 {
    1
}

/// Continuous background training loop & self-healing recovery configuration with
/// backward-compatible serde defaults (`continuous = true` for background `Oflo` runs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContainerTrainLaunchConfig {
    #[serde(default = "default_true_ct")]
    pub continuous: bool,
    #[serde(default = "default_steps_per_round_ct")]
    pub steps_per_round: u32,
    #[serde(default)]
    pub max_rounds: u32,
    #[serde(default = "default_max_consecutive_restarts_ct")]
    pub max_consecutive_restarts: u32,
    #[serde(default = "default_restart_backoff_base_ms_ct")]
    pub restart_backoff_base_ms: u64,
    #[serde(default = "default_restart_backoff_max_ms_ct")]
    pub restart_backoff_max_ms: u64,
    #[serde(default = "default_rollback_eval_tolerance_ct")]
    pub rollback_eval_tolerance: f64,
    #[serde(default = "default_eval_every_rounds_ct")]
    pub eval_every_rounds: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_file: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_file: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule_start: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule_end: Option<String>,
    #[serde(default, flatten)]
    pub strata: crate::strata::StrataTrainingPolicy,
}

impl Default for ContainerTrainLaunchConfig {
    fn default() -> Self {
        Self {
            continuous: true,
            steps_per_round: default_steps_per_round_ct(),
            max_rounds: 0,
            max_consecutive_restarts: default_max_consecutive_restarts_ct(),
            restart_backoff_base_ms: default_restart_backoff_base_ms_ct(),
            restart_backoff_max_ms: default_restart_backoff_max_ms_ct(),
            rollback_eval_tolerance: default_rollback_eval_tolerance_ct(),
            eval_every_rounds: default_eval_every_rounds_ct(),
            resume_path: None,
            pause_file: None,
            stop_file: None,
            schedule_start: None,
            schedule_end: None,
            strata: crate::strata::StrataTrainingPolicy::default(),
        }
    }
}

impl ContainerTrainLaunchConfig {
    /// Returns a finite single-shot configuration (`continuous = false`) for explicit `--steps N` runs.
    pub fn finite() -> Self {
        Self {
            continuous: false,
            ..Self::default()
        }
    }
}

/// Computes bounded exponential crash-restart backoff in milliseconds.
/// With default `base_ms=2000, max_ms=30000`, attempts 1..=5 yield:
/// `2000 -> 4000 -> 8000 -> 16000 -> 30000`.
pub fn compute_restart_backoff_ms(attempt_1_indexed: u32, base_ms: u64, max_ms: u64) -> u64 {
    let effective_base = base_ms.max(1);
    let effective_max = max_ms.max(effective_base);
    let exp = attempt_1_indexed.saturating_sub(1).min(30);
    let mult = 1u64.checked_shl(exp).unwrap_or(u64::MAX);
    effective_base.saturating_mul(mult).min(effective_max)
}

/// Resolves the canonical `--resume` path targeting the last atomic committed checkpoint
/// (`<output_dir>/checkpoints/latest`), honoring any explicit override.
pub fn resolve_resume_checkpoint_path(output_dir: &Path, explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        if !p.as_os_str().is_empty() {
            return p.to_path_buf();
        }
    }
    output_dir.join("checkpoints").join("latest")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContainerLaunchRequest {
    pub run_id: String,
    pub role: ContainerLaunchRole,
    pub node_id: String,
    pub model_id: String,
    pub workload: String,
    pub trainer_backend: String,
    pub parallelism_mode: String,
    pub expected_nodes: u32,
    pub require_cluster: bool,
    pub allow_degraded: bool,
    pub advertise_ip: String,
    pub coordinator_endpoint: Option<String>,
    pub control_port: u16,
    pub tensor_port: u16,
    pub telemetry_port: u16,
    pub host_pid: u32,
    pub token_env_file: PathBuf,
    pub oflo_state_dir: PathBuf,
    pub hf_cache_dir: PathBuf,
    pub output_dir: PathBuf,
    pub dataset_path: Option<PathBuf>,
    pub reward_plugin: Option<String>,
    pub steps: Option<u32>,
    pub max_seq_len: Option<u32>,
    pub diloco_sync_steps: Option<u32>,
    pub hardware_backend: HardwareBackend,
    pub runtime_mode: ContainerRuntimeMode,
    pub image_tag: String,
    pub training_cluster_src_dir: Option<PathBuf>,
    pub native_python_exe: Option<PathBuf>,
    #[serde(default, flatten)]
    pub loop_config: ContainerTrainLaunchConfig,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ContainerLaunchSpec {
    pub program: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub container_name: Option<String>,
    pub published_ports: Vec<u16>,
    pub token_env_file: PathBuf,
    pub runtime_mode: ContainerRuntimeMode,
    pub hardware_backend: HardwareBackend,
    pub working_dir: Option<PathBuf>,
}

pub fn generate_cluster_token_hex() -> String {
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    hex::encode(bytes)
}

/// Writes `OFLO_CLUSTER_TOKEN=<token>` to a dedicated env-file with owner-only permissions
/// so the cluster secret is NEVER exposed on container or Python CLI argv.
pub fn write_private_token_env_file(path: &Path, token: &str) -> std::io::Result<()> {
    let clean = token.trim();
    if clean.len() < 16 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Cluster token must be at least 16 characters",
        ));
    }
    write_atomic(path, &format!("OFLO_CLUSTER_TOKEN={clean}\n"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

pub fn write_run_lock_atomic(state_dir: &Path, lock: &ContainerRunLock) -> std::io::Result<PathBuf> {
    let lock_path = state_dir.join("run-lock.json");
    let json = serde_json::to_string_pretty(lock)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    write_atomic(&lock_path, &(json + "\n"))?;
    Ok(lock_path)
}

pub fn remove_run_lock(state_dir: &Path) {
    let _ = fs::remove_file(state_dir.join("run-lock.json"));
}

pub fn resolve_training_cluster_dir(repo_root: Option<&Path>) -> Option<PathBuf> {
    let has_pkg = |p: &Path| p.join("src").join("oflo_train").is_dir();
    if let Ok(env_dir) = std::env::var("OFLO_TRAINING_CLUSTER_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if has_pkg(&p) {
            return Some(p);
        }
    }
    if let Some(root) = repo_root {
        for cand in [
            root.join("training-cluster"),
            root.join("dist").join("training-cluster"),
        ] {
            if has_pkg(&cand) {
                return Some(cand);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..8 {
            if let Some(dir) = cur {
                for cand in [
                    dir.join("training-cluster"),
                    dir.join("dist").join("training-cluster"),
                ] {
                    if has_pkg(&cand) {
                        return Some(cand);
                    }
                }
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let hp = PathBuf::from(home);
        for cand in [
            hp.join("local-aide").join("training-cluster"),
            hp.join("Offload").join("training-cluster"),
            hp.join("Offload").join("dist").join("training-cluster"),
        ] {
            if has_pkg(&cand) {
                return Some(cand);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join("training-cluster");
        if has_pkg(&cand) {
            return Some(cand);
        }
    }
    None
}

fn python_venv_has_torch(python_exe: &Path) -> bool {
    let Some(venv_root) = python_exe.parent().and_then(|p| p.parent()) else {
        return false;
    };
    if venv_root.join("Lib").join("site-packages").join("torch").exists() {
        return true;
    }
    if let Ok(entries) = fs::read_dir(venv_root.join("lib")) {
        for entry in entries.flatten() {
            if entry.path().join("site-packages").join("torch").exists() {
                return true;
            }
        }
    }
    false
}

pub fn resolve_native_python_exe(repo_root: Option<&Path>) -> Option<PathBuf> {
    for env_key in ["OFLO_TRAIN_PYTHON", "OFLO_TRAINING_PYTHON"] {
        if let Ok(env_py) = std::env::var(env_key) {
            let trimmed = env_py.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    let rel_venv = if cfg!(windows) {
        Path::new(".venv").join("Scripts").join("python.exe")
    } else {
        Path::new(".venv").join("bin").join("python")
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    let mut push_base = |base: PathBuf| {
        let cand = base.join(&rel_venv);
        if !candidates.contains(&cand) {
            candidates.push(cand);
        }
    };

    if let Some(root) = repo_root {
        push_base(root.join("training-cluster"));
        push_base(root.join("local-aide").join("training-staging"));
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..8 {
            if let Some(dir) = cur {
                push_base(dir.join("training-cluster"));
                push_base(dir.join("local-aide").join("training-staging"));
                cur = dir.parent();
            } else {
                break;
            }
        }
    }
    if let Ok(td) = std::env::var("OFLO_TRAINING_DIR") {
        let trimmed = td.trim();
        if !trimmed.is_empty() {
            push_base(PathBuf::from(trimmed));
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let hp = PathBuf::from(home);
        push_base(hp.join("oflo").join("training"));
        push_base(hp.join("local-aide").join("training"));
        push_base(hp.join("local-aide").join("training-staging"));
        push_base(hp.join("Offload").join("training-cluster"));
        push_base(hp.join("Offload").join("local-aide").join("training-staging"));
    }
    #[cfg(windows)]
    {
        push_base(PathBuf::from(r"C:\OfloClusterWorker"));
        push_base(PathBuf::from(r"C:\OfloClusterWorker\training"));
        for letter in b'A'..=b'Z' {
            let root = format!("{}:\\", letter as char);
            let qlora = PathBuf::from(&root).join("qwen4-lora");
            if qlora.join(&rel_venv).is_file() {
                push_base(qlora);
            }
        }
    }

    // Prefer an existing venv that already contains PyTorch so we never shadow a GPU venv
    // with a bare system Python interpreter lacking torch/transformers.
    for cand in &candidates {
        if cand.is_file() && python_venv_has_torch(cand) {
            return Some(cand.clone());
        }
    }
    for cand in &candidates {
        if cand.is_file() {
            return Some(cand.clone());
        }
    }

    let bin = if cfg!(windows) { "python.exe" } else { "python3" };
    if run_command_capture_bounded(bin, &["--version"], 1500).is_some_and(|(ok, _)| ok) {
        return Some(PathBuf::from(bin));
    }
    None
}

/// Resolves the effective HuggingFace cache directory without hiding a user's existing
/// `~/.cache/huggingface` models behind an empty workspace `hf-cache` folder.
pub fn resolve_effective_hf_cache_dir(fallback_dir: &Path) -> PathBuf {
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        let trimmed = hf_home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let has_cached_models = |dir: &Path| -> bool {
        let hub = dir.join("hub");
        fs::read_dir(hub)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("models--"))
            })
    };
    if has_cached_models(fallback_dir) {
        return fallback_dir.to_path_buf();
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let std_hf = PathBuf::from(home).join(".cache").join("huggingface");
        if std_hf.join("hub").is_dir() {
            return std_hf;
        }
    }
    fallback_dir.to_path_buf()
}

fn sanitize_container_suffix(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(24)
        .collect();
    if cleaned.is_empty() {
        "run".to_string()
    } else {
        cleaned.to_ascii_lowercase()
    }
}

/// Builds a deterministic fixed-port NAT-safe Docker or native fallback launch specification.
///
/// Key security & networking invariants enforced structurally:
/// - Cluster auth token is ONLY passed via `--env-file` (Docker) or `--token-file` (Native); NEVER raw on argv.
/// - Fixed ports only (`29500`, `29510`, `29520`): zero ephemeral port ranges.
/// - Worker containers publish ZERO inbound ports for `N == 2` and all `weighted_diloco` clusters
///   (outbound-only TCP to Coordinator); `-p 29510:29510` is published only for `N >= 3` pipeline topologies.
/// - Passes `--host-pid <pid>` so `training-status.json` / `run-lock.json` report a real host PID.
pub fn build_container_launch_spec(req: &ContainerLaunchRequest) -> ContainerLaunchSpec {
    let workload = normalize_workload(&req.workload);
    let trainer_backend = normalize_trainer_backend(&req.trainer_backend);
    let parallelism = normalize_container_parallelism(&req.parallelism_mode);
    let control_port = if req.control_port == 0 { DEFAULT_CONTROL_PORT } else { req.control_port };
    let tensor_port = if req.tensor_port == 0 { DEFAULT_TENSOR_PORT } else { req.tensor_port };
    let telemetry_port = if req.telemetry_port == 0 { DEFAULT_TELEMETRY_PORT } else { req.telemetry_port };
    let expected_nodes = req.expected_nodes.max(1);

    let worker_needs_inbound_tensor = req.role == ContainerLaunchRole::Worker
        && expected_nodes >= 3
        && parallelism != "weighted_diloco"
        && parallelism != "solo";

    let mut env = BTreeMap::new();

    if req.runtime_mode.is_docker() {
        let role_tag = match req.role {
            ContainerLaunchRole::Coordinator => "coord",
            ContainerLaunchRole::Worker => "worker",
        };
        let container_name = format!(
            "oflo-train-{}-{}",
            role_tag,
            sanitize_container_suffix(&req.run_id)
        );
        let mut args: Vec<String> = vec![
            "run".to_string(),
            "--rm".to_string(),
            "--init".to_string(),
            "--ipc=host".to_string(),
            "--name".to_string(),
            container_name.clone(),
        ];

        // GPU passthrough flags matched to detected hardware backend
        args.extend(req.hardware_backend.docker_gpu_flags());

        // Networking: Linux `--network host` or fixed NAT port publishing
        let mut published_ports = Vec::new();
        if req.runtime_mode == ContainerRuntimeMode::DockerHost {
            args.push("--network".to_string());
            args.push("host".to_string());
        } else {
            match req.role {
                ContainerLaunchRole::Coordinator => {
                    for p in [control_port, tensor_port, telemetry_port] {
                        args.push("-p".to_string());
                        args.push(format!("{p}:{p}"));
                        published_ports.push(p);
                    }
                }
                ContainerLaunchRole::Worker => {
                    if worker_needs_inbound_tensor {
                        args.push("-p".to_string());
                        args.push(format!("{tensor_port}:{tensor_port}"));
                        published_ports.push(tensor_port);
                    }
                }
            }
        }

        // Token passed ONLY via private env-file (never raw secret in argv!)
        args.push("--env-file".to_string());
        args.push(req.token_env_file.to_string_lossy().into_owned());
        args.push("-e".to_string());
        args.push("HF_HOME=/cache/hf".to_string());
        args.push("-e".to_string());
        args.push("PYTHONUNBUFFERED=1".to_string());
        args.push("-e".to_string());
        args.push("GGML_CUDA_ENABLE_UNIFIED_MEMORY=0".to_string());
        args.push("-e".to_string());
        args.push(format!(
            "PYTORCH_CUDA_ALLOC_CONF={}",
            crate::strata::os_safe_pytorch_cuda_alloc_conf(true)
        ));

        // Standard volume mounts
        args.push("-v".to_string());
        args.push(format!("{}:/cache/hf", req.hf_cache_dir.to_string_lossy()));
        args.push("-v".to_string());
        args.push(format!("{}:/oflo/state", req.oflo_state_dir.to_string_lossy()));
        args.push("-v".to_string());
        args.push(format!("{}:/oflo/output", req.output_dir.to_string_lossy()));
        let strata_nvme_host = req.loop_config.strata.strata_nvme_cache_dir.trim();
        let container_strata_nvme = if !strata_nvme_host.is_empty() {
            args.push("-v".to_string());
            args.push(format!("{strata_nvme_host}:/cache/strata"));
            Some("/cache/strata".to_string())
        } else {
            None
        };
        let container_dataset = req.dataset_path.as_ref().map(|ds| {
            args.push("-v".to_string());
            args.push(format!("{}:/oflo/dataset:ro", ds.to_string_lossy()));
            "/oflo/dataset".to_string()
        });

        let image = if req.image_tag.trim().is_empty() {
            req.hardware_backend.docker_image_tag().to_string()
        } else {
            req.image_tag.trim().to_string()
        };
        args.push(image);

        // `oflo-train` subcommand args inside container
        let container_resume = map_path_to_container_mount(
            req.loop_config.resume_path.as_deref(),
            &req.output_dir,
            "/oflo/output",
            "/oflo/output/checkpoints/latest",
        );
        let container_pause = map_path_to_container_mount(
            req.loop_config.pause_file.as_deref(),
            &req.oflo_state_dir,
            "/oflo/state",
            "/oflo/state/pause-for-query.json",
        );
        let container_stop = map_path_to_container_mount(
            req.loop_config.stop_file.as_deref(),
            &req.oflo_state_dir,
            "/oflo/state",
            "/oflo/state/stop-requested.flag",
        );
        append_oflo_train_cli_args(
            &mut args,
            req,
            &workload,
            &trainer_backend,
            &parallelism,
            control_port,
            tensor_port,
            telemetry_port,
            expected_nodes,
            "/oflo/state",
            "/oflo/state/training-inbox.jsonl",
            "/oflo/output",
            container_dataset.as_deref(),
            None, // Docker already injects OFLO_CLUSTER_TOKEN via --env-file
            &container_resume,
            &container_pause,
            &container_stop,
            container_strata_nvme.as_deref(),
        );

        ContainerLaunchSpec {
            program: "docker".to_string(),
            args,
            env,
            container_name: Some(container_name),
            published_ports,
            token_env_file: req.token_env_file.clone(),
            runtime_mode: req.runtime_mode,
            hardware_backend: req.hardware_backend,
            working_dir: None,
        }
    } else {
        // Native Python fallback (`python -m oflo_train.cli ...`) for macOS MPS & non-Docker hosts
        let program = req
            .native_python_exe
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| {
                if cfg!(windows) {
                    "python.exe".to_string()
                } else {
                    "python3".to_string()
                }
            });
        env.insert("PYTHONUNBUFFERED".to_string(), "1".to_string());
        env.insert("GGML_CUDA_ENABLE_UNIFIED_MEMORY".to_string(), "0".to_string());
        env.insert(
            "PYTORCH_CUDA_ALLOC_CONF".to_string(),
            crate::strata::os_safe_pytorch_cuda_alloc_conf(false).to_string(),
        );
        env.insert(
            "HF_HOME".to_string(),
            req.hf_cache_dir.to_string_lossy().into_owned(),
        );
        if let Some(ref src_dir) = req.training_cluster_src_dir {
            let src_path = src_dir.join("src");
            let pp = if src_path.is_dir() {
                src_path
            } else {
                src_dir.clone()
            };
            env.insert("PYTHONPATH".to_string(), pp.to_string_lossy().into_owned());
        }

        let mut args = vec!["-m".to_string(), "oflo_train.cli".to_string()];
        let state_str = req.oflo_state_dir.to_string_lossy().into_owned();
        let inbox_str = req
            .oflo_state_dir
            .join("training-inbox.jsonl")
            .to_string_lossy()
            .into_owned();
        let output_str = req.output_dir.to_string_lossy().into_owned();
        let dataset_str = req
            .dataset_path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());

        let native_resume = resolve_resume_checkpoint_path(
            &req.output_dir,
            req.loop_config.resume_path.as_deref(),
        )
        .to_string_lossy()
        .into_owned();
        let native_pause = req
            .loop_config
            .pause_file
            .clone()
            .unwrap_or_else(|| req.oflo_state_dir.join("pause-for-query.json"))
            .to_string_lossy()
            .into_owned();
        let native_stop = req
            .loop_config
            .stop_file
            .clone()
            .unwrap_or_else(|| req.oflo_state_dir.join("stop-requested.flag"))
            .to_string_lossy()
            .into_owned();

        append_oflo_train_cli_args(
            &mut args,
            req,
            &workload,
            &trainer_backend,
            &parallelism,
            control_port,
            tensor_port,
            telemetry_port,
            expected_nodes,
            &state_str,
            &inbox_str,
            &output_str,
            dataset_str.as_deref(),
            Some(&req.token_env_file),
            &native_resume,
            &native_pause,
            &native_stop,
            if req.loop_config.strata.strata_nvme_cache_dir.trim().is_empty() {
                None
            } else {
                Some(req.loop_config.strata.strata_nvme_cache_dir.trim())
            },
        );

        let published_ports = match req.role {
            ContainerLaunchRole::Coordinator => vec![control_port, tensor_port, telemetry_port],
            ContainerLaunchRole::Worker if worker_needs_inbound_tensor => vec![tensor_port],
            ContainerLaunchRole::Worker => Vec::new(),
        };

        ContainerLaunchSpec {
            program,
            args,
            env,
            container_name: None,
            published_ports,
            token_env_file: req.token_env_file.clone(),
            runtime_mode: ContainerRuntimeMode::Native,
            hardware_backend: req.hardware_backend,
            working_dir: req.training_cluster_src_dir.clone(),
        }
    }
}

fn map_path_to_container_mount(
    explicit: Option<&Path>,
    host_mount_root: &Path,
    container_mount_root: &str,
    default_container_path: &str,
) -> String {
    let Some(p) = explicit else {
        return default_container_path.to_string();
    };
    if p.as_os_str().is_empty() {
        return default_container_path.to_string();
    }
    let raw = p.to_string_lossy();
    if raw.starts_with("/oflo/") || raw.starts_with("/cache/") {
        return raw.into_owned();
    }
    if let Ok(rel) = p.strip_prefix(host_mount_root) {
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        let clean = rel_str.trim_start_matches('/');
        if !clean.is_empty() {
            return format!("{}/{clean}", container_mount_root.trim_end_matches('/'));
        }
    }
    default_container_path.to_string()
}

fn append_continuous_loop_cli_args(
    args: &mut Vec<String>,
    loop_cfg: &ContainerTrainLaunchConfig,
    resume_path: &str,
    pause_file: &str,
    stop_file: &str,
) {
    if loop_cfg.continuous {
        args.push("--continuous".to_string());
        args.push("--steps-per-round".to_string());
        args.push(loop_cfg.steps_per_round.max(1).to_string());
        args.push("--max-rounds".to_string());
        args.push(loop_cfg.max_rounds.to_string());
        args.push("--eval-every-rounds".to_string());
        args.push(loop_cfg.eval_every_rounds.max(1).to_string());
        args.push("--max-consecutive-failures".to_string());
        args.push(loop_cfg.max_consecutive_restarts.max(1).to_string());
        let tol = if loop_cfg.rollback_eval_tolerance.is_finite()
            && loop_cfg.rollback_eval_tolerance >= 0.0
        {
            loop_cfg.rollback_eval_tolerance
        } else {
            default_rollback_eval_tolerance_ct()
        };
        args.push("--rollback-eval-tolerance".to_string());
        args.push(tol.to_string());
        let base_sec = (loop_cfg.restart_backoff_base_ms.max(50) as f64) / 1000.0;
        let max_sec = (loop_cfg
            .restart_backoff_max_ms
            .max(loop_cfg.restart_backoff_base_ms.max(50)) as f64)
            / 1000.0;
        args.push("--retry-base-sec".to_string());
        args.push(base_sec.to_string());
        args.push("--retry-max-sec".to_string());
        args.push(max_sec.to_string());
        args.push("--resume".to_string());
        args.push(resume_path.to_string());
        args.push("--pause-file".to_string());
        args.push(pause_file.to_string());
        args.push("--stop-file".to_string());
        args.push(stop_file.to_string());
        if let (Some(ref start), Some(ref end)) =
            (&loop_cfg.schedule_start, &loop_cfg.schedule_end)
        {
            if !start.trim().is_empty() && !end.trim().is_empty() {
                args.push("--schedule-start".to_string());
                args.push(start.trim().to_string());
                args.push("--schedule-end".to_string());
                args.push(end.trim().to_string());
            }
        }
    } else {
        if loop_cfg
            .resume_path
            .as_ref()
            .is_some_and(|p| !p.as_os_str().is_empty())
        {
            args.push("--resume".to_string());
            args.push(resume_path.to_string());
        }
        if loop_cfg
            .pause_file
            .as_ref()
            .is_some_and(|p| !p.as_os_str().is_empty())
        {
            args.push("--pause-file".to_string());
            args.push(pause_file.to_string());
        }
        if loop_cfg
            .stop_file
            .as_ref()
            .is_some_and(|p| !p.as_os_str().is_empty())
        {
            args.push("--stop-file".to_string());
            args.push(stop_file.to_string());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_oflo_train_cli_args(
    args: &mut Vec<String>,
    req: &ContainerLaunchRequest,
    workload: &str,
    trainer_backend: &str,
    parallelism: &str,
    control_port: u16,
    tensor_port: u16,
    telemetry_port: u16,
    expected_nodes: u32,
    state_dir: &str,
    inbox_path: &str,
    output_dir: &str,
    dataset_path: Option<&str>,
    token_file_arg: Option<&Path>,
    resume_path: &str,
    pause_file: &str,
    stop_file: &str,
    strata_nvme_dir_arg: Option<&str>,
) {
    let append_strata_args = |a: &mut Vec<String>, is_coord: bool| {
        let st = &req.loop_config.strata;
        let mode = if st.strata_offload.eq_ignore_ascii_case("off") {
            "off"
        } else {
            "auto"
        };
        a.push("--strata-offload".to_string());
        a.push(mode.to_string());
        if st.strata_vram_cache_mb > 0 {
            a.push("--strata-vram-cache-mb".to_string());
            a.push(st.strata_vram_cache_mb.to_string());
        }
        if st.strata_ram_cache_mb > 0 {
            a.push("--strata-ram-cache-mb".to_string());
            a.push(st.strata_ram_cache_mb.to_string());
        }
        if let Some(dir) = strata_nvme_dir_arg {
            if !dir.trim().is_empty() {
                a.push("--strata-nvme-cache-dir".to_string());
                a.push(dir.trim().to_string());
            }
        }
        if st.strata_nvme_cache_cap_gb > 0 {
            a.push("--strata-nvme-cache-cap-gb".to_string());
            a.push(st.strata_nvme_cache_cap_gb.to_string());
        }
        if st.routed_expert_lora {
            a.push("--routed-expert-lora".to_string());
        }
        if is_coord {
            if !st.auto_export_gguf_lora {
                a.push("--no-auto-export-gguf-lora".to_string());
            }
            if !st.hot_reload_strata_inference {
                a.push("--no-hot-reload-strata-inference".to_string());
            }
        }
    };
    match req.role {
        ContainerLaunchRole::Coordinator => {
            args.push("up".to_string());
            args.push("--model".to_string());
            args.push(req.model_id.clone());
            args.push("--workload".to_string());
            args.push(workload.to_string());
            args.push("--trainer-backend".to_string());
            args.push(trainer_backend.to_string());
            args.push("--parallelism".to_string());
            args.push(parallelism.to_string());
            args.push("--expected-nodes".to_string());
            args.push(expected_nodes.to_string());
            args.push("--bind-host".to_string());
            args.push("0.0.0.0".to_string());
            if !req.advertise_ip.trim().is_empty() {
                args.push("--advertise-ip".to_string());
                args.push(req.advertise_ip.trim().to_string());
            }
            args.push("--control-port".to_string());
            args.push(control_port.to_string());
            args.push("--tensor-port".to_string());
            args.push(tensor_port.to_string());
            args.push("--telemetry-port".to_string());
            args.push(telemetry_port.to_string());
            args.push("--host-pid".to_string());
            args.push(req.host_pid.to_string());
            args.push("--oflo-state-dir".to_string());
            args.push(state_dir.to_string());
            args.push("--oflo-inbox".to_string());
            args.push(inbox_path.to_string());
            args.push("--output-dir".to_string());
            args.push(output_dir.to_string());
            if !req.require_cluster && req.allow_degraded {
                args.push("--allow-degraded".to_string());
            }
            if let Some(ds) = dataset_path {
                args.push("--dataset".to_string());
                args.push(ds.to_string());
            }
            if !req.loop_config.continuous {
                if let Some(steps) = req.steps.filter(|&s| s > 0) {
                    args.push("--steps".to_string());
                    args.push(steps.to_string());
                }
            }
            if let Some(msl) = req.max_seq_len.filter(|&s| s > 0) {
                args.push("--max-seq-len".to_string());
                args.push(msl.to_string());
            }
            if let Some(h) = req.diloco_sync_steps.filter(|&s| s > 0) {
                args.push("--diloco-sync-steps".to_string());
                args.push(h.to_string());
            }
            if let Some(ref rp) = req.reward_plugin {
                if !rp.trim().is_empty() {
                    args.push("--reward-plugin".to_string());
                    args.push(rp.trim().to_string());
                }
            }
            append_continuous_loop_cli_args(
                args,
                &req.loop_config,
                resume_path,
                pause_file,
                stop_file,
            );
            append_strata_args(args, true);
            if let Some(tf) = token_file_arg {
                args.push("--token-file".to_string());
                args.push(tf.to_string_lossy().into_owned());
            }
        }
        ContainerLaunchRole::Worker => {
            args.push("join".to_string());
            let coord = req
                .coordinator_endpoint
                .clone()
                .unwrap_or_else(|| format!("127.0.0.1:{control_port}"));
            args.push("--coordinator".to_string());
            args.push(coord);
            if !req.model_id.trim().is_empty() {
                args.push("--model".to_string());
                args.push(req.model_id.trim().to_string());
            }
            if !req.node_id.trim().is_empty() {
                args.push("--node-id".to_string());
                args.push(req.node_id.trim().to_string());
            }
            if !req.advertise_ip.trim().is_empty() {
                args.push("--advertise-ip".to_string());
                args.push(req.advertise_ip.trim().to_string());
            }
            args.push("--tensor-port".to_string());
            args.push(tensor_port.to_string());
            args.push("--host-pid".to_string());
            args.push(req.host_pid.to_string());
            args.push("--output-dir".to_string());
            args.push(output_dir.to_string());
            append_continuous_loop_cli_args(
                args,
                &req.loop_config,
                resume_path,
                pause_file,
                stop_file,
            );
            append_strata_args(args, false);
            if let Some(tf) = token_file_arg {
                args.push("--token-file".to_string());
                args.push(tf.to_string_lossy().into_owned());
            }
        }
    }
}

/// Spawns a `ContainerLaunchSpec` inside a `ZeroZombieChildGuard`, redirecting stdout+stderr
/// to `log_file` so crashes bubble full stderr context into `clusterError` / `clusterErrors`.
pub fn spawn_launch_spec(
    spec: &ContainerLaunchSpec,
    log_file: &Path,
) -> Result<ZeroZombieChildGuard, String> {
    if let Some(parent) = log_file.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let out_file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(log_file)
        .map_err(|e| format!("Failed opening container log '{}': {e}", log_file.display()))?;
    let err_file = out_file
        .try_clone()
        .map_err(|e| format!("Failed cloning container log handle: {e}"))?;

    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));
    for (k, v) in &spec.env {
        cmd.env(k, v);
    }
    if let Some(ref wd) = spec.working_dir {
        if wd.is_dir() {
            cmd.current_dir(wd);
        }
    }
    hide_window_if_windows(&mut cmd);
    ZeroZombieChildGuard::spawn(cmd)
        .map_err(|e| format!("Failed launching '{}' ({:?}): {e}", spec.program, spec.runtime_mode))
}

/// Best-effort `docker rm -f <container_name>` used on stop/cleanup.
pub fn force_remove_docker_container(container_name: &str) {
    if container_name.trim().is_empty() {
        return;
    }
    let _ = run_command_capture_bounded("docker", &["rm", "-f", container_name.trim()], 3000);
}

// ============================================================================
// Rust Concurrency State Machine (`ContainerTrainFsm`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ContainerTrainState {
    #[default]
    Idle,
    Preflight,
    DrainingInference,
    Launching,
    Running,
    Paused,
    Recovering,
    Stopping,
    Completed,
    Failed,
}

impl ContainerTrainState {
    pub fn as_str(self) -> &'static str {
        match self {
            ContainerTrainState::Idle => "idle",
            ContainerTrainState::Preflight => "preflight",
            ContainerTrainState::DrainingInference => "draining_inference",
            ContainerTrainState::Launching => "launching",
            ContainerTrainState::Running => "running",
            ContainerTrainState::Paused => "paused",
            ContainerTrainState::Recovering => "recovering",
            ContainerTrainState::Stopping => "stopping",
            ContainerTrainState::Completed => "completed",
            ContainerTrainState::Failed => "failed",
        }
    }

    pub fn is_active(self) -> bool {
        matches!(
            self,
            ContainerTrainState::Preflight
                | ContainerTrainState::DrainingInference
                | ContainerTrainState::Launching
                | ContainerTrainState::Running
                | ContainerTrainState::Paused
                | ContainerTrainState::Recovering
                | ContainerTrainState::Stopping
        )
    }

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            ContainerTrainState::Idle | ContainerTrainState::Completed | ContainerTrainState::Failed
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FsmTransitionError {
    AlreadyActive {
        current: ContainerTrainState,
        active_run_id: String,
    },
    IllegalTransition {
        from: ContainerTrainState,
        to: ContainerTrainState,
    },
    StaleEpoch {
        expected: u64,
        provided: u64,
    },
}

impl std::fmt::Display for FsmTransitionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FsmTransitionError::AlreadyActive {
                current,
                active_run_id,
            } => write!(
                f,
                "Container training run '{active_run_id}' is already active in state '{}'.",
                current.as_str()
            ),
            FsmTransitionError::IllegalTransition { from, to } => write!(
                f,
                "Illegal container training transition '{}' -> '{}'.",
                from.as_str(),
                to.as_str()
            ),
            FsmTransitionError::StaleEpoch { expected, provided } => write!(
                f,
                "Stale run epoch {provided} (current epoch is {expected})."
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FsmHistoryEntry {
    pub epoch: u64,
    pub from: ContainerTrainState,
    pub to: ContainerTrainState,
    pub reason: String,
    pub at_utc: String,
}

/// Strictly guarded finite state machine enforcing:
/// 1. No double-start races (`begin_run` only succeeds from `Idle | Completed | Failed`).
/// 2. `Launching` is ONLY reachable from `DrainingInference` (so inference MUST be drained first).
/// 3. Monotonic `run_epoch` fencing prevents stale background tasks from mutating newer runs.
#[derive(Debug, Default)]
pub struct ContainerTrainFsm {
    state: ContainerTrainState,
    run_epoch: u64,
    active_run_id: Option<String>,
    cancel_requested: bool,
    last_error: Option<String>,
    history: Vec<FsmHistoryEntry>,
}

impl ContainerTrainFsm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self) -> ContainerTrainState {
        self.state
    }

    pub fn run_epoch(&self) -> u64 {
        self.run_epoch
    }

    pub fn active_run_id(&self) -> Option<&str> {
        self.active_run_id.as_deref()
    }

    pub fn is_cancel_requested(&self) -> bool {
        self.cancel_requested
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn history(&self) -> &[FsmHistoryEntry] {
        &self.history
    }

    pub fn begin_run(&mut self, run_id: impl Into<String>) -> Result<u64, FsmTransitionError> {
        if !self.state.is_terminal() {
            return Err(FsmTransitionError::AlreadyActive {
                current: self.state,
                active_run_id: self.active_run_id.clone().unwrap_or_default(),
            });
        }
        let prev = self.state;
        self.run_epoch = self.run_epoch.saturating_add(1);
        self.active_run_id = Some(run_id.into());
        self.cancel_requested = false;
        self.last_error = None;
        self.state = ContainerTrainState::Preflight;
        self.record_history(prev, ContainerTrainState::Preflight, "begin_run");
        Ok(self.run_epoch)
    }

    pub fn transition(
        &mut self,
        epoch: u64,
        next: ContainerTrainState,
        reason: impl Into<String>,
    ) -> Result<(), FsmTransitionError> {
        if epoch != self.run_epoch {
            return Err(FsmTransitionError::StaleEpoch {
                expected: self.run_epoch,
                provided: epoch,
            });
        }
        let valid = matches!(
            (self.state, next),
            (ContainerTrainState::Preflight, ContainerTrainState::DrainingInference)
                | (ContainerTrainState::Preflight, ContainerTrainState::Stopping)
                | (ContainerTrainState::Preflight, ContainerTrainState::Failed)
                | (ContainerTrainState::DrainingInference, ContainerTrainState::Launching)
                | (ContainerTrainState::DrainingInference, ContainerTrainState::Running)
                | (ContainerTrainState::DrainingInference, ContainerTrainState::Recovering)
                | (ContainerTrainState::DrainingInference, ContainerTrainState::Stopping)
                | (ContainerTrainState::DrainingInference, ContainerTrainState::Failed)
                | (ContainerTrainState::Launching, ContainerTrainState::Running)
                | (ContainerTrainState::Launching, ContainerTrainState::Recovering)
                | (ContainerTrainState::Launching, ContainerTrainState::Stopping)
                | (ContainerTrainState::Launching, ContainerTrainState::Failed)
                | (ContainerTrainState::Running, ContainerTrainState::Paused)
                | (ContainerTrainState::Running, ContainerTrainState::Recovering)
                | (ContainerTrainState::Running, ContainerTrainState::Stopping)
                | (ContainerTrainState::Running, ContainerTrainState::Completed)
                | (ContainerTrainState::Running, ContainerTrainState::Failed)
                | (ContainerTrainState::Paused, ContainerTrainState::DrainingInference)
                | (ContainerTrainState::Paused, ContainerTrainState::Stopping)
                | (ContainerTrainState::Paused, ContainerTrainState::Completed)
                | (ContainerTrainState::Paused, ContainerTrainState::Failed)
                | (ContainerTrainState::Recovering, ContainerTrainState::Paused)
                | (ContainerTrainState::Recovering, ContainerTrainState::DrainingInference)
                | (ContainerTrainState::Recovering, ContainerTrainState::Launching)
                | (ContainerTrainState::Recovering, ContainerTrainState::Stopping)
                | (ContainerTrainState::Recovering, ContainerTrainState::Completed)
                | (ContainerTrainState::Recovering, ContainerTrainState::Failed)
                | (ContainerTrainState::Stopping, ContainerTrainState::Completed)
                | (ContainerTrainState::Stopping, ContainerTrainState::Failed)
                | (ContainerTrainState::Stopping, ContainerTrainState::Idle)
        );
        if !valid {
            return Err(FsmTransitionError::IllegalTransition {
                from: self.state,
                to: next,
            });
        }
        let prev = self.state;
        let reason_s = reason.into();
        if next == ContainerTrainState::Failed {
            self.last_error = Some(reason_s.clone());
        }
        if next == ContainerTrainState::Stopping {
            self.cancel_requested = true;
        }
        self.state = next;
        self.record_history(prev, next, &reason_s);
        Ok(())
    }

    pub fn request_stop(&mut self, reason: impl Into<String>) -> Option<u64> {
        if self.state.is_terminal() {
            return None;
        }
        self.cancel_requested = true;
        let prev = self.state;
        if prev != ContainerTrainState::Stopping {
            self.state = ContainerTrainState::Stopping;
            self.record_history(prev, ContainerTrainState::Stopping, &reason.into());
        }
        Some(self.run_epoch)
    }

    fn record_history(&mut self, from: ContainerTrainState, to: ContainerTrainState, reason: &str) {
        self.history.push(FsmHistoryEntry {
            epoch: self.run_epoch,
            from,
            to,
            reason: reason.to_string(),
            at_utc: Utc::now().to_rfc3339(),
        });
        if self.history.len() > 64 {
            let drain_n = self.history.len() - 64;
            self.history.drain(0..drain_n);
        }
    }
}

// ============================================================================
// Live `:29520/api/v1/events` SSE Telemetry Schema & Bridge
// ============================================================================

/// Exact snake_case wire schema emitted by Python `:29520/api/v1/events` & `/api/v1/status`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ContainerWorkloadMetrics {
    #[serde(default)]
    pub dpo_reward_margin: Option<f64>,
    #[serde(default)]
    pub dpo_win_accuracy: Option<f64>,
    #[serde(default)]
    pub grpo_mean_reward: Option<f64>,
    #[serde(default)]
    pub grpo_pass_rate: Option<f64>,
    #[serde(default)]
    pub grpo_kl_divergence: Option<f64>,
}

/// Exact snake_case per-node telemetry emitted by Python `:29520`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ContainerNodeTelemetry {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub hostname: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub device_name: String,
    #[serde(default)]
    pub utilization_pct: f64,
    #[serde(default)]
    pub mem_used_mb: u64,
    #[serde(default)]
    pub mem_total_mb: u64,
    #[serde(default)]
    pub temp_c: Option<f64>,
    #[serde(default)]
    pub link_class: Option<String>,
    #[serde(default)]
    pub rtt_ms: Option<f64>,
    #[serde(default)]
    pub goodput_mbps: Option<f64>,
    #[serde(default)]
    pub stage_index: Option<u32>,
    #[serde(default, deserialize_with = "de_flexible_layer_range")]
    pub layer_range: Option<String>,
    #[serde(default)]
    pub tokens_per_sec: Option<f64>,
    #[serde(default = "default_true_ct")]
    pub healthy: bool,
    #[serde(default)]
    pub error: Option<String>,
}

fn default_true_ct() -> bool {
    true
}

/// Tolerant deserializer for `layer_range` / `layerRange` accepting:
/// - `null` -> `None`
/// - `[start, end]` integer array emitted by Python `schemas.py` / `oflo_bridge.py` -> `Some("start-end")`
/// - string `"0-16"` or `"0..16"` -> normalized `Some("0-16")` matching C# `FlexibleLayerRangeConverter`
pub fn de_flexible_layer_range<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    let Some(v) = val else {
        return Ok(None);
    };
    match v {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                Ok(None)
            } else if t.contains("..") {
                Ok(Some(t.replace("..", "-")))
            } else {
                Ok(Some(t.to_string()))
            }
        }
        serde_json::Value::Array(arr) => {
            let nums: Vec<String> = arr
                .iter()
                .filter_map(|item| match item {
                    serde_json::Value::Number(n) => Some(n.to_string()),
                    serde_json::Value::String(s) if !s.trim().is_empty() => {
                        Some(s.trim().to_string())
                    }
                    _ => None,
                })
                .collect();
            if nums.len() >= 2 {
                Ok(Some(format!("{}-{}", nums[0], nums[1])))
            } else if nums.len() == 1 {
                Ok(Some(nums[0].clone()))
            } else {
                Ok(None)
            }
        }
        _ => Ok(None),
    }
}

/// CamelCase DTO emitted on `Oflo` `/oflo/cluster/train/status`, `training-status.json`, and `/stats`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ContainerNodeTelemetryDto {
    #[serde(default)]
    pub node_id: String,
    #[serde(default)]
    pub hostname: String,
    #[serde(default)]
    pub role: String,
    #[serde(default, alias = "backend")]
    pub device_backend: String,
    #[serde(default)]
    pub device_name: String,
    #[serde(default)]
    pub utilization_pct: f64,
    #[serde(default)]
    pub mem_used_mb: u64,
    #[serde(default)]
    pub mem_total_mb: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtt_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goodput_mbps: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_index: Option<u32>,
    #[serde(
        default,
        deserialize_with = "de_flexible_layer_range",
        skip_serializing_if = "Option::is_none"
    )]
    pub layer_range: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens_per_sec: Option<f64>,
    #[serde(default = "default_true_ct")]
    pub healthy: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl From<&ContainerNodeTelemetry> for ContainerNodeTelemetryDto {
    fn from(n: &ContainerNodeTelemetry) -> Self {
        Self {
            node_id: n.node_id.clone(),
            hostname: n.hostname.clone(),
            role: n.role.clone(),
            device_backend: n.backend.clone(),
            device_name: n.device_name.clone(),
            utilization_pct: n.utilization_pct,
            mem_used_mb: n.mem_used_mb,
            mem_total_mb: n.mem_total_mb,
            temp_c: n.temp_c,
            link_class: n.link_class.clone(),
            rtt_ms: n.rtt_ms,
            goodput_mbps: n.goodput_mbps,
            stage_index: n.stage_index,
            layer_range: n.layer_range.clone(),
            tokens_per_sec: n.tokens_per_sec,
            healthy: n.healthy,
            error: n.error.clone(),
        }
    }
}

/// Exact snake_case `TelemetrySnapshot` JSON streamed by `:29520/api/v1/events`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ContainerTelemetrySnapshot {
    #[serde(default)]
    pub timestamp_utc: String,
    #[serde(default)]
    pub run_id: String,
    #[serde(default)]
    pub state: String,
    #[serde(default)]
    pub parallelism_mode: String,
    #[serde(default)]
    pub workload: String,
    #[serde(default)]
    pub trainer_backend: String,
    #[serde(default)]
    pub step: u64,
    #[serde(default)]
    pub total_steps: u64,
    #[serde(default)]
    pub loss: Option<f64>,
    #[serde(default)]
    pub eval_loss: Option<f64>,
    #[serde(default)]
    pub grad_norm: Option<f64>,
    #[serde(default)]
    pub learning_rate: Option<f64>,
    #[serde(default)]
    pub tokens_per_sec: f64,
    #[serde(default)]
    pub workload_metrics: Option<ContainerWorkloadMetrics>,
    #[serde(default)]
    pub nodes: Vec<ContainerNodeTelemetry>,
    #[serde(default)]
    pub cluster_error: Option<String>,
    #[serde(default)]
    pub degraded_solo_reason: Option<String>,
    #[serde(default)]
    pub host_pid: Option<u32>,
    #[serde(default)]
    pub continuous_enabled: bool,
    #[serde(default)]
    pub round: u32,
    #[serde(default)]
    pub completed_rounds: u32,
    #[serde(default)]
    pub loop_health: String,
    #[serde(default)]
    pub pause_reason: Option<String>,
    #[serde(default)]
    pub best_eval_loss: Option<f64>,
    #[serde(default)]
    pub best_adapter_version: Option<String>,
    #[serde(default)]
    pub rollback_count: u32,
    #[serde(default)]
    pub consecutive_failures: u32,
    #[serde(default)]
    pub consecutive_rejections: u32,
    #[serde(default)]
    pub promoted_count: Option<u32>,
    #[serde(default)]
    pub restart_count: Option<u32>,
    #[serde(default, alias = "strataTraining")]
    pub strata_training: Option<crate::strata::StrataTrainingTelemetryDto>,
    #[serde(default, alias = "exportedGgufLoraPath")]
    pub exported_gguf_lora_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    pub id: Option<String>,
    pub event: String,
    pub data: String,
}

/// Parses a single double-newline-delimited SSE event block (ignoring `: keepalive` comments).
pub fn parse_sse_frame(block: &str) -> Option<SseFrame> {
    let mut id: Option<String> = None;
    let mut event = "message".to_string();
    let mut data_lines: Vec<&str> = Vec::new();

    for raw_line in block.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("id:") {
            id = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("event:") {
            let e = rest.trim();
            if !e.is_empty() {
                event = e.to_string();
            }
        } else if let Some(rest) = line.strip_prefix("data:") {
            data_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }

    if data_lines.is_empty() {
        return None;
    }
    Some(SseFrame {
        id,
        event,
        data: data_lines.join("\n"),
    })
}

/// Maps a live `:29520` `ContainerTelemetrySnapshot` onto `Oflo`'s canonical `TrainingStatus`
/// (preserving loss history and populating `clusterError`, `degradedSoloReason`, `devices`,
/// `hardwareBackend`, `activeLinkClass`, `rttMs`, `goodputMbps`, `trainerBackend`, and `pid`).
pub fn apply_telemetry_to_training_status(
    existing: &TrainingStatus,
    snap: &ContainerTelemetrySnapshot,
    base_model_tag: &str,
    runtime_mode: ContainerRuntimeMode,
    fallback_host_pid: u32,
) -> TrainingStatus {
    let mut out = existing.clone();
    let now_iso = if snap.timestamp_utc.trim().is_empty() {
        Utc::now().to_rfc3339()
    } else {
        snap.timestamp_utc.clone()
    };

    out.state = if snap.state.trim().is_empty() {
        "running".to_string()
    } else {
        snap.state.clone()
    };
    out.stage = out.state.clone();
    out.updated_utc = now_iso.clone();
    if out.started_utc.is_empty() {
        out.started_utc = now_iso;
    }
    if !base_model_tag.trim().is_empty() {
        out.base_model_tag = base_model_tag.to_string();
        out.base_model_label = base_model_tag.to_string();
    }
    if !snap.run_id.trim().is_empty() {
        out.training_session_id = snap.run_id.clone();
    }
    out.pid = Some(snap.host_pid.filter(|&p| p > 0).unwrap_or(fallback_host_pid));
    if snap.step > 0 || (snap.total_steps > 0 && out.step == 0) {
        out.step = snap.step.min(i32::MAX as u64) as i32;
        out.global_step = out.step;
    }
    if snap.total_steps > 0 {
        out.total_steps = snap.total_steps.min(i32::MAX as u64) as i32;
    }
    if out.total_steps > 0 {
        out.progress_pct = ((out.step as f64 / out.total_steps as f64) * 100.0).clamp(0.0, 100.0);
    }
    if let Some(loss) = snap.loss.filter(|v| v.is_finite()) {
        out.loss = Some(loss);
        if out.start_loss.is_none() {
            out.start_loss = Some(loss);
        }
        out.best_loss = Some(out.best_loss.map_or(loss, |b| b.min(loss)));
        if out.loss_step_indices.last().copied() != Some(out.step) && out.step > 0 {
            out.loss_history.push(loss);
            out.loss_step_indices.push(out.step);
        }
    }
    if let Some(eval_loss) = snap.eval_loss.filter(|v| v.is_finite()) {
        out.eval_loss = Some(eval_loss);
        if out.eval_loss_history.last().copied() != Some(eval_loss) {
            out.eval_loss_history.push(eval_loss);
        }
    }
    if let Some(gn) = snap.grad_norm.filter(|v| v.is_finite()) {
        out.grad_norm = Some(gn);
    }
    if let Some(lr) = snap.learning_rate.filter(|v| v.is_finite()) {
        out.learning_rate = Some(lr);
    }
    if snap.tokens_per_sec.is_finite() && (snap.tokens_per_sec > 0.0 || out.state == "running") {
        out.train_tokens_per_sec = snap.tokens_per_sec;
    }
    if !snap.workload.trim().is_empty() {
        out.method = snap.workload.clone();
    }
    if !snap.parallelism_mode.trim().is_empty() {
        out.parallelism_mode = snap.parallelism_mode.clone();
    }
    out.container_engine = true;
    if !snap.trainer_backend.trim().is_empty() {
        out.trainer_backend = normalize_trainer_backend(&snap.trainer_backend);
    } else if out.trainer_backend.trim().is_empty() {
        out.trainer_backend = "native".to_string();
    }
    out.runtime_mode = runtime_mode.as_str().to_string();

    if let Some(ref wm) = snap.workload_metrics {
        if wm.grpo_mean_reward.is_some() {
            out.grpo_mean_reward = wm.grpo_mean_reward;
        }
        if wm.grpo_pass_rate.is_some() {
            out.grpo_pass_rate = wm.grpo_pass_rate;
        }
        if wm.grpo_kl_divergence.is_some() {
            out.grpo_kl_divergence = wm.grpo_kl_divergence;
        }
        if wm.dpo_reward_margin.is_some() {
            out.dpo_reward_margin = wm.dpo_reward_margin;
        }
        if wm.dpo_win_accuracy.is_some() {
            out.dpo_win_accuracy = wm.dpo_win_accuracy;
        }
    }

    let device_dtos: Vec<ContainerNodeTelemetryDto> =
        snap.nodes.iter().map(ContainerNodeTelemetryDto::from).collect();
    if !device_dtos.is_empty() {
        out.participating_nodes = device_dtos
            .iter()
            .map(|n| {
                if !n.hostname.trim().is_empty() {
                    n.hostname.clone()
                } else {
                    n.node_id.clone()
                }
            })
            .collect();
        out.combined_vram_mb = device_dtos.iter().map(|n| n.mem_total_mb).sum();
        if let Some(primary) = device_dtos.first() {
            if !primary.device_backend.trim().is_empty() {
                out.hardware_backend = primary.device_backend.clone();
            }
        }
        if let Some(link_node) = device_dtos
            .iter()
            .find(|n| n.link_class.as_deref().is_some_and(|s| !s.is_empty()))
        {
            out.active_link_class = link_node.link_class.clone();
            out.rtt_ms = link_node.rtt_ms;
            out.goodput_mbps = link_node.goodput_mbps;
        }
        out.devices = device_dtos;
    }

    out.cluster_training_active = matches!(
        out.state.to_ascii_lowercase().as_str(),
        "starting"
            | "preflight"
            | "calibrating"
            | "ready"
            | "running"
            | "syncing"
            | "evaluating"
            | "exporting"
            | "recovering"
            | "degraded_solo"
            | "stopping"
    );

    // Project continuous background loop telemetry (100% additive with MonitorModels.cs)
    if snap.continuous_enabled {
        out.continuous_enabled = true;
    }
    if snap.round > 0 {
        out.round = snap.round.min(i32::MAX as u32) as i32;
        out.cluster_sync_round = out.round;
    }
    if snap.completed_rounds > 0 {
        out.completed_rounds = snap.completed_rounds.min(i32::MAX as u32) as i32;
    }
    let trimmed_health = snap.loop_health.trim();
    if !trimmed_health.is_empty() {
        out.loop_health = trimmed_health.to_string();
    }
    let state_lower = out.state.to_ascii_lowercase();
    if let Some(ref pr) = snap.pause_reason {
        let trimmed = pr.trim();
        if !trimmed.is_empty() {
            out.pause_reason = Some(trimmed.to_string());
        } else if state_lower != "paused" && state_lower != "paused_for_query" {
            out.pause_reason = None;
        }
    } else if state_lower != "paused" && state_lower != "paused_for_query" {
        out.pause_reason = None;
    }
    if let Some(best_eval) = snap.best_eval_loss.filter(|v| v.is_finite()) {
        out.best_eval_loss = Some(best_eval);
        out.best_testing_loss = Some(best_eval);
    }
    if let Some(ref ver) = snap.best_adapter_version {
        let trimmed = ver.trim();
        if !trimmed.is_empty() {
            out.best_adapter_version = Some(trimmed.to_string());
            out.adapter_version = trimmed.to_string();
        }
    }
    if snap.rollback_count > 0 || !trimmed_health.is_empty() {
        out.rollback_count = out.rollback_count.max(snap.rollback_count);
    }
    if snap.consecutive_failures > 0 {
        out.consecutive_failures = snap.consecutive_failures;
    } else if trimmed_health.eq_ignore_ascii_case("healthy") {
        out.consecutive_failures = 0;
    }
    if snap.consecutive_rejections > 0 || !trimmed_health.is_empty() {
        out.consecutive_rejections = snap.consecutive_rejections.min(i32::MAX as u32) as i32;
    }
    if let Some(promoted) = snap.promoted_count {
        out.promoted_count = promoted.min(i32::MAX as u32) as i32;
    }
    if let Some(rc) = snap.restart_count {
        out.restart_count = rc;
    }
    if let Some(ref st) = snap.strata_training {
        out.strata_training = Some(st.clone());
    }
    if let Some(ref lp) = snap.exported_gguf_lora_path {
        let t = lp.trim();
        if !t.is_empty() {
            out.exported_gguf_lora_path = Some(t.to_string());
        }
    }

    // Bubble loud clusterError + per-node unhealthy errors!
    let mut err_msg = snap
        .cluster_error
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if err_msg.is_none() {
        let node_errs: Vec<String> = snap
            .nodes
            .iter()
            .filter_map(|n| {
                n.error
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|e| format!("{}: {e}", n.node_id))
            })
            .collect();
        if !node_errs.is_empty() {
            err_msg = Some(node_errs.join(" | "));
        }
    }
    out.cluster_error = err_msg.clone();
    out.degraded_solo_reason = snap
        .degraded_solo_reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    if let Some(ref err) = err_msg {
        out.stage_detail = err.clone();
    } else if let Some(ref deg) = out.degraded_solo_reason {
        out.stage_detail = format!("Degraded solo: {deg}");
    }

    out
}

/// Atomically merges a live `:29520` telemetry snapshot into `<state_dir>/training-status.json`.
pub fn write_training_status_from_telemetry(
    state_dir: &Path,
    snap: &ContainerTelemetrySnapshot,
    base_model_tag: &str,
    runtime_mode: ContainerRuntimeMode,
    fallback_host_pid: u32,
) -> std::io::Result<TrainingStatus> {
    let status_path = state_dir.join("training-status.json");
    let existing: TrainingStatus = fs::read_to_string(&status_path)
        .ok()
        .and_then(|raw| serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default();
    let updated = apply_telemetry_to_training_status(
        &existing,
        snap,
        base_model_tag,
        runtime_mode,
        fallback_host_pid,
    );
    let json = serde_json::to_string_pretty(&updated)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    write_atomic(&status_path, &(json + "\n"))?;
    Ok(updated)
}

/// Calls authenticated `POST <telemetry_base_url>/api/v1/stop` with Bearer token.
pub async fn post_remote_stop(telemetry_base_url: &str, token: &str) -> Result<serde_json::Value, String> {
    let url = format!("{}/api/v1/stop", telemetry_base_url.trim_end_matches('/'));
    let mut req = shared_train_control_client()
        .post(&url)
        .timeout(Duration::from_secs(6));
    if !token.trim().is_empty() {
        req = req.header("Authorization", format!("Bearer {}", token.trim()));
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("POST {url} failed: {e}"))?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(format!("POST {url} returned HTTP {status}: {text}"));
    }
    serde_json::from_str(&text).or_else(|_| Ok(serde_json::json!({ "ok": true, "raw": text })))
}

/// Fetches a single snapshot from `GET <telemetry_base_url>/api/v1/status`.
pub async fn fetch_remote_telemetry_status(
    telemetry_base_url: &str,
) -> Result<ContainerTelemetrySnapshot, String> {
    let url = format!("{}/api/v1/status", telemetry_base_url.trim_end_matches('/'));
    let resp = shared_train_control_client()
        .get(&url)
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|e| format!("GET {url} failed: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("GET {url} returned HTTP {status}: {body}"));
    }
    resp.json::<ContainerTelemetrySnapshot>()
        .await
        .map_err(|e| format!("Invalid TelemetrySnapshot JSON from {url}: {e}"))
}

pub type TelemetryCallback = Arc<dyn Fn(u64, ContainerTelemetrySnapshot) + Send + Sync>;

/// Converts an SSE `status`, `message`, or `error` frame into a `ContainerTelemetrySnapshot`.
/// Handles Python `TelemetryHub.emit_error` compact payloads (`{timestamp_utc, run_id, code, message}`)
/// explicitly as `state = "failed"` + loud `cluster_error` rather than defaulting to `state = "running"`.
pub fn parse_sse_telemetry_event(frame: &SseFrame) -> Option<ContainerTelemetrySnapshot> {
    if frame.event == "error" {
        let val = serde_json::from_str::<serde_json::Value>(&frame.data).ok();
        let mut snap = serde_json::from_str::<ContainerTelemetrySnapshot>(&frame.data)
            .unwrap_or_default();
        if snap.state.trim().is_empty() {
            snap.state = "failed".to_string();
        }
        if snap
            .cluster_error
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            let code = val
                .as_ref()
                .and_then(|v| v.get("code"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let message = val
                .as_ref()
                .and_then(|v| v.get("message").or_else(|| v.get("detail")))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            snap.cluster_error = match (code, message) {
                (Some(c), Some(m)) => Some(format!("[{c}] {m}")),
                (None, Some(m)) => Some(m.to_string()),
                (Some(c), None) => Some(c.to_string()),
                (None, None) => {
                    let raw = frame.data.trim();
                    if raw.is_empty() {
                        Some("Container training reported an error".to_string())
                    } else {
                        Some(raw.to_string())
                    }
                }
            };
        }
        return Some(snap);
    }
    if frame.event == "status" || frame.event == "message" {
        return serde_json::from_str::<ContainerTelemetrySnapshot>(&frame.data).ok();
    }
    None
}

/// Spawns a resilient background task subscribing to `<telemetry_base_url>/api/v1/events`
/// (SSE `text/event-stream`). Forwards every `status` and `error` frame to `on_snapshot`,
/// automatically reconnecting until `shutdown_rx` signals `true` or the run reaches a terminal state.
pub fn spawn_sse_telemetry_subscriber(
    telemetry_base_url: String,
    run_epoch: u64,
    shutdown_rx: watch::Receiver<bool>,
    on_snapshot: TelemetryCallback,
) -> tokio::task::JoinHandle<()> {
    spawn_sse_telemetry_subscriber_with_options(
        telemetry_base_url,
        run_epoch,
        shutdown_rx,
        on_snapshot,
        false,
    )
}

/// Same as `spawn_sse_telemetry_subscriber`, with explicit `continuous_supervision` control:
/// when `continuous_supervision == true`, transient non-`circuit_open` error/failed frames do NOT
/// disconnect the SSE stream so in-process Python recovery continues streaming subsequent rounds.
pub fn spawn_sse_telemetry_subscriber_with_options(
    telemetry_base_url: String,
    run_epoch: u64,
    mut shutdown_rx: watch::Receiver<bool>,
    on_snapshot: TelemetryCallback,
    continuous_supervision: bool,
) -> tokio::task::JoinHandle<()> {
    let events_url = format!("{}/api/v1/events", telemetry_base_url.trim_end_matches('/'));
    tokio::spawn(async move {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .tcp_nodelay(true)
            .no_proxy()
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let mut backoff_ms: u64 = 200;

        loop {
            if *shutdown_rx.borrow() {
                break;
            }
            let connect_fut = client
                .get(&events_url)
                .header("Accept", "text/event-stream")
                .send();
            let resp = tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() { break; }
                    continue;
                }
                r = connect_fut => r,
            };

            match resp {
                Ok(r) if r.status().is_success() => {
                    backoff_ms = 200;
                    let mut stream = r.bytes_stream();
                    let mut buf = String::new();
                    let mut terminal_reached = false;

                    loop {
                        let next_chunk = tokio::select! {
                            _ = shutdown_rx.changed() => {
                                if *shutdown_rx.borrow() {
                                    return;
                                }
                                continue;
                            }
                            c = stream.next() => c,
                        };
                        match next_chunk {
                            Some(Ok(bytes)) => {
                                buf.push_str(&String::from_utf8_lossy(&bytes));
                                // Normalize CRLF to LF for uniform frame splitting.
                                if buf.contains("\r\n") {
                                    buf = buf.replace("\r\n", "\n");
                                }
                                while let Some(idx) = buf.find("\n\n") {
                                    let raw_frame = buf[..idx].to_string();
                                    buf.drain(..idx + 2);
                                    if let Some(frame) = parse_sse_frame(&raw_frame) {
                                        if let Some(snap) = parse_sse_telemetry_event(&frame) {
                                            let st_lower = snap.state.to_ascii_lowercase();
                                            let circuit_open = snap
                                                .loop_health
                                                .trim()
                                                .eq_ignore_ascii_case("circuit_open");
                                            on_snapshot(run_epoch, snap);
                                            if st_lower == "completed"
                                                || (st_lower == "failed"
                                                    && (!continuous_supervision || circuit_open))
                                            {
                                                terminal_reached = true;
                                            }
                                        }
                                    }
                                }
                                if terminal_reached {
                                    return;
                                }
                            }
                            Some(Err(_)) | None => break,
                        }
                    }
                }
                _ => {}
            }

            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() { break; }
                }
                _ = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {}
            }
            backoff_ms = (backoff_ms * 2).min(2000);
        }
    })
}

// ============================================================================
// High-Level Orchestrator (`ContainerTrainOrchestrator`)
// ============================================================================

pub trait ContainerProcessLauncher: Send + Sync {
    fn launch(
        &self,
        spec: &ContainerLaunchSpec,
        log_file: &Path,
    ) -> Result<Option<ZeroZombieChildGuard>, String>;
    fn cleanup_container(&self, container_name: &str);
}

#[derive(Debug, Default)]
pub struct LiveContainerProcessLauncher;

impl ContainerProcessLauncher for LiveContainerProcessLauncher {
    fn launch(
        &self,
        spec: &ContainerLaunchSpec,
        log_file: &Path,
    ) -> Result<Option<ZeroZombieChildGuard>, String> {
        spawn_launch_spec(spec, log_file).map(Some)
    }

    fn cleanup_container(&self, container_name: &str) {
        force_remove_docker_container(container_name);
    }
}

pub type WorkerRewakeCallback = Arc<dyn Fn(&str, u32) + Send + Sync>;
pub type TerminalCleanupCallback =
    Arc<dyn Fn(u64, ContainerTrainState, Option<String>) + Send + Sync>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ContainerOrchestratorSnapshot {
    pub state: ContainerTrainState,
    pub run_epoch: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    #[serde(default)]
    pub base_model: String,
    #[serde(default)]
    pub workload: String,
    #[serde(default)]
    pub trainer_backend: String,
    #[serde(default)]
    pub hardware_backend: HardwareBackend,
    #[serde(default)]
    pub runtime_mode: ContainerRuntimeMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latest_telemetry: Option<ContainerTelemetrySnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_receipt: Option<ClusterDrainReceipt>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cluster_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degraded_solo_reason: Option<String>,
    #[serde(default)]
    pub continuous_enabled: bool,
    #[serde(default)]
    pub round: u32,
    #[serde(default)]
    pub completed_rounds: u32,
    #[serde(default)]
    pub loop_health: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_eval_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_adapter_version: Option<String>,
    #[serde(default)]
    pub rollback_count: u32,
    #[serde(default)]
    pub consecutive_failures: u32,
    #[serde(default)]
    pub consecutive_rejections: u32,
    #[serde(default)]
    pub restart_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strata_training: Option<crate::strata::StrataTrainingTelemetryDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exported_gguf_lora_path: Option<String>,
}

struct ActiveRunResources {
    run_id: String,
    run_epoch: u64,
    base_model: String,
    workload: String,
    trainer_backend: String,
    hardware_backend: HardwareBackend,
    runtime_mode: ContainerRuntimeMode,
    telemetry_url: String,
    cluster_token: String,
    token_env_file: PathBuf,
    oflo_state_dir: PathBuf,
    log_file: PathBuf,
    container_name: Option<String>,
    child: Option<ZeroZombieChildGuard>,
    drain_guard: Option<Arc<InferenceDrainGuard>>,
    sse_shutdown_tx: Option<watch::Sender<bool>>,
    sse_task: Option<tokio::task::JoinHandle<()>>,
    watchdog_task: Option<tokio::task::JoinHandle<()>>,
    supervisor_stop_tx: Option<watch::Sender<bool>>,
    supervisor_wake: Arc<tokio::sync::Notify>,
    has_supervised_child: bool,
    continuous_enabled: bool,
}

impl Drop for ActiveRunResources {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            child.terminate_now();
        }
        if let Some(cname) = self.container_name.take() {
            force_remove_docker_container(&cname);
        }
        let _ = fs::remove_file(&self.token_env_file);
        remove_run_lock(&self.oflo_state_dir);
    }
}

fn read_log_tail_lines(path: &Path, max_lines: usize) -> String {
    let Ok(raw) = fs::read_to_string(path) else {
        return String::new();
    };
    let lines: Vec<&str> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.is_empty() {
        return String::new();
    }
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join(" | ")
}

fn read_pause_reason_from_file(path: &Path) -> String {
    fs::read_to_string(path)
        .ok()
        .and_then(|raw| {
            serde_json::from_str::<serde_json::Value>(raw.trim_start_matches('\u{feff}')).ok()
        })
        .and_then(|v| {
            v.get("reason")
                .and_then(|r| r.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
        })
        .unwrap_or_else(|| "query".to_string())
}

pub struct ContainerTrainOrchestrator {
    fsm: Mutex<ContainerTrainFsm>,
    active_run: Mutex<Option<ActiveRunResources>>,
    latest_telemetry: Mutex<Option<ContainerTelemetrySnapshot>>,
    last_drain_receipt: Mutex<Option<ClusterDrainReceipt>>,
    last_meta: Mutex<ContainerOrchestratorSnapshot>,
    last_sse_epoch: Mutex<u64>,
    drain_hooks: Mutex<Arc<dyn InferenceDrainHooks>>,
    launcher: Mutex<Arc<dyn ContainerProcessLauncher>>,
    live_launch_enabled: AtomicBool,
}

impl Default for ContainerTrainOrchestrator {
    fn default() -> Self {
        Self::new(
            Arc::new(NoopInferenceDrainHooks),
            Arc::new(LiveContainerProcessLauncher),
            false,
        )
    }
}

impl ContainerTrainOrchestrator {
    pub fn new(
        drain_hooks: Arc<dyn InferenceDrainHooks>,
        launcher: Arc<dyn ContainerProcessLauncher>,
        live_launch_enabled: bool,
    ) -> Self {
        Self {
            fsm: Mutex::new(ContainerTrainFsm::new()),
            active_run: Mutex::new(None),
            latest_telemetry: Mutex::new(None),
            last_drain_receipt: Mutex::new(None),
            last_meta: Mutex::new(ContainerOrchestratorSnapshot::default()),
            last_sse_epoch: Mutex::new(0),
            drain_hooks: Mutex::new(drain_hooks),
            launcher: Mutex::new(launcher),
            live_launch_enabled: AtomicBool::new(live_launch_enabled),
        }
    }

    pub fn set_live_launch_enabled(&self, enabled: bool) {
        self.live_launch_enabled.store(enabled, Ordering::SeqCst);
    }

    pub fn is_live_launch_enabled(&self) -> bool {
        self.live_launch_enabled.load(Ordering::SeqCst)
    }

    pub fn set_drain_hooks(&self, hooks: Arc<dyn InferenceDrainHooks>) {
        *self.drain_hooks.lock().unwrap_or_else(|e| e.into_inner()) = hooks;
    }

    pub fn set_launcher(&self, launcher: Arc<dyn ContainerProcessLauncher>) {
        *self.launcher.lock().unwrap_or_else(|e| e.into_inner()) = launcher;
    }

    pub fn is_active(&self) -> bool {
        self.fsm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state()
            .is_active()
    }

    pub fn is_paused(&self) -> bool {
        self.fsm.lock().unwrap_or_else(|e| e.into_inner()).state() == ContainerTrainState::Paused
    }

    /// Wakes the host-side `pause-for-query.json` watcher immediately when `pause-for-query.json`
    /// is written or removed by `LanServerState` (`/train/pause-for-query` or `/train/resume`).
    pub fn notify_pause_file_changed(&self) {
        let wake = self
            .active_run
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|r| Arc::clone(&r.supervisor_wake));
        if let Some(n) = wake {
            n.notify_one();
        }
    }

    pub fn snapshot(&self) -> ContainerOrchestratorSnapshot {
        let fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
        let mut snap = self
            .last_meta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        snap.state = fsm.state();
        snap.run_epoch = fsm.run_epoch();
        snap.run_id = fsm.active_run_id().map(String::from);
        if snap.cluster_error.is_none() {
            snap.cluster_error = fsm.last_error().map(String::from);
        }
        snap.latest_telemetry = self
            .latest_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        snap.drain_receipt = self
            .last_drain_receipt
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        snap
    }

    /// Applies an incoming SSE telemetry snapshot if its `epoch` matches the current active epoch.
    /// Resets `consecutive_failures = 0` and `loop_health = "healthy"` whenever a round completes
    /// cleanly, and preserves host-side crash recovery in continuous mode on transient failures.
    pub fn record_telemetry(
        &self,
        epoch: u64,
        mut telemetry: ContainerTelemetrySnapshot,
    ) -> Result<(), FsmTransitionError> {
        let (is_continuous, has_supervised_child, wake_notify) = {
            let active = self.active_run.lock().unwrap_or_else(|e| e.into_inner());
            match active.as_ref() {
                Some(res) if res.run_epoch == epoch => (
                    res.continuous_enabled,
                    res.has_supervised_child,
                    Some(Arc::clone(&res.supervisor_wake)),
                ),
                _ => (false, false, None),
            }
        };

        let st_lower = telemetry.state.to_ascii_lowercase();
        let health_lower = telemetry.loop_health.trim().to_ascii_lowercase();
        let py_circuit_open = health_lower == "circuit_open";

        {
            let mut fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
            let cur = fsm.run_epoch();
            if epoch != cur {
                return Err(FsmTransitionError::StaleEpoch {
                    expected: cur,
                    provided: epoch,
                });
            }
            match st_lower.as_str() {
                "completed"
                    if matches!(
                        fsm.state(),
                        ContainerTrainState::Running
                            | ContainerTrainState::Paused
                            | ContainerTrainState::Recovering
                            | ContainerTrainState::Stopping
                    ) =>
                {
                    let _ = fsm.transition(
                        epoch,
                        ContainerTrainState::Completed,
                        "telemetry_completed",
                    );
                }
                // In continuous mode with a supervised child, transient non-circuit_open
                // failures let the child exit and trigger bounded exponential crash-restart
                // recovery instead of prematurely tearing down the supervisor.
                "failed"
                    if fsm.state().is_active()
                        && (!is_continuous || !has_supervised_child || py_circuit_open) =>
                {
                    let err = telemetry
                        .cluster_error
                        .clone()
                        .unwrap_or_else(|| "Container training failed".to_string());
                    let _ = fsm.transition(epoch, ContainerTrainState::Failed, err);
                }
                _ => {}
            }
        }

        *self
            .last_sse_epoch
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = epoch;

        {
            let mut meta = self.last_meta.lock().unwrap_or_else(|e| e.into_inner());
            if telemetry.continuous_enabled {
                meta.continuous_enabled = true;
            }
            let prev_completed = meta.completed_rounds;
            if telemetry.round > 0 {
                meta.round = telemetry.round;
            }
            if telemetry.completed_rounds > 0 {
                meta.completed_rounds = telemetry.completed_rounds;
            }

            // Reset consecutive_failures = 0 and loop_health = "healthy" whenever a round
            // completes cleanly!
            let round_completed_cleanly = telemetry.completed_rounds > prev_completed;
            if round_completed_cleanly {
                meta.consecutive_failures = 0;
                if health_lower != "paused" && health_lower != "circuit_open" {
                    meta.loop_health = "healthy".to_string();
                }
                if telemetry.cluster_error.is_none() {
                    meta.cluster_error = None;
                }
            } else if py_circuit_open {
                meta.loop_health = "circuit_open".to_string();
                meta.consecutive_failures = meta
                    .consecutive_failures
                    .max(telemetry.consecutive_failures);
            } else if !health_lower.is_empty() {
                // Keep host-side "recovering"/"paused" authoritative unless telemetry reports a
                // clean running/healthy round or explicit circuit_open/paused.
                if health_lower == "paused"
                    || health_lower == "degraded"
                    || meta.loop_health.is_empty()
                    || meta.loop_health == "healthy"
                {
                    meta.loop_health = telemetry.loop_health.trim().to_string();
                }
                if telemetry.consecutive_failures > meta.consecutive_failures {
                    meta.consecutive_failures = telemetry.consecutive_failures;
                }
            }

            if let Some(ref pr) = telemetry.pause_reason {
                let t = pr.trim();
                if !t.is_empty() {
                    meta.pause_reason = Some(t.to_string());
                } else if st_lower != "paused" {
                    meta.pause_reason = None;
                }
            } else if st_lower == "running" {
                meta.pause_reason = None;
            }

            if let Some(best_eval) = telemetry.best_eval_loss.filter(|v| v.is_finite()) {
                meta.best_eval_loss = Some(best_eval);
            }
            if let Some(ref ver) = telemetry.best_adapter_version {
                let t = ver.trim();
                if !t.is_empty() {
                    meta.best_adapter_version = Some(t.to_string());
                }
            }
            if telemetry.rollback_count > 0 || !health_lower.is_empty() {
                meta.rollback_count = meta.rollback_count.max(telemetry.rollback_count);
            }
            if telemetry.consecutive_rejections > 0 || !health_lower.is_empty() {
                meta.consecutive_rejections = telemetry.consecutive_rejections;
            }
            if let Some(ref ce) = telemetry.cluster_error {
                if !ce.trim().is_empty() {
                    meta.cluster_error = Some(ce.clone());
                }
            }
            if let Some(ref deg) = telemetry.degraded_solo_reason {
                if !deg.trim().is_empty() {
                    meta.degraded_solo_reason = Some(deg.clone());
                }
            }
            if let Some(ref st) = telemetry.strata_training {
                meta.strata_training = Some(st.clone());
            }
            if let Some(ref lp) = telemetry.exported_gguf_lora_path {
                let t = lp.trim();
                if !t.is_empty() {
                    meta.exported_gguf_lora_path = Some(t.to_string());
                }
            }
            telemetry.consecutive_failures = meta.consecutive_failures;
            telemetry.restart_count = Some(meta.restart_count);
            if !meta.loop_health.is_empty() && telemetry.loop_health.trim().is_empty() {
                telemetry.loop_health = meta.loop_health.clone();
            }
        }

        *self
            .latest_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(telemetry);

        if st_lower == "paused" {
            if let Some(n) = wake_notify {
                n.notify_one();
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_epoch_sse_subscriber(
        self: &Arc<Self>,
        telemetry_url: String,
        run_epoch: u64,
        state_dir: PathBuf,
        base_model: String,
        runtime_mode: ContainerRuntimeMode,
        host_pid: u32,
        continuous_enabled: bool,
        has_supervised_child: bool,
        extra_telemetry_sink: Option<TelemetryCallback>,
        on_terminal_hook: Option<TerminalCleanupCallback>,
    ) -> (watch::Sender<bool>, tokio::task::JoinHandle<()>) {
        let (sse_tx, sse_rx) = watch::channel(false);
        let orch_weak = Arc::downgrade(self);
        let sse_cb: TelemetryCallback = Arc::new(move |ep, mut snap| {
            if let Some(orch) = orch_weak.upgrade() {
                let st_lower = snap.state.to_ascii_lowercase();
                let py_circuit_open = snap.loop_health.eq_ignore_ascii_case("circuit_open");
                let is_terminal = st_lower == "completed"
                    || (st_lower == "failed"
                        && (!continuous_enabled || !has_supervised_child || py_circuit_open));
                if orch.record_telemetry(ep, snap.clone()).is_ok() {
                    let meta_now = orch.snapshot();
                    snap.consecutive_failures = meta_now.consecutive_failures;
                    snap.restart_count = Some(meta_now.restart_count);
                    if !meta_now.loop_health.is_empty() {
                        snap.loop_health = meta_now.loop_health.clone();
                    }
                    let _ = write_training_status_from_telemetry(
                        &state_dir,
                        &snap,
                        &base_model,
                        runtime_mode,
                        host_pid,
                    );
                    if let Some(ref sink) = extra_telemetry_sink {
                        sink(ep, snap.clone());
                    }
                    if is_terminal {
                        let orch_clean = Arc::clone(&orch);
                        let term_hook = on_terminal_hook.clone();
                        let term_state = if st_lower == "completed" {
                            ContainerTrainState::Completed
                        } else {
                            ContainerTrainState::Failed
                        };
                        let term_err = snap.cluster_error.clone();
                        if let Ok(rt) = tokio::runtime::Handle::try_current() {
                            rt.spawn(async move {
                                orch_clean.cleanup_terminal_run_resources(ep).await;
                                if let Some(hook) = term_hook {
                                    hook(ep, term_state, term_err);
                                }
                            });
                        }
                    }
                }
            }
        });
        let sse_task = spawn_sse_telemetry_subscriber_with_options(
            telemetry_url,
            run_epoch,
            sse_rx,
            sse_cb,
            continuous_enabled,
        );
        (sse_tx, sse_task)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_supervisor_status_snapshot(
        &self,
        run_id: &str,
        workload: &str,
        trainer_backend: &str,
        state: &str,
        loop_health: &str,
        pause_reason: Option<String>,
        cluster_error: Option<String>,
    ) -> ContainerTelemetrySnapshot {
        let meta = self
            .last_meta
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut snap = self
            .latest_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_default();
        snap.timestamp_utc = Utc::now().to_rfc3339();
        snap.run_id = run_id.to_string();
        snap.state = state.to_string();
        if snap.workload.trim().is_empty() {
            snap.workload = workload.to_string();
        }
        if snap.trainer_backend.trim().is_empty() {
            snap.trainer_backend = trainer_backend.to_string();
        }
        snap.continuous_enabled = meta.continuous_enabled;
        snap.round = meta.round;
        snap.completed_rounds = meta.completed_rounds;
        snap.loop_health = loop_health.to_string();
        snap.pause_reason = pause_reason;
        snap.best_eval_loss = meta.best_eval_loss;
        snap.best_adapter_version = meta.best_adapter_version;
        snap.rollback_count = meta.rollback_count;
        snap.consecutive_failures = meta.consecutive_failures;
        snap.consecutive_rejections = meta.consecutive_rejections;
        snap.restart_count = Some(meta.restart_count);
        snap.strata_training = meta.strata_training;
        snap.exported_gguf_lora_path = meta.exported_gguf_lora_path;
        snap.cluster_error = cluster_error;
        snap
    }

    fn has_live_sse_for_epoch(&self, epoch: u64) -> bool {
        *self
            .last_sse_epoch
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            == epoch
    }

    /// Executes the full multi-PC containerized training launch lifecycle (default hooks).
    #[allow(clippy::too_many_arguments)]
    pub async fn start_run(
        self: &Arc<Self>,
        req: ContainerLaunchRequest,
        cluster_token: String,
        worker_drain_targets: Vec<WorkerDrainTarget>,
        extra_telemetry_sink: Option<TelemetryCallback>,
    ) -> Result<(ContainerLaunchSpec, ClusterDrainReceipt), String> {
        self.start_run_with_hooks(
            req,
            cluster_token,
            worker_drain_targets,
            extra_telemetry_sink,
            None,
            None,
        )
        .await
    }

    /// Executes the full multi-PC continuous background supervisor launch lifecycle:
    /// 1. Atomically claims the FSM (`Idle|Completed|Failed -> Preflight`).
    /// 2. Transitions `Preflight -> DrainingInference` and drains Coordinator + EVERY paired worker.
    ///    If `require_cluster == true` and any worker fails to drain, aborts loudly and RAII-restores.
    /// 3. Writes private token env-file and atomic `run-lock.json`.
    /// 4. Transitions `DrainingInference -> Launching` and spawns container (or native fallback)
    ///    with continuous loop flags (`--continuous --steps-per-round ... --max-rounds ... --resume ...
    ///    --pause-file ... --stop-file ...`) when `loop_config.continuous == true`.
    /// 5. Transitions `Launching -> Running`, attaches `:29520/api/v1/events` SSE bridge, and spawns
    ///    the crash-safe continuous supervisor loop (host-side `pause-for-query.json` watcher,
    ///    bounded exponential crash-restart recovery with worker re-wake + `--resume`, healthy-round
    ///    failure reset, and circuit breaker with guaranteed RAII `InferenceDrainGuard` restore).
    #[allow(clippy::too_many_arguments)]
    pub async fn start_run_with_hooks(
        self: &Arc<Self>,
        req: ContainerLaunchRequest,
        cluster_token: String,
        worker_drain_targets: Vec<WorkerDrainTarget>,
        extra_telemetry_sink: Option<TelemetryCallback>,
        worker_rewake_hook: Option<WorkerRewakeCallback>,
        on_terminal_hook: Option<TerminalCleanupCallback>,
    ) -> Result<(ContainerLaunchSpec, ClusterDrainReceipt), String> {
        let run_epoch = {
            let mut fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
            fsm.begin_run(req.run_id.clone())
                .map_err(|e| e.to_string())?
        };

        // Clear any stale stop-requested.flag left over from an earlier run.
        let stale_stop_flag = req
            .loop_config
            .stop_file
            .clone()
            .unwrap_or_else(|| req.oflo_state_dir.join("stop-requested.flag"));
        let _ = fs::remove_file(&stale_stop_flag);

        let telemetry_port = if req.telemetry_port == 0 {
            DEFAULT_TELEMETRY_PORT
        } else {
            req.telemetry_port
        };
        let telemetry_url = format!("http://127.0.0.1:{telemetry_port}");
        let continuous_enabled = req.loop_config.continuous;

        {
            let mut meta = self.last_meta.lock().unwrap_or_else(|e| e.into_inner());
            *meta = ContainerOrchestratorSnapshot {
                state: ContainerTrainState::Preflight,
                run_epoch,
                run_id: Some(req.run_id.clone()),
                base_model: req.model_id.clone(),
                workload: normalize_workload(&req.workload),
                trainer_backend: normalize_trainer_backend(&req.trainer_backend),
                hardware_backend: req.hardware_backend,
                runtime_mode: req.runtime_mode,
                telemetry_url: Some(telemetry_url.clone()),
                latest_telemetry: None,
                drain_receipt: None,
                cluster_error: None,
                degraded_solo_reason: None,
                continuous_enabled,
                round: 0,
                completed_rounds: 0,
                loop_health: "healthy".to_string(),
                pause_reason: None,
                best_eval_loss: None,
                best_adapter_version: None,
                rollback_count: 0,
                consecutive_failures: 0,
                consecutive_rejections: 0,
                restart_count: 0,
                strata_training: None,
                exported_gguf_lora_path: None,
            };
        }
        *self
            .latest_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;

        // Transition Preflight -> DrainingInference
        {
            let mut fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = fsm.transition(
                run_epoch,
                ContainerTrainState::DrainingInference,
                "preflight_passed_draining_inference",
            ) {
                return Err(e.to_string());
            }
        }

        let drain_hooks = Arc::clone(&self.drain_hooks.lock().unwrap_or_else(|e| e.into_inner()));
        let (drain_receipt, drain_guard) =
            drain_cluster_inference_before_launch(drain_hooks, worker_drain_targets.clone()).await;
        let drain_guard = Arc::new(drain_guard);
        *self
            .last_drain_receipt
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(drain_receipt.clone());

        if !drain_receipt.all_ok {
            let mut errs = Vec::new();
            if let Some(ref e) = drain_receipt.coordinator_drain.error {
                errs.push(format!("coordinator drain failed: {e}"));
            }
            for w in &drain_receipt.worker_drains {
                if !w.ok {
                    errs.push(format!(
                        "worker {} drain failed: {}",
                        w.node_id,
                        w.error.as_deref().unwrap_or("unknown error")
                    ));
                }
            }
            let summary = errs.join("; ");
            if req.require_cluster || !drain_receipt.coordinator_drain.ok {
                let _ = drain_guard.restore_now().await;
                self.fail_epoch(run_epoch, &summary);
                return Err(summary);
            }
        }

        // Check whether a concurrent stop arrived during drain.
        let cancel_requested = self
            .fsm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_cancel_requested();
        if cancel_requested {
            let _ = drain_guard.restore_now().await;
            self.finish_stopped_epoch(run_epoch, "stopped_during_drain");
            return Err("Container training stop requested during inference drain.".to_string());
        }

        // Write private token env-file & atomic run-lock.json
        if let Err(e) = write_private_token_env_file(&req.token_env_file, &cluster_token) {
            let msg = format!("Failed writing token env-file: {e}");
            let _ = drain_guard.restore_now().await;
            self.fail_epoch(run_epoch, &msg);
            return Err(msg);
        }
        let lock = ContainerRunLock {
            pid: req.host_pid,
            run_id: req.run_id.clone(),
            started_utc: Utc::now().to_rfc3339(),
            mode: req.runtime_mode.as_str().to_string(),
        };
        if let Err(e) = write_run_lock_atomic(&req.oflo_state_dir, &lock) {
            let msg = format!("Failed writing run-lock.json: {e}");
            let _ = fs::remove_file(&req.token_env_file);
            let _ = drain_guard.restore_now().await;
            self.fail_epoch(run_epoch, &msg);
            return Err(msg);
        }

        // Transition DrainingInference -> Launching
        let launch_trans = self
            .fsm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .transition(
                run_epoch,
                ContainerTrainState::Launching,
                "inference_drained_launching_container",
            );
        if let Err(e) = launch_trans {
            let _ = fs::remove_file(&req.token_env_file);
            remove_run_lock(&req.oflo_state_dir);
            let _ = drain_guard.restore_now().await;
            return Err(e.to_string());
        }

        let spec = build_container_launch_spec(&req);
        let log_file = req.oflo_state_dir.join("logs").join(format!(
            "container-train-{}.log",
            sanitize_container_suffix(&req.run_id)
        ));
        let launcher = Arc::clone(&self.launcher.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(ref cname) = spec.container_name {
            let l = Arc::clone(&launcher);
            let cn = cname.clone();
            let _ = tokio::task::spawn_blocking(move || l.cleanup_container(&cn)).await;
        }
        let child = match launcher.launch(&spec, &log_file) {
            Ok(c) => c,
            Err(err) => {
                let _ = fs::remove_file(&req.token_env_file);
                remove_run_lock(&req.oflo_state_dir);
                let _ = drain_guard.restore_now().await;
                self.fail_epoch(run_epoch, &err);
                return Err(err);
            }
        };

        // Transition Launching -> Running
        let running_trans = self
            .fsm
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .transition(run_epoch, ContainerTrainState::Running, "container_launched");
        if let Err(e) = running_trans {
            if let Some(mut c) = child {
                c.terminate_now();
            }
            if let Some(ref cname) = spec.container_name {
                launcher.cleanup_container(cname);
            }
            let _ = fs::remove_file(&req.token_env_file);
            remove_run_lock(&req.oflo_state_dir);
            let _ = drain_guard.restore_now().await;
            return Err(e.to_string());
        }

        let has_real_child = child.is_some();
        let (sse_tx, sse_task) = self.spawn_epoch_sse_subscriber(
            telemetry_url.clone(),
            run_epoch,
            req.oflo_state_dir.clone(),
            req.model_id.clone(),
            req.runtime_mode,
            req.host_pid,
            continuous_enabled,
            has_real_child,
            extra_telemetry_sink.clone(),
            on_terminal_hook.clone(),
        );

        let (sup_stop_tx, sup_stop_rx) = watch::channel(false);
        let sup_wake = Arc::new(tokio::sync::Notify::new());
        let mut resources_opt = Some(ActiveRunResources {
            run_id: req.run_id.clone(),
            run_epoch,
            base_model: req.model_id.clone(),
            workload: normalize_workload(&req.workload),
            trainer_backend: normalize_trainer_backend(&req.trainer_backend),
            hardware_backend: req.hardware_backend,
            runtime_mode: req.runtime_mode,
            telemetry_url: telemetry_url.clone(),
            cluster_token: cluster_token.clone(),
            token_env_file: req.token_env_file.clone(),
            oflo_state_dir: req.oflo_state_dir.clone(),
            log_file: log_file.clone(),
            container_name: spec.container_name.clone(),
            child,
            drain_guard: Some(drain_guard),
            sse_shutdown_tx: Some(sse_tx),
            sse_task: Some(sse_task),
            watchdog_task: None,
            supervisor_stop_tx: Some(sup_stop_tx),
            supervisor_wake: Arc::clone(&sup_wake),
            has_supervised_child: has_real_child,
            continuous_enabled,
        });
        {
            let fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
            if fsm.run_epoch() == run_epoch
                && fsm.state() == ContainerTrainState::Running
                && !fsm.is_cancel_requested()
            {
                *self.active_run.lock().unwrap_or_else(|e| e.into_inner()) = resources_opt.take();
            }
        }
        if let Some(mut aborted) = resources_opt {
            if let Some(tx) = aborted.sse_shutdown_tx.take() {
                let _ = tx.send(true);
            }
            if let Some(task) = aborted.sse_task.take() {
                task.abort();
            }
            if let Some(mut c) = aborted.child.take() {
                c.terminate_now();
            }
            if let Some(cname) = aborted.container_name.take() {
                let l = Arc::clone(&launcher);
                let _ = tokio::task::spawn_blocking(move || l.cleanup_container(&cname)).await;
            }
            let _ = fs::remove_file(&aborted.token_env_file);
            remove_run_lock(&aborted.oflo_state_dir);
            if let Some(dg) = aborted.drain_guard.take() {
                let _ = dg.restore_now().await;
            }
            self.finish_stopped_epoch(run_epoch, "stopped_during_launch");
            return Err("Container training run was stopped during launch.".to_string());
        }

        // Spawn the epoch-fenced continuous background supervisor whenever a real child process
        // was launched OR continuous loop supervision (pause-for-query watcher, self-healing crash
        // recovery, circuit breaker) is enabled.
        if has_real_child || continuous_enabled {
            let orch_wd = Arc::downgrade(self);
            let wd_task = tokio::spawn(run_continuous_supervisor_loop(
                orch_wd,
                run_epoch,
                req,
                cluster_token,
                worker_drain_targets,
                extra_telemetry_sink,
                worker_rewake_hook,
                on_terminal_hook,
                sup_stop_rx,
                sup_wake,
                telemetry_url,
                log_file,
            ));
            if let Some(res) = self
                .active_run
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
            {
                if res.run_epoch == run_epoch {
                    res.watchdog_task = Some(wd_task);
                } else {
                    wd_task.abort();
                }
            } else {
                wd_task.abort();
            }
        }
        Ok((spec, drain_receipt))
    }

    /// Releases active run resources (token env-file, `run-lock.json`, container, and RAII
    /// `InferenceDrainGuard`) once a run reaches a terminal SSE state (`completed` / `failed`).
    pub async fn cleanup_terminal_run_resources(&self, epoch: u64) {
        let res_opt = {
            let mut active = self.active_run.lock().unwrap_or_else(|e| e.into_inner());
            if active.as_ref().is_some_and(|r| r.run_epoch == epoch) {
                active.take()
            } else {
                None
            }
        };
        if let Some(mut res) = res_opt {
            if let Some(tx) = res.supervisor_stop_tx.take() {
                let _ = tx.send(true);
            }
            if let Some(wd) = res.watchdog_task.take() {
                wd.abort();
            }
            if let Some(tx) = res.sse_shutdown_tx.take() {
                let _ = tx.send(true);
            }
            if let Some(task) = res.sse_task.take() {
                task.abort();
            }
            if let Some(mut child) = res.child.take() {
                if child.is_alive() {
                    child.terminate_now();
                }
            }
            if let Some(cname) = res.container_name.take() {
                let launcher = Arc::clone(&self.launcher.lock().unwrap_or_else(|e| e.into_inner()));
                let _ = tokio::task::spawn_blocking(move || launcher.cleanup_container(&cname)).await;
            }
            let _ = fs::remove_file(&res.token_env_file);
            remove_run_lock(&res.oflo_state_dir);
            if let Some(guard) = res.drain_guard.take() {
                let _ = guard.restore_now().await;
            }
        }
    }

    /// Gracefully stops the active container run (`POST :29520/api/v1/stop` -> reap child ->
    /// `docker rm -f` -> clean token env-file & `run-lock.json` -> restore drained inference).
    pub async fn stop_run(&self, reason: &str) -> (bool, Vec<String>) {
        let stop_epoch = {
            let mut fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
            fsm.request_stop(reason)
        };
        let res_opt = self
            .active_run
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if stop_epoch.is_none() && res_opt.is_none() {
            return (false, Vec::new());
        }

        let had_res = res_opt.is_some();
        let mut warnings = Vec::new();
        if let Some(mut res) = res_opt {
            let _ = (
                &res.run_id,
                &res.base_model,
                &res.workload,
                &res.trainer_backend,
                res.hardware_backend,
                res.runtime_mode,
                res.run_epoch,
                &res.log_file,
                res.has_supervised_child,
                res.continuous_enabled,
            );
            // 1. Signal background supervisor immediately so no restart or unpause can race
            if let Some(tx) = res.supervisor_stop_tx.take() {
                let _ = tx.send(true);
            }
            res.supervisor_wake.notify_waiters();
            if let Some(wd) = res.watchdog_task.take() {
                wd.abort();
            }

            // 2. Signal graceful stop to `:29520/api/v1/stop` and allow brief exit grace
            let _ = post_remote_stop(&res.telemetry_url, &res.cluster_token).await;

            // 3. Shut down SSE subscriber cleanly
            if let Some(tx) = res.sse_shutdown_tx.take() {
                let _ = tx.send(true);
            }
            if let Some(task) = res.sse_task.take() {
                task.abort();
            }

            // 4. Wait briefly (~1.5s) for graceful child exit before force-terminating & removing container
            if let Some(mut child) = res.child.take() {
                for _ in 0..15 {
                    if !child.is_alive() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                if child.is_alive() {
                    child.terminate_now();
                }
            }
            if let Some(cname) = res.container_name.take() {
                let launcher = Arc::clone(&self.launcher.lock().unwrap_or_else(|e| e.into_inner()));
                let _ = tokio::task::spawn_blocking(move || launcher.cleanup_container(&cname)).await;
            }

            // 5. Clean up private token env-file, stop-requested.flag & run-lock.json
            let _ = fs::remove_file(&res.token_env_file);
            let _ = fs::remove_file(res.oflo_state_dir.join("stop-requested.flag"));
            remove_run_lock(&res.oflo_state_dir);

            // 5b. Persist terminal training-status.json so /stats & UI never read stale running state
            let done_snap = self.build_supervisor_status_snapshot(
                &res.run_id,
                &res.workload,
                &res.trainer_backend,
                "completed",
                "healthy",
                None,
                None,
            );
            *self
                .latest_telemetry
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(done_snap.clone());
            if let Ok(mut disk) = write_training_status_from_telemetry(
                &res.oflo_state_dir,
                &done_snap,
                &res.base_model,
                res.runtime_mode,
                std::process::id(),
            ) {
                disk.state = "completed".to_string();
                disk.stop_requested = true;
                disk.cluster_training_active = false;
                if let Ok(json) = serde_json::to_string_pretty(&disk) {
                    let _ = write_atomic(
                        &res.oflo_state_dir.join("training-status.json"),
                        &(json + "\n"),
                    );
                }
            }

            // 6. Restore inference on Coordinator & all drained workers
            if let Some(guard) = res.drain_guard.take() {
                warnings.extend(guard.restore_now().await);
            }
        }

        // Only transition Stopping -> Completed here when we owned active_run; if res_opt was None,
        // start_run_with_hooks is still in-flight and will observe Stopping and finalize cleanup.
        if had_res {
            if let Some(epoch) = stop_epoch {
                self.finish_stopped_epoch(epoch, reason);
            }
        }
        (true, warnings)
    }

    fn fail_epoch(&self, epoch: u64, err: &str) {
        {
            let mut fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
            let _ = fsm.transition(epoch, ContainerTrainState::Failed, err);
        }
        let mut meta = self.last_meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.state = ContainerTrainState::Failed;
        meta.cluster_error = Some(err.to_string());
    }

    fn finish_stopped_epoch(&self, epoch: u64, reason: &str) {
        let mut fsm = self.fsm.lock().unwrap_or_else(|e| e.into_inner());
        let _ = fsm.transition(epoch, ContainerTrainState::Completed, reason);
        let mut meta = self.last_meta.lock().unwrap_or_else(|e| e.into_inner());
        meta.state = ContainerTrainState::Completed;
        meta.pause_reason = None;
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_continuous_supervisor_loop(
    orch_wd: std::sync::Weak<ContainerTrainOrchestrator>,
    run_epoch: u64,
    mut launch_req: ContainerLaunchRequest,
    cluster_token: String,
    worker_drain_targets: Vec<WorkerDrainTarget>,
    extra_telemetry_sink: Option<TelemetryCallback>,
    worker_rewake_hook: Option<WorkerRewakeCallback>,
    on_terminal_hook: Option<TerminalCleanupCallback>,
    mut stop_rx: watch::Receiver<bool>,
    wake_notify: Arc<tokio::sync::Notify>,
    telemetry_url: String,
    log_file: PathBuf,
) {
    let pause_file = launch_req
        .loop_config
        .pause_file
        .clone()
        .unwrap_or_else(|| launch_req.oflo_state_dir.join("pause-for-query.json"));
    let stop_file = launch_req
        .loop_config
        .stop_file
        .clone()
        .unwrap_or_else(|| launch_req.oflo_state_dir.join("stop-requested.flag"));
    let workload = normalize_workload(&launch_req.workload);
    let trainer_backend = normalize_trainer_backend(&launch_req.trainer_backend);
    let continuous = launch_req.loop_config.continuous;
    let max_restarts = launch_req.loop_config.max_consecutive_restarts.max(1);
    let mut exited_during_pause = false;
    let mut stop_file_first_seen: Option<std::time::Instant> = None;
    let mut worker_wake_epoch: u32 = 0;

    loop {
        if *stop_rx.borrow() {
            return;
        }
        let Some(orch) = orch_wd.upgrade() else {
            return;
        };

        let (fsm_state, cancel_requested) = {
            let fsm = orch.fsm.lock().unwrap_or_else(|e| e.into_inner());
            if fsm.run_epoch() != run_epoch || fsm.state().is_terminal() {
                return;
            }
            (fsm.state(), fsm.is_cancel_requested())
        };
        if cancel_requested {
            return;
        }

        // 1. Honor external `stop-requested.flag` cleanly (never restart once stop requested)
        if stop_file.is_file() {
            let first = *stop_file_first_seen.get_or_insert_with(std::time::Instant::now);
            let child_alive = {
                let mut active = orch.active_run.lock().unwrap_or_else(|e| e.into_inner());
                active
                    .as_mut()
                    .filter(|r| r.run_epoch == run_epoch)
                    .and_then(|r| r.child.as_mut())
                    .is_some_and(|c| c.is_alive())
            };
            // Give a live Python child up to 4s to checkpoint and exit 0 on --stop-file;
            // if already exited, paused, or grace expired, finalize clean stop immediately.
            if !child_alive
                || fsm_state == ContainerTrainState::Paused
                || first.elapsed() >= Duration::from_secs(4)
            {
                finalize_clean_supervisor_stop(
                    &orch,
                    run_epoch,
                    &launch_req,
                    &workload,
                    &trainer_backend,
                    true,
                    &extra_telemetry_sink,
                    &on_terminal_hook,
                )
                .await;
                return;
            }
        } else {
            stop_file_first_seen = None;
        }

        // 2. Host-side `pause-for-query.json` watcher: coordinate pause + restore InferenceDrainGuard
        if pause_file.is_file() && fsm_state == ContainerTrainState::Running {
            let reason = read_pause_reason_from_file(&pause_file);
            // If Python SSE is actively connected, wait briefly (up to 2s) for Python to finish
            // atomic checkpoint + empty_cache() and emit state="paused" before restoring inference.
            if orch.has_live_sse_for_epoch(run_epoch) {
                let ack_deadline = std::time::Instant::now() + Duration::from_secs(2);
                while std::time::Instant::now() < ack_deadline {
                    if *stop_rx.borrow() || !pause_file.is_file() {
                        break;
                    }
                    let sse_paused = orch
                        .latest_telemetry
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .is_some_and(|t| t.state.eq_ignore_ascii_case("paused"));
                    if sse_paused {
                        break;
                    }
                    tokio::select! {
                        _ = stop_rx.changed() => { if *stop_rx.borrow() { return; } }
                        _ = wake_notify.notified() => {}
                        _ = tokio::time::sleep(Duration::from_millis(25)) => {}
                    }
                }
            }
            if *stop_rx.borrow() {
                return;
            }
            if pause_file.is_file() {
                let transitioned = {
                    let mut fsm = orch.fsm.lock().unwrap_or_else(|e| e.into_inner());
                    fsm.transition(run_epoch, ContainerTrainState::Paused, &reason)
                        .is_ok()
                };
                if transitioned {
                    {
                        let mut meta = orch.last_meta.lock().unwrap_or_else(|e| e.into_inner());
                        meta.state = ContainerTrainState::Paused;
                        meta.loop_health = "paused".to_string();
                        meta.pause_reason = Some(reason.clone());
                    }
                    // Restore InferenceDrainGuard immediately so live user query reclaims GPU!
                    let guard_opt = {
                        let mut active = orch.active_run.lock().unwrap_or_else(|e| e.into_inner());
                        active
                            .as_mut()
                            .filter(|r| r.run_epoch == run_epoch)
                            .and_then(|r| r.drain_guard.take())
                    };
                    if let Some(guard) = guard_opt {
                        let _ = guard.restore_now().await;
                    }
                    let paused_snap = orch.build_supervisor_status_snapshot(
                        &launch_req.run_id,
                        &workload,
                        &trainer_backend,
                        "paused",
                        "paused",
                        Some(reason),
                        None,
                    );
                    *orch
                        .latest_telemetry
                        .lock()
                        .unwrap_or_else(|e| e.into_inner()) = Some(paused_snap.clone());
                    let _ = write_training_status_from_telemetry(
                        &launch_req.oflo_state_dir,
                        &paused_snap,
                        &launch_req.model_id,
                        launch_req.runtime_mode,
                        launch_req.host_pid,
                    );
                    if let Some(ref sink) = extra_telemetry_sink {
                        sink(run_epoch, paused_snap);
                    }
                }
            }
            continue;
        }

        // 3. Unpause once `pause-for-query.json` is cleared: re-drain inference -> resume / relaunch
        if !pause_file.is_file() && fsm_state == ContainerTrainState::Paused {
            let drain_trans = {
                let mut fsm = orch.fsm.lock().unwrap_or_else(|e| e.into_inner());
                fsm.transition(
                    run_epoch,
                    ContainerTrainState::DrainingInference,
                    "pause_cleared_redraining_inference",
                )
            };
            if drain_trans.is_err() {
                continue;
            }
            let drain_hooks =
                Arc::clone(&orch.drain_hooks.lock().unwrap_or_else(|e| e.into_inner()));
            let (receipt, new_guard) =
                drain_cluster_inference_before_launch(drain_hooks, worker_drain_targets.clone())
                    .await;
            let new_guard = Arc::new(new_guard);
            *orch
                .last_drain_receipt
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(receipt.clone());

            if *stop_rx.borrow() {
                let _ = new_guard.restore_now().await;
                return;
            }

            if !receipt.all_ok && (launch_req.require_cluster || !receipt.coordinator_drain.ok) {
                let _ = new_guard.restore_now().await;
                let err_msg = format!(
                    "Failed re-draining inference after pause-for-query cleared: {}",
                    receipt
                        .coordinator_drain
                        .error
                        .unwrap_or_else(|| "remote worker drain failed".to_string())
                );
                trip_circuit_breaker_or_fail(
                    &orch,
                    run_epoch,
                    &launch_req,
                    &workload,
                    &trainer_backend,
                    &err_msg,
                    "failed",
                    &extra_telemetry_sink,
                    &on_terminal_hook,
                )
                .await;
                return;
            }

            let stored = {
                let mut active = orch.active_run.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(res) = active.as_mut().filter(|r| r.run_epoch == run_epoch) {
                    res.drain_guard = Some(Arc::clone(&new_guard));
                    true
                } else {
                    false
                }
            };
            if !stored {
                let _ = new_guard.restore_now().await;
                return;
            }

            if exited_during_pause {
                exited_during_pause = false;
                worker_wake_epoch = worker_wake_epoch.saturating_add(1);
                if let Some(ref rewake) = worker_rewake_hook {
                    rewake(&launch_req.run_id, worker_wake_epoch);
                }
                launch_req.loop_config.resume_path = Some(resolve_resume_checkpoint_path(
                    &launch_req.output_dir,
                    launch_req.loop_config.resume_path.as_deref(),
                ));
                if let Err(relaunch_err) = relaunch_after_recovery(
                    &orch,
                    run_epoch,
                    &launch_req,
                    &cluster_token,
                    &telemetry_url,
                    &log_file,
                    continuous,
                    &extra_telemetry_sink,
                    &on_terminal_hook,
                ) {
                    let _ = fs::write(&log_file, format!("{relaunch_err}\n"));
                    // Fall through on next loop iteration to count as crash/retry.
                }
            } else {
                if !worker_drain_targets.is_empty() {
                    if let Some(ref rewake) = worker_rewake_hook {
                        // In-place unpause: keep worker_wake_epoch unchanged so live paused worker
                        // containers remain connected while any stopped workers still rejoin!
                        rewake(&launch_req.run_id, worker_wake_epoch);
                    }
                }
                let _ = orch
                    .fsm
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .transition(
                        run_epoch,
                        ContainerTrainState::Running,
                        "pause_cleared_resumed",
                    );
                {
                    let mut meta = orch.last_meta.lock().unwrap_or_else(|e| e.into_inner());
                    meta.state = ContainerTrainState::Running;
                    meta.loop_health = "healthy".to_string();
                    meta.pause_reason = None;
                }
                let resumed_snap = orch.build_supervisor_status_snapshot(
                    &launch_req.run_id,
                    &workload,
                    &trainer_backend,
                    "running",
                    "healthy",
                    None,
                    None,
                );
                *orch
                    .latest_telemetry
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = Some(resumed_snap.clone());
                let _ = write_training_status_from_telemetry(
                    &launch_req.oflo_state_dir,
                    &resumed_snap,
                    &launch_req.model_id,
                    launch_req.runtime_mode,
                    launch_req.host_pid,
                );
                if let Some(ref sink) = extra_telemetry_sink {
                    sink(run_epoch, resumed_snap);
                }
            }
            continue;
        }

        // 4. Inspect supervised child liveness (if a real child process was spawned)
        enum ChildCheck {
            NoChild,
            Alive,
            Exited {
                exit_code: Option<i32>,
                container_name: Option<String>,
                sse_tx: Option<watch::Sender<bool>>,
                sse_task: Option<tokio::task::JoinHandle<()>>,
            },
        }
        let child_check = {
            let mut active = orch.active_run.lock().unwrap_or_else(|e| e.into_inner());
            match active.as_mut().filter(|r| r.run_epoch == run_epoch) {
                Some(res) => match res.child.as_mut() {
                    None => {
                        if res.has_supervised_child && !exited_during_pause {
                            // Launch failed on a previous recovery retry; treat as immediate exit.
                            ChildCheck::Exited {
                                exit_code: Some(1),
                                container_name: res.container_name.take(),
                                sse_tx: res.sse_shutdown_tx.take(),
                                sse_task: res.sse_task.take(),
                            }
                        } else {
                            ChildCheck::NoChild
                        }
                    }
                    Some(c) => {
                        if c.is_alive() {
                            ChildCheck::Alive
                        } else {
                            let code = c.try_exit_code().flatten();
                            res.child = None;
                            ChildCheck::Exited {
                                exit_code: code,
                                container_name: res.container_name.take(),
                                sse_tx: res.sse_shutdown_tx.take(),
                                sse_task: res.sse_task.take(),
                            }
                        }
                    }
                },
                None => return,
            }
        };

        match child_check {
            ChildCheck::NoChild | ChildCheck::Alive => {
                tokio::select! {
                    _ = stop_rx.changed() => { if *stop_rx.borrow() { return; } }
                    _ = wake_notify.notified() => {}
                    _ = tokio::time::sleep(Duration::from_millis(50)) => {}
                }
                continue;
            }
            ChildCheck::Exited {
                exit_code,
                container_name,
                sse_tx,
                sse_task,
            } => {
                // Tear down stale SSE subscriber, zombie container, and stale run-lock.json
                if let Some(tx) = sse_tx {
                    let _ = tx.send(true);
                }
                if let Some(task) = sse_task {
                    task.abort();
                }
                if let Some(ref cname) = container_name {
                    let launcher =
                        Arc::clone(&orch.launcher.lock().unwrap_or_else(|e| e.into_inner()));
                    launcher.cleanup_container(cname);
                }
                remove_run_lock(&launch_req.oflo_state_dir);

                if fsm_state == ContainerTrainState::Paused {
                    exited_during_pause = true;
                    continue;
                }

                // Check whether the exit was an intentional clean stop / completion
                let stop_flag_present = stop_file.is_file()
                    || orch
                        .fsm
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_cancel_requested();
                let sse_completed = orch
                    .latest_telemetry
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .is_some_and(|t| t.state.eq_ignore_ascii_case("completed"));
                let completed_rounds_now = orch
                    .last_meta
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .completed_rounds;
                let max_rounds_done = continuous
                    && launch_req.loop_config.max_rounds > 0
                    && completed_rounds_now >= launch_req.loop_config.max_rounds;
                let clean_finite_exit = !continuous && exit_code == Some(0);

                if stop_flag_present || sse_completed || max_rounds_done || clean_finite_exit {
                    finalize_clean_supervisor_stop(
                        &orch,
                        run_epoch,
                        &launch_req,
                        &workload,
                        &trainer_backend,
                        stop_flag_present,
                        &extra_telemetry_sink,
                        &on_terminal_hook,
                    )
                    .await;
                    return;
                }

                // Unexpected crash exit! Capture stderr tail.
                let tail = read_log_tail_lines(&log_file, 15);

                // Finite single-shot mode: fail immediately, clean up, and restore inference.
                if !continuous {
                    let err_msg = if tail.is_empty() {
                        format!(
                            "Container training process ({:?}) exited unexpectedly with no log output.",
                            launch_req.runtime_mode
                        )
                    } else {
                        format!("Container training process exited unexpectedly: {tail}")
                    };
                    trip_circuit_breaker_or_fail(
                        &orch,
                        run_epoch,
                        &launch_req,
                        &workload,
                        &trainer_backend,
                        &err_msg,
                        "failed",
                        &extra_telemetry_sink,
                        &on_terminal_hook,
                    )
                    .await;
                    return;
                }

                // Continuous self-healing mode: increment failure/restart counters & check circuit breaker
                let py_circuit_open = exit_code == Some(6)
                    || orch
                        .latest_telemetry
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .is_some_and(|t| t.loop_health.eq_ignore_ascii_case("circuit_open"));

                let (consecutive_failures, restart_count) = {
                    let mut meta = orch.last_meta.lock().unwrap_or_else(|e| e.into_inner());
                    meta.consecutive_failures = meta.consecutive_failures.saturating_add(1);
                    meta.restart_count = meta.restart_count.saturating_add(1);
                    (meta.consecutive_failures, meta.restart_count)
                };

                if consecutive_failures >= max_restarts || py_circuit_open {
                    let err_msg = format!(
                        "Circuit breaker OPEN (loopHealth=circuit_open): container training failed {consecutive_failures}/{max_restarts} consecutive times (restarts={restart_count}). Drained inference restored on coordinator and workers. Last stderr tail: {}",
                        if tail.is_empty() {
                            "<no stderr output>"
                        } else {
                            &tail
                        }
                    );
                    trip_circuit_breaker_or_fail(
                        &orch,
                        run_epoch,
                        &launch_req,
                        &workload,
                        &trainer_backend,
                        &err_msg,
                        "circuit_open",
                        &extra_telemetry_sink,
                        &on_terminal_hook,
                    )
                    .await;
                    return;
                }

                // Self-healing crash recovery: set loop_health = "recovering", capture stderr tail
                // into clusterError, sleep bounded exponential backoff, re-wake paired workers, and
                // relaunch with --resume from the last atomic committed checkpoint!
                let delay_ms = compute_restart_backoff_ms(
                    consecutive_failures,
                    launch_req.loop_config.restart_backoff_base_ms,
                    launch_req.loop_config.restart_backoff_max_ms,
                );
                let recover_err = format!(
                    "Container training exited unexpectedly (failure {consecutive_failures}/{max_restarts}, restart #{restart_count}); recovering in {delay_ms}ms with --resume from atomic checkpoint. Stderr tail: {}",
                    if tail.is_empty() {
                        "<no stderr output>"
                    } else {
                        &tail
                    }
                );
                {
                    let mut fsm = orch.fsm.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = fsm.transition(
                        run_epoch,
                        ContainerTrainState::Recovering,
                        &recover_err,
                    );
                }
                {
                    let mut meta = orch.last_meta.lock().unwrap_or_else(|e| e.into_inner());
                    meta.state = ContainerTrainState::Recovering;
                    meta.loop_health = "recovering".to_string();
                    meta.cluster_error = Some(recover_err.clone());
                }
                let rec_snap = orch.build_supervisor_status_snapshot(
                    &launch_req.run_id,
                    &workload,
                    &trainer_backend,
                    "recovering",
                    "recovering",
                    None,
                    Some(recover_err),
                );
                *orch
                    .latest_telemetry
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = Some(rec_snap.clone());
                let _ = write_training_status_from_telemetry(
                    &launch_req.oflo_state_dir,
                    &rec_snap,
                    &launch_req.model_id,
                    launch_req.runtime_mode,
                    launch_req.host_pid,
                );
                if let Some(ref sink) = extra_telemetry_sink {
                    sink(run_epoch, rec_snap);
                }

                // Interruptible bounded exponential backoff sleep (honors stop & pause-for-query!)
                let backoff_deadline =
                    std::time::Instant::now() + Duration::from_millis(delay_ms);
                while std::time::Instant::now() < backoff_deadline {
                    if *stop_rx.borrow() {
                        return;
                    }
                    if stop_file.is_file() {
                        finalize_clean_supervisor_stop(
                            &orch,
                            run_epoch,
                            &launch_req,
                            &workload,
                            &trainer_backend,
                            true,
                            &extra_telemetry_sink,
                            &on_terminal_hook,
                        )
                        .await;
                        return;
                    }
                    if pause_file.is_file() {
                        // Immediately hand GPU back to live query even during recovery backoff!
                        let reason = read_pause_reason_from_file(&pause_file);
                        let _ = orch
                            .fsm
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .transition(run_epoch, ContainerTrainState::Paused, &reason);
                        {
                            let mut meta =
                                orch.last_meta.lock().unwrap_or_else(|e| e.into_inner());
                            meta.state = ContainerTrainState::Paused;
                            meta.loop_health = "paused".to_string();
                            meta.pause_reason = Some(reason);
                        }
                        let guard_opt = {
                            let mut active =
                                orch.active_run.lock().unwrap_or_else(|e| e.into_inner());
                            active
                                .as_mut()
                                .filter(|r| r.run_epoch == run_epoch)
                                .and_then(|r| r.drain_guard.take())
                        };
                        if let Some(guard) = guard_opt {
                            let _ = guard.restore_now().await;
                        }
                        exited_during_pause = true;
                        break;
                    }
                    let rem = backoff_deadline.saturating_duration_since(std::time::Instant::now());
                    tokio::select! {
                        _ = stop_rx.changed() => { if *stop_rx.borrow() { return; } }
                        _ = wake_notify.notified() => {}
                        _ = tokio::time::sleep(rem.min(Duration::from_millis(50))) => {}
                    }
                }

                if exited_during_pause {
                    continue;
                }
                if *stop_rx.borrow() {
                    return;
                }
                if stop_file.is_file() {
                    finalize_clean_supervisor_stop(
                        &orch,
                        run_epoch,
                        &launch_req,
                        &workload,
                        &trainer_backend,
                        true,
                        &extra_telemetry_sink,
                        &on_terminal_hook,
                    )
                    .await;
                    return;
                }

                // Re-wake paired remote workers (`ContainerTrainWorker`) before relaunching coordinator
                worker_wake_epoch = worker_wake_epoch.max(restart_count);
                if let Some(ref rewake) = worker_rewake_hook {
                    rewake(&launch_req.run_id, worker_wake_epoch);
                }

                // Relaunch with --resume from last atomic committed checkpoint
                launch_req.loop_config.resume_path = Some(resolve_resume_checkpoint_path(
                    &launch_req.output_dir,
                    launch_req.loop_config.resume_path.as_deref(),
                ));
                if let Err(relaunch_err) = relaunch_after_recovery(
                    &orch,
                    run_epoch,
                    &launch_req,
                    &cluster_token,
                    &telemetry_url,
                    &log_file,
                    continuous,
                    &extra_telemetry_sink,
                    &on_terminal_hook,
                ) {
                    let _ = fs::write(&log_file, format!("{relaunch_err}\n"));
                    // Next iteration sees child == None with has_supervised_child == true and
                    // counts this launch failure toward the circuit breaker cleanly.
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn relaunch_after_recovery(
    orch: &Arc<ContainerTrainOrchestrator>,
    run_epoch: u64,
    launch_req: &ContainerLaunchRequest,
    cluster_token: &str,
    telemetry_url: &str,
    log_file: &Path,
    continuous: bool,
    extra_telemetry_sink: &Option<TelemetryCallback>,
    on_terminal_hook: &Option<TerminalCleanupCallback>,
) -> Result<(), String> {
    write_private_token_env_file(&launch_req.token_env_file, cluster_token)
        .map_err(|e| format!("Failed refreshing token env-file on restart: {e}"))?;
    let lock = ContainerRunLock {
        pid: launch_req.host_pid,
        run_id: launch_req.run_id.clone(),
        started_utc: Utc::now().to_rfc3339(),
        mode: launch_req.runtime_mode.as_str().to_string(),
    };
    write_run_lock_atomic(&launch_req.oflo_state_dir, &lock)
        .map_err(|e| format!("Failed writing run-lock.json on restart: {e}"))?;

    {
        let mut fsm = orch.fsm.lock().unwrap_or_else(|e| e.into_inner());
        fsm.transition(
            run_epoch,
            ContainerTrainState::Launching,
            "recovering_relaunch_with_resume",
        )
        .map_err(|e| e.to_string())?;
    }

    let spec = build_container_launch_spec(launch_req);
    let launcher = Arc::clone(&orch.launcher.lock().unwrap_or_else(|e| e.into_inner()));
    let new_child = match launcher.launch(&spec, log_file) {
        Ok(c) => c,
        Err(err) => {
            remove_run_lock(&launch_req.oflo_state_dir);
            return Err(err);
        }
    };

    {
        let mut fsm = orch.fsm.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = fsm.transition(
            run_epoch,
            ContainerTrainState::Running,
            "recovered_relaunched",
        ) {
            if let Some(mut c) = new_child {
                c.terminate_now();
            }
            if let Some(ref cname) = spec.container_name {
                launcher.cleanup_container(cname);
            }
            remove_run_lock(&launch_req.oflo_state_dir);
            return Err(e.to_string());
        }
    }

    let (sse_tx, sse_task) = orch.spawn_epoch_sse_subscriber(
        telemetry_url.to_string(),
        run_epoch,
        launch_req.oflo_state_dir.clone(),
        launch_req.model_id.clone(),
        launch_req.runtime_mode,
        launch_req.host_pid,
        continuous,
        new_child.is_some(),
        extra_telemetry_sink.clone(),
        on_terminal_hook.clone(),
    );

    let mut active = orch.active_run.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(res) = active.as_mut().filter(|r| r.run_epoch == run_epoch) {
        res.child = new_child;
        res.container_name = spec.container_name;
        res.sse_shutdown_tx = Some(sse_tx);
        res.sse_task = Some(sse_task);
    } else {
        let _ = sse_tx.send(true);
        sse_task.abort();
        if let Some(mut c) = new_child {
            c.terminate_now();
        }
        if let Some(ref cname) = spec.container_name {
            launcher.cleanup_container(cname);
        }
        remove_run_lock(&launch_req.oflo_state_dir);
        return Err("Run stopped concurrently during recovery relaunch".to_string());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn finalize_clean_supervisor_stop(
    orch: &Arc<ContainerTrainOrchestrator>,
    run_epoch: u64,
    launch_req: &ContainerLaunchRequest,
    workload: &str,
    trainer_backend: &str,
    stop_requested: bool,
    extra_telemetry_sink: &Option<TelemetryCallback>,
    on_terminal_hook: &Option<TerminalCleanupCallback>,
) {
    let res_opt = {
        let mut active = orch.active_run.lock().unwrap_or_else(|e| e.into_inner());
        if active.as_ref().is_some_and(|r| r.run_epoch == run_epoch) {
            active.take()
        } else {
            None
        }
    };
    if let Some(mut res) = res_opt {
        if let Some(tx) = res.sse_shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(task) = res.sse_task.take() {
            task.abort();
        }
        if let Some(mut c) = res.child.take() {
            if c.is_alive() {
                c.terminate_now();
            }
        }
        if let Some(ref cname) = res.container_name {
            let launcher = Arc::clone(&orch.launcher.lock().unwrap_or_else(|e| e.into_inner()));
            launcher.cleanup_container(cname);
        }
        let _ = fs::remove_file(&res.token_env_file);
        remove_run_lock(&res.oflo_state_dir);
        if let Some(guard) = res.drain_guard.take() {
            let _ = guard.restore_now().await;
        }
    }

    let already_terminal = {
        let fsm = orch.fsm.lock().unwrap_or_else(|e| e.into_inner());
        fsm.run_epoch() != run_epoch || fsm.state().is_terminal()
    };
    if !already_terminal {
        orch.finish_stopped_epoch(
            run_epoch,
            if stop_requested {
                "stop_file_requested"
            } else {
                "completed_cleanly"
            },
        );
        let done_snap = orch.build_supervisor_status_snapshot(
            &launch_req.run_id,
            workload,
            trainer_backend,
            "completed",
            "healthy",
            None,
            None,
        );
        *orch
            .latest_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(done_snap.clone());
        if let Ok(mut disk) = write_training_status_from_telemetry(
            &launch_req.oflo_state_dir,
            &done_snap,
            &launch_req.model_id,
            launch_req.runtime_mode,
            launch_req.host_pid,
        ) {
            if stop_requested {
                disk.stop_requested = true;
                disk.cluster_training_active = false;
                if let Ok(json) = serde_json::to_string_pretty(&disk) {
                    let _ = write_atomic(
                        &launch_req.oflo_state_dir.join("training-status.json"),
                        &(json + "\n"),
                    );
                }
                let stop_flag = launch_req
                    .loop_config
                    .stop_file
                    .clone()
                    .unwrap_or_else(|| launch_req.oflo_state_dir.join("stop-requested.flag"));
                let _ = fs::remove_file(&stop_flag);
            }
        }
        if let Some(ref sink) = extra_telemetry_sink {
            sink(run_epoch, done_snap);
        }
        if let Some(ref hook) = on_terminal_hook {
            hook(run_epoch, ContainerTrainState::Completed, None);
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn trip_circuit_breaker_or_fail(
    orch: &Arc<ContainerTrainOrchestrator>,
    run_epoch: u64,
    launch_req: &ContainerLaunchRequest,
    workload: &str,
    trainer_backend: &str,
    err_msg: &str,
    loop_health: &str,
    extra_telemetry_sink: &Option<TelemetryCallback>,
    on_terminal_hook: &Option<TerminalCleanupCallback>,
) {
    let res_opt = {
        let mut active = orch.active_run.lock().unwrap_or_else(|e| e.into_inner());
        if active.as_ref().is_some_and(|r| r.run_epoch == run_epoch) {
            active.take()
        } else {
            None
        }
    };
    if let Some(mut res) = res_opt {
        if let Some(tx) = res.sse_shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(task) = res.sse_task.take() {
            task.abort();
        }
        if let Some(mut c) = res.child.take() {
            if c.is_alive() {
                c.terminate_now();
            }
        }
        if let Some(ref cname) = res.container_name {
            let launcher = Arc::clone(&orch.launcher.lock().unwrap_or_else(|e| e.into_inner()));
            launcher.cleanup_container(cname);
        }
        let _ = fs::remove_file(&res.token_env_file);
        remove_run_lock(&res.oflo_state_dir);
        if let Some(guard) = res.drain_guard.take() {
            let _ = guard.restore_now().await;
        }
    } else {
        let _ = fs::remove_file(&launch_req.token_env_file);
        remove_run_lock(&launch_req.oflo_state_dir);
    }

    let already_terminal = {
        let fsm = orch.fsm.lock().unwrap_or_else(|e| e.into_inner());
        fsm.run_epoch() != run_epoch || fsm.state().is_terminal()
    };
    if !already_terminal {
        orch.fail_epoch(run_epoch, err_msg);
        {
            let mut meta = orch.last_meta.lock().unwrap_or_else(|e| e.into_inner());
            meta.loop_health = loop_health.to_string();
            meta.pause_reason = None;
            meta.cluster_error = Some(err_msg.to_string());
        }
        let failed_snap = orch.build_supervisor_status_snapshot(
            &launch_req.run_id,
            workload,
            trainer_backend,
            "failed",
            loop_health,
            None,
            Some(err_msg.to_string()),
        );
        *orch
            .latest_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(failed_snap.clone());
        let _ = write_training_status_from_telemetry(
            &launch_req.oflo_state_dir,
            &failed_snap,
            &launch_req.model_id,
            launch_req.runtime_mode,
            launch_req.host_pid,
        );
        if let Some(ref sink) = extra_telemetry_sink {
            sink(run_epoch, failed_snap);
        }
        if let Some(ref hook) = on_terminal_hook {
            hook(
                run_epoch,
                ContainerTrainState::Failed,
                Some(err_msg.to_string()),
            );
        }
    }
}

// ============================================================================
// Unit & Concurrency / State-Machine Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::sse::{Event, KeepAlive, Sse};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use std::convert::Infallible;
    use std::net::Ipv4Addr;
    use tempfile::TempDir;

    #[test]
    fn hardware_vendor_classifier_and_runtime_matrix_cover_all_backends_and_oses() {
        assert_eq!(classify_gpu_vendor_name("NVIDIA GeForce RTX 5080"), HardwareBackend::Cuda);
        assert_eq!(classify_gpu_vendor_name("RTX PRO 4000 Blackwell"), HardwareBackend::Cuda);
        assert_eq!(classify_gpu_vendor_name("AMD Radeon RX 7900 XTX"), HardwareBackend::Rocm);
        assert_eq!(classify_gpu_vendor_name("AMD Instinct MI300X"), HardwareBackend::Rocm);
        assert_eq!(classify_gpu_vendor_name("Intel Arc A770"), HardwareBackend::Xpu);
        assert_eq!(classify_gpu_vendor_name("Apple M4 Max"), HardwareBackend::Mps);
        assert_eq!(classify_gpu_vendor_name("Generic CPU"), HardwareBackend::Cpu);

        // Windows + CUDA + Docker -> DockerNat + --gpus all
        let (mode, flags, reason) =
            select_runtime_mode("windows", HardwareBackend::Cuda, true, true, true, false);
        assert_eq!(mode, ContainerRuntimeMode::DockerNat);
        assert_eq!(flags, vec!["--gpus", "all"]);
        assert!(reason.is_none());

        // Linux + ROCm + Docker -> DockerHost + /dev/kfd + /dev/dri
        let (mode, flags, reason) =
            select_runtime_mode("linux", HardwareBackend::Rocm, true, true, true, false);
        assert_eq!(mode, ContainerRuntimeMode::DockerHost);
        assert!(flags.contains(&"--device=/dev/kfd".to_string()));
        assert!(flags.contains(&"--device=/dev/dri".to_string()));
        assert!(reason.is_none());

        // macOS + MPS -> always Native fallback even if Docker is installed
        let (mode, flags, reason) =
            select_runtime_mode("macos", HardwareBackend::Mps, true, false, false, false);
        assert_eq!(mode, ContainerRuntimeMode::Native);
        assert!(flags.is_empty());
        assert!(reason.unwrap().contains("MPS"));

        // Docker unavailable -> Native fallback
        let (mode, _, reason) =
            select_runtime_mode("windows", HardwareBackend::Cuda, false, false, false, false);
        assert_eq!(mode, ContainerRuntimeMode::Native);
        assert!(reason.unwrap().contains("Docker daemon"));
    }

    #[test]
    fn physical_nic_ranking_prefers_direct_ethernet_over_lan_over_wifi_and_strips_virtual_vpn() {
        let mk = |ip: [u8; 4], lc: LinkClass, speed: u64, name: &str, desc: &str| ClusterLanInterface {
            iface: lan_policy::LocalLanInterface {
                address: Ipv4Addr::from(ip),
                broadcast: Ipv4Addr::new(ip[0], ip[1], ip[2], 255),
                link_class: lc,
                link_speed_mbps: speed,
            },
            adapter_name: name.to_string(),
            description: desc.to_string(),
            is_link_local: ip[0] == 169 && ip[1] == 254,
        };

        let ifaces = vec![
            mk([100, 64, 1, 5], LinkClass::WiredEthernet, 1000, "Tailscale", "Tailscale Tunnel"),
            mk([172, 17, 0, 1], LinkClass::WiredEthernet, 10000, "docker0", "Docker Bridge"),
            mk([172, 24, 16, 1], LinkClass::WiredEthernet, 10000, "vEthernet (WSL)", "Hyper-V Virtual Ethernet"),
            mk([192, 168, 1, 50], LinkClass::Wifi, 866, "Wi-Fi", "Intel Wi-Fi 6E"),
            mk([192, 168, 1, 20], LinkClass::WiredEthernet, 1000, "Ethernet", "Realtek PCIe GbE"),
            mk([169, 254, 42, 10], LinkClass::WiredEthernet, 2500, "Ethernet 2", "Intel I225-V 2.5GbE"),
            mk([169, 254, 99, 5], LinkClass::Wifi, 866, "Wi-Fi 2", "Bogus WiFi APIPA"),
        ];

        let ranked = rank_physical_nics_from(&ifaces);
        assert_eq!(ranked.len(), 3, "Expected only 3 physical NICs, got {ranked:?}");
        assert_eq!(ranked[0].ip, "169.254.42.10");
        assert_eq!(ranked[0].link_class, PhysicalLinkRank::DirectEthernet);
        assert_eq!(ranked[1].ip, "192.168.1.20");
        assert_eq!(ranked[1].link_class, PhysicalLinkRank::LanEthernet);
        assert_eq!(ranked[2].ip, "192.168.1.50");
        assert_eq!(ranked[2].link_class, PhysicalLinkRank::Wifi);
    }

    #[test]
    fn firewall_parsers_detect_missing_public_profile_on_windows_and_check_linux_ufw() {
        let win_private_only = "\
Rule Name:                            Oflo Train
Enabled:                              Yes
Direction:                            In
Profiles:                             Private
Action:                               Allow
Protocol:                             TCP
LocalPort:                            29500-29520
";
        let rep = evaluate_windows_firewall_rules(win_private_only, &[29500, 29510, 29520]);
        assert!(!rep.ok, "Private-only rule MUST fail because Direct Ethernet uses Public profile");
        assert_eq!(rep.checked_ports.len(), 3);
        assert!(rep.checked_ports.iter().all(|p| p.private_profile_allowed == Some(true)));
        assert!(rep.checked_ports.iter().all(|p| p.public_profile_allowed == Some(false)));
        assert_eq!(rep.remediation_commands.len(), 3);

        let win_both = "\
Rule Name:                            Oflo Train Both
Enabled:                              Yes
Direction:                            In
Profiles:                             Private,Public
Action:                               Allow
Protocol:                             TCP
LocalPort:                            29500,29510,29520
";
        let rep_ok = evaluate_windows_firewall_rules(win_both, &[29500, 29510, 29520]);
        assert!(rep_ok.ok);
        assert!(rep_ok.warnings.is_empty());

        let ufw_ok = evaluate_linux_ufw_output(
            "Status: active\n29500:29520/tcp ALLOW Anywhere\n",
            &[29500, 29510, 29520],
        );
        assert!(ufw_ok.ok);

        let ufw_missing = evaluate_linux_ufw_output(
            "Status: active\n22/tcp ALLOW Anywhere\n",
            &[29500, 29510, 29520],
        );
        assert!(!ufw_missing.ok);
        assert_eq!(ufw_missing.remediation_commands.len(), 3);
    }

    #[test]
    fn launch_spec_enforces_fixed_ports_env_file_secret_and_outbound_only_n2_workers() {
        let tmp = TempDir::new().unwrap();
        let token_file = tmp.path().join("cluster.env");
        let secret = "deadbeef0123456789abcdef01234567";
        write_private_token_env_file(&token_file, secret).unwrap();

        // Coordinator Docker NAT spec
        let coord_req = ContainerLaunchRequest {
            run_id: "run-42".into(),
            role: ContainerLaunchRole::Coordinator,
            node_id: "coord-0".into(),
            model_id: "Qwen/Qwen2.5-7B-Instruct".into(),
            workload: "grpo".into(),
            trainer_backend: "llama-factory".into(),
            parallelism_mode: "pipelineModelParallel".into(),
            expected_nodes: 2,
            require_cluster: true,
            allow_degraded: true, // MUST be suppressed because require_cluster=true!
            advertise_ip: "169.254.42.10".into(),
            coordinator_endpoint: None,
            control_port: 29500,
            tensor_port: 29510,
            telemetry_port: 29520,
            host_pid: 4242,
            token_env_file: token_file.clone(),
            oflo_state_dir: tmp.path().join("state"),
            hf_cache_dir: tmp.path().join("hf"),
            output_dir: tmp.path().join("out"),
            dataset_path: None,
            reward_plugin: Some("math_exact".into()),
            steps: Some(20),
            max_seq_len: Some(2048),
            diloco_sync_steps: None,
            hardware_backend: HardwareBackend::Cuda,
            runtime_mode: ContainerRuntimeMode::DockerNat,
            image_tag: DEFAULT_IMAGE_CUDA.into(),
            training_cluster_src_dir: None,
            native_python_exe: None,
            loop_config: ContainerTrainLaunchConfig::finite(),
        };
        let coord_spec = build_container_launch_spec(&coord_req);
        assert_eq!(coord_spec.program, "docker");
        assert_eq!(coord_spec.published_ports, vec![29500, 29510, 29520]);
        assert!(coord_spec.args.contains(&"--gpus".to_string()));
        assert!(coord_spec.args.contains(&"--env-file".to_string()));
        assert!(coord_spec.args.contains(&"--host-pid".to_string()));
        assert!(coord_spec.args.contains(&"4242".to_string()));
        assert!(coord_spec.args.contains(&"llama_factory".to_string()));
        assert!(coord_spec.args.contains(&"pipeline_1f1b".to_string()));
        assert!(!coord_spec.args.contains(&"--allow-degraded".to_string()));
        assert!(
            !coord_spec.args.iter().any(|a| a.contains(secret)),
            "Raw cluster secret MUST NEVER appear on CLI argv!"
        );

        // N=2 Worker Docker NAT spec -> ZERO inbound published ports!
        let mut worker_n2 = coord_req.clone();
        worker_n2.role = ContainerLaunchRole::Worker;
        worker_n2.node_id = "worker-1".into();
        worker_n2.coordinator_endpoint = Some("169.254.42.10:29500".into());
        let w2_spec = build_container_launch_spec(&worker_n2);
        assert!(w2_spec.published_ports.is_empty());
        assert!(!w2_spec.args.contains(&"-p".to_string()));

        // N=3 Pipeline Worker Docker NAT spec -> publishes ONLY :29510!
        let mut worker_n3 = worker_n2.clone();
        worker_n3.expected_nodes = 3;
        let w3_spec = build_container_launch_spec(&worker_n3);
        assert_eq!(w3_spec.published_ports, vec![29510]);
        assert!(w3_spec.args.contains(&"29510:29510".to_string()));
    }

    #[test]
    fn fsm_enforces_drain_before_launch_double_start_rejection_and_stale_epoch_fencing() {
        let mut fsm = ContainerTrainFsm::new();
        assert_eq!(fsm.state(), ContainerTrainState::Idle);

        let ep1 = fsm.begin_run("run-1").expect("begin run-1");
        assert_eq!(ep1, 1);
        assert_eq!(fsm.state(), ContainerTrainState::Preflight);

        // Double start MUST fail
        assert!(matches!(
            fsm.begin_run("run-2"),
            Err(FsmTransitionError::AlreadyActive { .. })
        ));

        // Skipping DrainingInference directly to Launching MUST be rejected!
        assert!(matches!(
            fsm.transition(ep1, ContainerTrainState::Launching, "skip_drain"),
            Err(FsmTransitionError::IllegalTransition {
                from: ContainerTrainState::Preflight,
                to: ContainerTrainState::Launching
            })
        ));

        // Legal sequence: Preflight -> DrainingInference -> Launching -> Running -> Completed
        fsm.transition(ep1, ContainerTrainState::DrainingInference, "drain")
            .unwrap();
        fsm.transition(ep1, ContainerTrainState::Launching, "launch")
            .unwrap();
        fsm.transition(ep1, ContainerTrainState::Running, "running")
            .unwrap();

        // Stale epoch rejected
        assert!(matches!(
            fsm.transition(ep1 + 99, ContainerTrainState::Completed, "stale"),
            Err(FsmTransitionError::StaleEpoch { .. })
        ));

        fsm.transition(ep1, ContainerTrainState::Completed, "done")
            .unwrap();

        // New run increments epoch and fences old epoch
        let ep2 = fsm.begin_run("run-2").unwrap();
        assert_eq!(ep2, 2);
        assert!(matches!(
            fsm.transition(ep1, ContainerTrainState::Failed, "stale_ep1"),
            Err(FsmTransitionError::StaleEpoch {
                expected: 2,
                provided: 1
            })
        ));
    }

    #[tokio::test]
    async fn orchestrator_drains_all_nodes_before_launch_prevents_concurrent_double_start_and_raii_restores_on_failure() {
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        struct RecordingDrainHooks {
            events: Arc<Mutex<Vec<String>>>,
        }
        impl InferenceDrainHooks for RecordingDrainHooks {
            fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    ev.lock().unwrap().push("drain:coordinator".into());
                    InferenceDrainResult {
                        node_id: "coord-0".into(),
                        target_ip: Some("127.0.0.1".into()),
                        ok: true,
                        stopped_processes: vec!["ollama.exe".into(), "llama-server.exe".into()],
                        vram_free_mb_after: Some(15_800),
                        error: None,
                    }
                })
            }
            fn drain_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    ev.lock().unwrap().push(format!("drain:{}", target.node_id));
                    InferenceDrainResult {
                        node_id: target.node_id,
                        target_ip: Some(target.peer_ip),
                        ok: true,
                        stopped_processes: vec!["rpc-server.exe".into()],
                        vram_free_mb_after: Some(11_900),
                        error: None,
                    }
                })
            }
            fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push("restore:coordinator".into());
                    Ok(())
                })
            }
            fn restore_remote_worker(&self, target: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push(format!("restore:{}", target.node_id));
                    Ok(())
                })
            }
        }

        struct RecordingLauncher {
            events: Arc<Mutex<Vec<String>>>,
            fail_launch: AtomicBool,
        }
        impl ContainerProcessLauncher for RecordingLauncher {
            fn launch(
                &self,
                _spec: &ContainerLaunchSpec,
                _log_file: &Path,
            ) -> Result<Option<ZeroZombieChildGuard>, String> {
                self.events.lock().unwrap().push("launch:container".into());
                if self.fail_launch.load(Ordering::SeqCst) {
                    return Err("simulated docker start failure".into());
                }
                Ok(None)
            }
            fn cleanup_container(&self, cname: &str) {
                self.events.lock().unwrap().push(format!("cleanup:{cname}"));
            }
        }

        let tmp = TempDir::new().unwrap();
        let launcher = Arc::new(RecordingLauncher {
            events: Arc::clone(&events),
            fail_launch: AtomicBool::new(false),
        });
        let orch = Arc::new(ContainerTrainOrchestrator::new(
            Arc::new(RecordingDrainHooks {
                events: Arc::clone(&events),
            }),
            Arc::clone(&launcher) as Arc<dyn ContainerProcessLauncher>,
            true,
        ));

        let mk_req = |run_id: &str| ContainerLaunchRequest {
            run_id: run_id.into(),
            role: ContainerLaunchRole::Coordinator,
            node_id: "coord-0".into(),
            model_id: "Qwen/Qwen2.5-0.5B".into(),
            workload: "sft".into(),
            trainer_backend: "native".into(),
            parallelism_mode: "auto".into(),
            expected_nodes: 2,
            require_cluster: true,
            allow_degraded: false,
            advertise_ip: "169.254.42.10".into(),
            coordinator_endpoint: None,
            control_port: 29500,
            tensor_port: 29510,
            telemetry_port: 29520,
            host_pid: std::process::id(),
            token_env_file: tmp.path().join(format!("{run_id}.env")),
            oflo_state_dir: tmp.path().join("state"),
            hf_cache_dir: tmp.path().join("hf"),
            output_dir: tmp.path().join("out"),
            dataset_path: None,
            reward_plugin: None,
            steps: Some(10),
            max_seq_len: None,
            diloco_sync_steps: None,
            hardware_backend: HardwareBackend::Cuda,
            runtime_mode: ContainerRuntimeMode::DockerNat,
            image_tag: DEFAULT_IMAGE_CUDA.into(),
            training_cluster_src_dir: None,
            native_python_exe: None,
            loop_config: ContainerTrainLaunchConfig::finite(),
        };
        let workers = vec![WorkerDrainTarget {
            node_id: "worker-1".into(),
            peer_ip: "169.254.42.11".into(),
            port: 11438,
            bearer_token: "tok".into(),
        }];

        // Concurrent double-start race: EXACTLY ONE succeeds, the other fails with AlreadyActive!
        let (r1, r2) = tokio::join!(
            orch.start_run(mk_req("run-a"), generate_cluster_token_hex(), workers.clone(), None),
            orch.start_run(mk_req("run-b"), generate_cluster_token_hex(), workers.clone(), None),
        );
        assert!(r1.is_ok() ^ r2.is_ok(), "Exactly one concurrent start must succeed: r1={r1:?}, r2={r2:?}");

        // Verify strict ordering: BOTH coordinator and worker drained BEFORE launch!
        {
            let ev = events.lock().unwrap();
            let launch_idx = ev.iter().position(|e| e == "launch:container").unwrap();
            let coord_drain_idx = ev.iter().position(|e| e == "drain:coordinator").unwrap();
            let worker_drain_idx = ev.iter().position(|e| e == "drain:worker-1").unwrap();
            assert!(coord_drain_idx < launch_idx);
            assert!(worker_drain_idx < launch_idx);
        }

        // Stop restores coordinator + worker inference cleanly
        let (stopped, warns) = orch.stop_run("test_stop").await;
        assert!(stopped);
        assert!(warns.is_empty());
        {
            let ev = events.lock().unwrap();
            assert!(ev.iter().any(|e| e == "restore:coordinator"));
            assert!(ev.iter().any(|e| e == "restore:worker-1"));
        }

        // Launch failure MUST automatically RAII-restore drained nodes!
        events.lock().unwrap().clear();
        launcher.fail_launch.store(true, Ordering::SeqCst);
        let err = orch
            .start_run(mk_req("run-fail"), generate_cluster_token_hex(), workers, None)
            .await
            .unwrap_err();
        assert!(err.contains("simulated docker start failure"));
        assert_eq!(orch.snapshot().state, ContainerTrainState::Failed);
        {
            let ev = events.lock().unwrap();
            assert!(ev.iter().any(|e| e == "restore:coordinator"));
            assert!(ev.iter().any(|e| e == "restore:worker-1"));
        }
    }

    #[tokio::test]
    async fn sse_telemetry_subscriber_bridges_live_events_and_loud_errors_to_training_status_json() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();

        let snap1 = serde_json::json!({
            "timestamp_utc": "2026-12-27T01:25:00Z",
            "run_id": "run-sse-1",
            "state": "running",
            "parallelism_mode": "pipeline_1f1b",
            "workload": "grpo",
            "trainer_backend": "native",
            "step": 4,
            "total_steps": 20,
            "loss": 1.42,
            "eval_loss": 1.38,
            "grad_norm": 0.65,
            "learning_rate": 0.00002,
            "tokens_per_sec": 312.5,
            "workload_metrics": {
                "grpo_mean_reward": 0.78,
                "grpo_pass_rate": 0.85,
                "grpo_kl_divergence": 0.012
            },
            "nodes": [
                {
                    "node_id": "coord-0",
                    "hostname": "SERVER-PC",
                    "role": "coordinator",
                    "backend": "cuda",
                    "device_name": "RTX 5080",
                    "utilization_pct": 94.0,
                    "mem_used_mb": 14100,
                    "mem_total_mb": 16384,
                    "temp_c": 68.0,
                    "link_class": "direct_ethernet",
                    "rtt_ms": 0.32,
                    "goodput_mbps": 2380.0,
                    "stage_index": 0,
                    "layer_range": "0..18",
                    "tokens_per_sec": 312.5,
                    "healthy": true,
                    "error": null
                },
                {
                    "node_id": "worker-1",
                    "hostname": "DESKTOP-UG77E1I",
                    "role": "worker",
                    "backend": "cuda",
                    "device_name": "RTX 4070",
                    "utilization_pct": 91.0,
                    "mem_used_mb": 10600,
                    "mem_total_mb": 12288,
                    "temp_c": 64.0,
                    "link_class": "direct_ethernet",
                    "rtt_ms": 0.32,
                    "goodput_mbps": 2380.0,
                    "stage_index": 1,
                    "layer_range": "18..32",
                    "tokens_per_sec": 312.5,
                    "healthy": true,
                    "error": null
                }
            ],
            "cluster_error": null,
            "degraded_solo_reason": null,
            "host_pid": 7777
        });
        let snap2_err = serde_json::json!({
            "timestamp_utc": "2026-12-27T01:25:05Z",
            "run_id": "run-sse-1",
            "state": "failed",
            "parallelism_mode": "pipeline_1f1b",
            "workload": "grpo",
            "trainer_backend": "native",
            "step": 4,
            "total_steps": 20,
            "loss": 1.42,
            "tokens_per_sec": 0.0,
            "nodes": [],
            "cluster_error": "Worker DESKTOP-UG77E1I preflight VRAM blocked by PID 9912 (rpc-server.exe)",
            "degraded_solo_reason": null,
            "host_pid": 7777
        });

        let app = Router::new()
            .route(
                "/api/v1/events",
                get({
                    let s1 = snap1.to_string();
                    let s2 = snap2_err.to_string();
                    move || {
                        let s1c = s1.clone();
                        let s2c = s2.clone();
                        async move {
                            let stream = futures_util::stream::iter(vec![
                                Ok::<Event, Infallible>(Event::default().id("1").event("status").data(s1c)),
                                Ok::<Event, Infallible>(Event::default().id("2").event("error").data(s2c)),
                            ]);
                            Sse::new(stream).keep_alive(KeepAlive::default())
                        }
                    }
                }),
            )
            .route(
                "/api/v1/stop",
                post(|| async { Json(serde_json::json!({"ok": true, "stop_requested": true})) }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let received: Arc<Mutex<Vec<ContainerTelemetrySnapshot>>> =
            Arc::new(Mutex::new(Vec::new()));
        let rec_cb = Arc::clone(&received);
        let state_dir_cb = state_dir.clone();
        let (tx, rx) = watch::channel(false);
        let sub_handle = spawn_sse_telemetry_subscriber(
            format!("http://{addr}"),
            1,
            rx,
            Arc::new(move |_ep, snap| {
                let _ = write_training_status_from_telemetry(
                    &state_dir_cb,
                    &snap,
                    "Qwen/Qwen2.5-14B",
                    ContainerRuntimeMode::DockerNat,
                    7777,
                );
                rec_cb.lock().unwrap().push(snap);
            }),
        );

        let _ = tokio::time::timeout(Duration::from_secs(3), sub_handle).await;
        let _ = tx.send(true);
        srv.abort();

        let recs = received.lock().unwrap();
        assert_eq!(recs.len(), 2, "Expected both status + terminal error SSE events");
        assert_eq!(recs[0].step, 4);
        assert_eq!(recs[0].nodes.len(), 2);
        assert_eq!(recs[1].state, "failed");

        let disk_raw = fs::read_to_string(state_dir.join("training-status.json")).unwrap();
        let disk_status: TrainingStatus = serde_json::from_str(&disk_raw).unwrap();
        assert_eq!(disk_status.state, "failed");
        assert_eq!(disk_status.pid, Some(7777));
        assert!(disk_status.container_engine);
        assert_eq!(disk_status.trainer_backend, "native");
        assert_eq!(disk_status.hardware_backend, "cuda");
        assert_eq!(disk_status.active_link_class.as_deref(), Some("direct_ethernet"));
        assert_eq!(disk_status.rtt_ms, Some(0.32));
        assert_eq!(disk_status.goodput_mbps, Some(2380.0));
        assert_eq!(disk_status.grpo_mean_reward, Some(0.78));
        assert_eq!(disk_status.grpo_pass_rate, Some(0.85));
        assert_eq!(disk_status.grpo_kl_divergence, Some(0.012));
        assert_eq!(disk_status.combined_vram_mb, 16384 + 12288);
        assert_eq!(disk_status.devices.len(), 2);
        assert!(
            disk_status
                .cluster_error
                .as_deref()
                .unwrap_or("")
                .contains("PID 9912")
        );
    }

    #[tokio::test]
    async fn sse_handles_python_int_array_layer_range_and_compact_error_event_without_zeroing_step() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();

        // Exact Python schemas.py / telemetry.py wire format: layer_range is [0, 16] int array!
        let py_status = serde_json::json!({
            "timestamp_utc": "2026-12-27T01:40:00Z",
            "run_id": "run-py-wire",
            "state": "running",
            "parallelism_mode": "pipeline_1f1b",
            "workload": "sft",
            "trainer_backend": "native",
            "step": 7,
            "total_steps": 40,
            "loss": 1.15,
            "tokens_per_sec": 280.0,
            "nodes": [
                {
                    "node_id": "coord-0",
                    "hostname": "SERVER-PC",
                    "role": "coordinator",
                    "backend": "cuda",
                    "device_name": "RTX 5080",
                    "utilization_pct": 95.0,
                    "mem_used_mb": 14200,
                    "mem_total_mb": 16384,
                    "stage_index": 0,
                    "layer_range": [0, 16],
                    "healthy": true
                },
                {
                    "node_id": "worker-1",
                    "hostname": "WORKER-PC",
                    "role": "worker",
                    "backend": "rocm",
                    "device_name": "RX 7900 XTX",
                    "utilization_pct": 92.0,
                    "mem_used_mb": 20100,
                    "mem_total_mb": 24576,
                    "stage_index": 1,
                    "layer_range": [16, 32],
                    "healthy": true
                }
            ],
            "host_pid": 8888
        });
        // Exact Python TelemetryHub.emit_error format: no `state`, no `cluster_error`, no `step`!
        let py_compact_error = serde_json::json!({
            "timestamp_utc": "2026-12-27T01:40:05Z",
            "run_id": "run-py-wire",
            "code": "PREFLIGHT_VRAM",
            "message": "Worker GPU 0 blocked by PID 4321 (rpc-server.exe)"
        });

        let app = Router::new().route(
            "/api/v1/events",
            get({
                let s1 = py_status.to_string();
                let s2 = py_compact_error.to_string();
                move || {
                    let s1c = s1.clone();
                    let s2c = s2.clone();
                    async move {
                        let stream = futures_util::stream::iter(vec![
                            Ok::<Event, Infallible>(Event::default().id("1").event("status").data(s1c)),
                            Ok::<Event, Infallible>(Event::default().id("2").event("error").data(s2c)),
                        ]);
                        Sse::new(stream).keep_alive(KeepAlive::default())
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (tx, rx) = watch::channel(false);
        let state_dir_cb = state_dir.clone();
        let sub = spawn_sse_telemetry_subscriber(
            format!("http://{addr}"),
            1,
            rx,
            Arc::new(move |_ep, snap| {
                let _ = write_training_status_from_telemetry(
                    &state_dir_cb,
                    &snap,
                    "Qwen/Qwen2.5-14B",
                    ContainerRuntimeMode::DockerNat,
                    8888,
                );
            }),
        );
        let _ = tokio::time::timeout(Duration::from_secs(3), sub).await;
        let _ = tx.send(true);
        srv.abort();

        let disk_raw = fs::read_to_string(state_dir.join("training-status.json")).unwrap();
        let disk_status: TrainingStatus = serde_json::from_str(&disk_raw).unwrap();
        assert_eq!(disk_status.state, "failed");
        assert!(!disk_status.cluster_training_active);
        // Step & totalSteps from the prior running status frame MUST be preserved (not zeroed!)
        assert_eq!(disk_status.step, 7);
        assert_eq!(disk_status.total_steps, 40);
        // [0, 16] and [16, 32] int arrays MUST normalize cleanly to "0-16" and "16-32"
        assert_eq!(disk_status.devices.len(), 2);
        assert_eq!(disk_status.devices[0].layer_range.as_deref(), Some("0-16"));
        assert_eq!(disk_status.devices[1].layer_range.as_deref(), Some("16-32"));
        assert_eq!(
            disk_status.cluster_error.as_deref(),
            Some("[PREFLIGHT_VRAM] Worker GPU 0 blocked by PID 4321 (rpc-server.exe)")
        );

        // Also verify ContainerNodeTelemetryDto deserializes raw Python [0, 16] directly
        let raw_node = r#"{"nodeId":"n0","layerRange":[0,16]}"#;
        let dto: ContainerNodeTelemetryDto = serde_json::from_str(raw_node).unwrap();
        assert_eq!(dto.layer_range.as_deref(), Some("0-16"));
    }

    #[tokio::test]
    async fn child_exit_watchdog_cleans_up_restores_inference_and_bubbles_stderr_on_crash() {
        use std::sync::atomic::AtomicUsize;

        let restores = Arc::new(AtomicUsize::new(0));
        struct WatchdogDrain {
            restores: Arc<AtomicUsize>,
        }
        impl InferenceDrainHooks for WatchdogDrain {
            fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
                Box::pin(async {
                    InferenceDrainResult {
                        node_id: "coord-0".into(),
                        target_ip: Some("127.0.0.1".into()),
                        ok: true,
                        stopped_processes: vec!["ollama.exe".into()],
                        vram_free_mb_after: Some(15_000),
                        error: None,
                    }
                })
            }
            fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
                Box::pin(async move {
                    InferenceDrainResult {
                        node_id: t.node_id,
                        target_ip: Some(t.peer_ip),
                        ok: true,
                        stopped_processes: Vec::new(),
                        vram_free_mb_after: None,
                        error: None,
                    }
                })
            }
            fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
                let r = Arc::clone(&self.restores);
                Box::pin(async move {
                    r.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            }
            fn restore_remote_worker(&self, _: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
                Box::pin(async { Ok(()) })
            }
        }

        struct CrashingChildLauncher;
        impl ContainerProcessLauncher for CrashingChildLauncher {
            fn launch(
                &self,
                _spec: &ContainerLaunchSpec,
                log_file: &Path,
            ) -> Result<Option<ZeroZombieChildGuard>, String> {
                let crash_spec = if cfg!(windows) {
                    ContainerLaunchSpec {
                        program: "cmd.exe".into(),
                        args: vec![
                            "/C".into(),
                            "echo FATAL_PRE_SSE_CRASH_12345 1>&2 & exit /B 1".into(),
                        ],
                        env: BTreeMap::new(),
                        container_name: None,
                        published_ports: Vec::new(),
                        token_env_file: PathBuf::new(),
                        runtime_mode: ContainerRuntimeMode::Native,
                        hardware_backend: HardwareBackend::Cpu,
                        working_dir: None,
                    }
                } else {
                    ContainerLaunchSpec {
                        program: "sh".into(),
                        args: vec![
                            "-c".into(),
                            "echo FATAL_PRE_SSE_CRASH_12345 >&2; exit 1".into(),
                        ],
                        env: BTreeMap::new(),
                        container_name: None,
                        published_ports: Vec::new(),
                        token_env_file: PathBuf::new(),
                        runtime_mode: ContainerRuntimeMode::Native,
                        hardware_backend: HardwareBackend::Cpu,
                        working_dir: None,
                    }
                };
                spawn_launch_spec(&crash_spec, log_file).map(Some)
            }
            fn cleanup_container(&self, _name: &str) {}
        }

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let token_file = state_dir.join("crash-run.env");

        let orch = Arc::new(ContainerTrainOrchestrator::new(
            Arc::new(WatchdogDrain {
                restores: Arc::clone(&restores),
            }),
            Arc::new(CrashingChildLauncher),
            true,
        ));

        let sink_errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_clone = Arc::clone(&sink_errors);

        let req = ContainerLaunchRequest {
            run_id: "run-crash-wd".into(),
            role: ContainerLaunchRole::Coordinator,
            node_id: "coord-0".into(),
            model_id: "Qwen/Qwen2.5-0.5B".into(),
            workload: "sft".into(),
            trainer_backend: "native".into(),
            parallelism_mode: "solo".into(),
            expected_nodes: 1,
            require_cluster: false,
            allow_degraded: true,
            advertise_ip: "127.0.0.1".into(),
            coordinator_endpoint: None,
            control_port: 29500,
            tensor_port: 29510,
            telemetry_port: 1, // Unreachable port -> simulates crash before :29520 ever starts!
            host_pid: std::process::id(),
            token_env_file: token_file.clone(),
            oflo_state_dir: state_dir.clone(),
            hf_cache_dir: tmp.path().join("hf"),
            output_dir: tmp.path().join("out"),
            dataset_path: None,
            reward_plugin: None,
            steps: Some(5),
            max_seq_len: None,
            diloco_sync_steps: None,
            hardware_backend: HardwareBackend::Cpu,
            runtime_mode: ContainerRuntimeMode::Native,
            image_tag: DEFAULT_IMAGE_CPU.into(),
            training_cluster_src_dir: None,
            native_python_exe: None,
            loop_config: ContainerTrainLaunchConfig::finite(),
        };

        orch.start_run(
            req,
            generate_cluster_token_hex(),
            Vec::new(),
            Some(Arc::new(move |_ep, snap| {
                if let Some(err) = snap.cluster_error {
                    sink_clone.lock().unwrap().push(err);
                }
            })),
        )
        .await
        .expect("start_run spawns crashing child");

        // Wait up to 3s for watchdog to observe process exit, clean up, restore inference, and fail FSM
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline {
            if orch.snapshot().state == ContainerTrainState::Failed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let snap = orch.snapshot();
        assert_eq!(snap.state, ContainerTrainState::Failed);
        assert!(
            snap.cluster_error
                .as_deref()
                .unwrap_or("")
                .contains("FATAL_PRE_SSE_CRASH_12345"),
            "Expected stderr crash tail in cluster_error, got: {:?}",
            snap.cluster_error
        );
        assert_eq!(restores.load(Ordering::SeqCst), 1, "Drained inference must be restored on crash!");
        assert!(!token_file.exists(), "Token env-file must be removed on crash");
        assert!(
            !state_dir.join("run-lock.json").exists(),
            "run-lock.json must be removed on crash"
        );
        assert!(
            sink_errors
                .lock()
                .unwrap()
                .iter()
                .any(|e| e.contains("FATAL_PRE_SSE_CRASH_12345")),
            "Supervisor telemetry sink must receive crash error"
        );
        let disk_status: TrainingStatus =
            serde_json::from_str(&fs::read_to_string(state_dir.join("training-status.json")).unwrap())
                .unwrap();
        assert_eq!(disk_status.state, "failed");
        assert!(
            disk_status
                .cluster_error
                .as_deref()
                .unwrap_or("")
                .contains("FATAL_PRE_SSE_CRASH_12345")
        );
    }

    #[test]
    fn continuous_launch_spec_and_backoff_schedule_match_python_contract() {
        use crate::cluster::models::{ClusterTrainingConfig, ClusterTrainingPlanRequest};

        // 1. Bounded exponential backoff schedule: 2s -> 4s -> 8s -> 16s -> 30s
        assert_eq!(compute_restart_backoff_ms(1, 2000, 30000), 2000);
        assert_eq!(compute_restart_backoff_ms(2, 2000, 30000), 4000);
        assert_eq!(compute_restart_backoff_ms(3, 2000, 30000), 8000);
        assert_eq!(compute_restart_backoff_ms(4, 2000, 30000), 16000);
        assert_eq!(compute_restart_backoff_ms(5, 2000, 30000), 30000);
        assert_eq!(compute_restart_backoff_ms(12, 2000, 30000), 30000);

        // 2. Backward-compatible serde defaults on ClusterTrainingConfig, PlanRequest, LaunchConfig
        let cfg: ClusterTrainingConfig = serde_json::from_str("{}").unwrap();
        assert!(cfg.continuous);
        assert_eq!(cfg.steps_per_round, 20);
        assert_eq!(cfg.max_rounds, 0);
        assert_eq!(cfg.max_consecutive_restarts, 5);
        assert_eq!(cfg.restart_backoff_base_ms, 2000);
        assert_eq!(cfg.restart_backoff_max_ms, 30000);
        assert!((cfg.rollback_eval_tolerance - 0.05).abs() < 1e-9);

        let plan_req: ClusterTrainingPlanRequest = serde_json::from_str("{}").unwrap();
        assert!(plan_req.continuous.is_none());
        assert!(plan_req.steps_per_round.is_none());
        assert!(plan_req.max_rounds.is_none());
        assert!(plan_req.max_consecutive_restarts.is_none());

        let launch_cfg: ContainerTrainLaunchConfig = serde_json::from_str("{}").unwrap();
        assert!(launch_cfg.continuous);
        assert_eq!(launch_cfg.steps_per_round, 20);
        assert_eq!(launch_cfg.max_rounds, 0);
        assert_eq!(launch_cfg.max_consecutive_restarts, 5);
        assert_eq!(launch_cfg.restart_backoff_base_ms, 2000);
        assert_eq!(launch_cfg.restart_backoff_max_ms, 30000);
        assert!((launch_cfg.rollback_eval_tolerance - 0.05).abs() < 1e-9);

        // 3. Coordinator + Worker continuous CLI args match Python oflo-train contract 1-to-1
        let tmp = TempDir::new().unwrap();
        let token_file = tmp.path().join("tok.env");
        write_private_token_env_file(&token_file, "0123456789abcdef0123456789abcdef").unwrap();

        let coord_req = ContainerLaunchRequest {
            run_id: "run-cont-1".into(),
            role: ContainerLaunchRole::Coordinator,
            node_id: "coord-0".into(),
            model_id: "Qwen/Qwen2.5-7B-Instruct".into(),
            workload: "sft".into(),
            trainer_backend: "native".into(),
            parallelism_mode: "pipeline_1f1b".into(),
            expected_nodes: 2,
            require_cluster: true,
            allow_degraded: false,
            advertise_ip: "169.254.42.10".into(),
            coordinator_endpoint: None,
            control_port: 29500,
            tensor_port: 29510,
            telemetry_port: 29520,
            host_pid: 5555,
            token_env_file: token_file.clone(),
            oflo_state_dir: tmp.path().join("state"),
            hf_cache_dir: tmp.path().join("hf"),
            output_dir: tmp.path().join("out"),
            dataset_path: None,
            reward_plugin: None,
            steps: None,
            max_seq_len: None,
            diloco_sync_steps: None,
            hardware_backend: HardwareBackend::Cuda,
            runtime_mode: ContainerRuntimeMode::DockerNat,
            image_tag: DEFAULT_IMAGE_CUDA.into(),
            training_cluster_src_dir: None,
            native_python_exe: None,
            loop_config: ContainerTrainLaunchConfig {
                continuous: true,
                steps_per_round: 25,
                max_rounds: 0,
                max_consecutive_restarts: 5,
                restart_backoff_base_ms: 2000,
                restart_backoff_max_ms: 30000,
                rollback_eval_tolerance: 0.05,
                eval_every_rounds: 1,
                resume_path: None,
                pause_file: None,
                stop_file: None,
                schedule_start: Some("22:00".into()),
                schedule_end: Some("07:00".into()),
                ..ContainerTrainLaunchConfig::default()
            },
        };
        let coord_spec = build_container_launch_spec(&coord_req);
        let has_pair = |args: &[String], flag: &str, val: &str| {
            args.windows(2).any(|w| w[0] == flag && w[1] == val)
        };
        assert!(coord_spec.args.contains(&"--continuous".to_string()));
        assert!(has_pair(&coord_spec.args, "--steps-per-round", "25"));
        assert!(has_pair(&coord_spec.args, "--max-rounds", "0"));
        assert!(has_pair(&coord_spec.args, "--max-consecutive-failures", "5"));
        assert!(has_pair(&coord_spec.args, "--rollback-eval-tolerance", "0.05"));
        assert!(has_pair(&coord_spec.args, "--retry-base-sec", "2"));
        assert!(has_pair(&coord_spec.args, "--retry-max-sec", "30"));
        assert!(has_pair(
            &coord_spec.args,
            "--resume",
            "/oflo/output/checkpoints/latest"
        ));
        assert!(has_pair(
            &coord_spec.args,
            "--pause-file",
            "/oflo/state/pause-for-query.json"
        ));
        assert!(has_pair(
            &coord_spec.args,
            "--stop-file",
            "/oflo/state/stop-requested.flag"
        ));
        assert!(has_pair(&coord_spec.args, "--schedule-start", "22:00"));
        assert!(has_pair(&coord_spec.args, "--schedule-end", "07:00"));

        // Worker native fallback also carries --continuous, --steps-per-round, --max-rounds, --resume, --pause-file, --stop-file
        let mut worker_req = coord_req;
        worker_req.role = ContainerLaunchRole::Worker;
        worker_req.runtime_mode = ContainerRuntimeMode::Native;
        worker_req.coordinator_endpoint = Some("169.254.42.10:29500".into());
        let w_spec = build_container_launch_spec(&worker_req);
        assert!(w_spec.args.contains(&"join".to_string()));
        assert!(w_spec.args.contains(&"--continuous".to_string()));
        assert!(has_pair(&w_spec.args, "--steps-per-round", "25"));
        assert!(has_pair(&w_spec.args, "--max-rounds", "0"));
        assert!(w_spec.args.contains(&"--resume".to_string()));
        assert!(w_spec.args.contains(&"--pause-file".to_string()));
        assert!(w_spec.args.contains(&"--stop-file".to_string()));
    }

    fn spawn_test_script_child(
        stderr_msg: &str,
        exit_code: i32,
        sleep_ms: u64,
        log_file: &Path,
    ) -> Result<Option<ZeroZombieChildGuard>, String> {
        let spec = if cfg!(windows) {
            let cmd_line = if sleep_ms > 0 {
                // `ping -n` or powershell sleep; powershell Start-Sleep is exact in ms
                format!(
                    "Start-Sleep -Milliseconds {sleep_ms}; [Console]::Error.WriteLine('{stderr_msg}'); exit {exit_code}"
                )
            } else {
                format!("[Console]::Error.WriteLine('{stderr_msg}'); exit {exit_code}")
            };
            if sleep_ms == 0 {
                ContainerLaunchSpec {
                    program: "cmd.exe".into(),
                    args: vec![
                        "/C".into(),
                        format!("echo {stderr_msg} 1>&2 & exit /B {exit_code}"),
                    ],
                    env: BTreeMap::new(),
                    container_name: None,
                    published_ports: Vec::new(),
                    token_env_file: PathBuf::new(),
                    runtime_mode: ContainerRuntimeMode::Native,
                    hardware_backend: HardwareBackend::Cpu,
                    working_dir: None,
                }
            } else {
                ContainerLaunchSpec {
                    program: "powershell.exe".into(),
                    args: vec![
                        "-NoProfile".into(),
                        "-NonInteractive".into(),
                        "-Command".into(),
                        cmd_line,
                    ],
                    env: BTreeMap::new(),
                    container_name: None,
                    published_ports: Vec::new(),
                    token_env_file: PathBuf::new(),
                    runtime_mode: ContainerRuntimeMode::Native,
                    hardware_backend: HardwareBackend::Cpu,
                    working_dir: None,
                }
            }
        } else {
            let script = if sleep_ms > 0 {
                format!(
                    "sleep {:.3}; echo '{stderr_msg}' >&2; exit {exit_code}",
                    (sleep_ms as f64) / 1000.0
                )
            } else {
                format!("echo '{stderr_msg}' >&2; exit {exit_code}")
            };
            ContainerLaunchSpec {
                program: "sh".into(),
                args: vec!["-c".into(), script],
                env: BTreeMap::new(),
                container_name: None,
                published_ports: Vec::new(),
                token_env_file: PathBuf::new(),
                runtime_mode: ContainerRuntimeMode::Native,
                hardware_backend: HardwareBackend::Cpu,
                working_dir: None,
            }
        };
        spawn_launch_spec(&spec, log_file).map(Some)
    }

    #[tokio::test]
    async fn continuous_supervisor_crash_restart_backoff_with_resume_and_worker_rewake() {
        use std::sync::atomic::AtomicUsize;

        struct CrashThenStayAliveLauncher {
            launches: Arc<AtomicUsize>,
            recorded_specs: Arc<Mutex<Vec<ContainerLaunchSpec>>>,
            launch_times: Arc<Mutex<Vec<std::time::Instant>>>,
            crash_count: usize,
        }
        impl ContainerProcessLauncher for CrashThenStayAliveLauncher {
            fn launch(
                &self,
                spec: &ContainerLaunchSpec,
                log_file: &Path,
            ) -> Result<Option<ZeroZombieChildGuard>, String> {
                let idx = self.launches.fetch_add(1, Ordering::SeqCst);
                self.recorded_specs.lock().unwrap().push(spec.clone());
                self.launch_times
                    .lock()
                    .unwrap()
                    .push(std::time::Instant::now());
                if idx < self.crash_count {
                    spawn_test_script_child(&format!("TRANSIENT_CRASH_{idx}"), 1, 0, log_file)
                } else {
                    // Stay alive long enough for assertions + stop_run()
                    spawn_test_script_child("HEALTHY_RECOVERED", 0, 15_000, log_file)
                }
            }
            fn cleanup_container(&self, _name: &str) {}
        }

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let out_dir = tmp.path().join("out");
        let ckpt_dir = out_dir.join("checkpoints");
        fs::create_dir_all(&ckpt_dir).unwrap();

        let launches = Arc::new(AtomicUsize::new(0));
        let recorded_specs = Arc::new(Mutex::new(Vec::new()));
        let launch_times = Arc::new(Mutex::new(Vec::new()));
        let rewake_epochs: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let rewake_clone = Arc::clone(&rewake_epochs);

        let orch = Arc::new(ContainerTrainOrchestrator::new(
            Arc::new(NoopInferenceDrainHooks),
            Arc::new(CrashThenStayAliveLauncher {
                launches: Arc::clone(&launches),
                recorded_specs: Arc::clone(&recorded_specs),
                launch_times: Arc::clone(&launch_times),
                crash_count: 2,
            }),
            true,
        ));

        let req = ContainerLaunchRequest {
            run_id: "run-recover-1".into(),
            role: ContainerLaunchRole::Coordinator,
            node_id: "coord-0".into(),
            model_id: "Qwen/Qwen2.5-0.5B".into(),
            workload: "sft".into(),
            trainer_backend: "native".into(),
            parallelism_mode: "weighted_diloco".into(),
            expected_nodes: 2,
            require_cluster: false,
            allow_degraded: true,
            advertise_ip: "127.0.0.1".into(),
            coordinator_endpoint: None,
            control_port: 29500,
            tensor_port: 29510,
            telemetry_port: 1,
            host_pid: std::process::id(),
            token_env_file: state_dir.join("recover.env"),
            oflo_state_dir: state_dir.clone(),
            hf_cache_dir: tmp.path().join("hf"),
            output_dir: out_dir.clone(),
            dataset_path: None,
            reward_plugin: None,
            steps: None,
            max_seq_len: None,
            diloco_sync_steps: None,
            hardware_backend: HardwareBackend::Cpu,
            runtime_mode: ContainerRuntimeMode::Native,
            image_tag: DEFAULT_IMAGE_CPU.into(),
            training_cluster_src_dir: None,
            native_python_exe: None,
            loop_config: ContainerTrainLaunchConfig {
                continuous: true,
                steps_per_round: 10,
                max_rounds: 0,
                max_consecutive_restarts: 5,
                restart_backoff_base_ms: 80,
                restart_backoff_max_ms: 320,
                rollback_eval_tolerance: 0.05,
                eval_every_rounds: 1,
                resume_path: None,
                pause_file: None,
                stop_file: None,
                schedule_start: None,
                schedule_end: None,
                ..ContainerTrainLaunchConfig::default()
            },
        };

        orch.start_run_with_hooks(
            req,
            generate_cluster_token_hex(),
            Vec::new(),
            None,
            Some(Arc::new(move |_rid: &str, ep: u32| {
                rewake_clone.lock().unwrap().push(ep);
            })),
            None,
        )
        .await
        .expect("start continuous run");

        // Wait until launch #3 (index 2) is running after 2 transient crashes
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if launches.load(Ordering::SeqCst) >= 3
                && orch.snapshot().state == ContainerTrainState::Running
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        assert_eq!(launches.load(Ordering::SeqCst), 3);
        let snap = orch.snapshot();
        assert_eq!(snap.state, ContainerTrainState::Running);
        assert_eq!(snap.restart_count, 2);
        assert_eq!(snap.consecutive_failures, 2);
        assert!(
            snap.cluster_error
                .as_deref()
                .unwrap_or("")
                .contains("TRANSIENT_CRASH_1"),
            "Expected stderr tail from crash #2, got: {:?}",
            snap.cluster_error
        );
        assert_eq!(rewake_epochs.lock().unwrap().as_slice(), &[1, 2]);

        // Verify exponential backoff timing (gap #2 >= gap #1 and >= 120ms for 160ms target)
        {
            let times = launch_times.lock().unwrap();
            assert_eq!(times.len(), 3);
            let gap1 = times[1].saturating_duration_since(times[0]).as_millis();
            let gap2 = times[2].saturating_duration_since(times[1]).as_millis();
            assert!(gap1 >= 60, "expected >=60ms backoff for attempt 1, got {gap1}ms");
            assert!(
                gap2 >= 120,
                "expected >=120ms exponential backoff for attempt 2, got {gap2}ms"
            );
        }

        // Verify relaunches explicitly pass --resume targeting checkpoints/latest
        {
            let specs = recorded_specs.lock().unwrap();
            assert_eq!(specs.len(), 3);
            let expected_resume = out_dir
                .join("checkpoints")
                .join("latest")
                .to_string_lossy()
                .into_owned();
            for s in specs.iter() {
                assert!(s.args.contains(&"--continuous".to_string()));
                assert!(
                    s.args
                        .windows(2)
                        .any(|w| w[0] == "--resume" && w[1] == expected_resume),
                    "Expected --resume {expected_resume} in {:?}",
                    s.args
                );
            }
        }

        // Clean stop tears down child, run-lock.json, and token file cleanly
        let (stopped, _) = orch.stop_run("test_done").await;
        assert!(stopped);
        assert!(!state_dir.join("run-lock.json").exists());
        assert!(!state_dir.join("recover.env").exists());
    }

    #[tokio::test]
    async fn continuous_supervisor_resets_consecutive_failures_after_healthy_round() {
        use std::sync::atomic::AtomicUsize;

        struct StagedCrashLauncher {
            launches: Arc<AtomicUsize>,
        }
        impl ContainerProcessLauncher for StagedCrashLauncher {
            fn launch(
                &self,
                _spec: &ContainerLaunchSpec,
                log_file: &Path,
            ) -> Result<Option<ZeroZombieChildGuard>, String> {
                let idx = self.launches.fetch_add(1, Ordering::SeqCst);
                if idx == 2 {
                    // 3rd launch stays alive long enough for us to report a healthy completed round,
                    // then crashes to prove consecutive_failures was reset to 0!
                    spawn_test_script_child("POST_ROUND_CRASH", 1, 500, log_file)
                } else {
                    spawn_test_script_child(&format!("CRASH_{idx}"), 1, 0, log_file)
                }
            }
            fn cleanup_container(&self, _name: &str) {}
        }

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let launches = Arc::new(AtomicUsize::new(0));
        let orch = Arc::new(ContainerTrainOrchestrator::new(
            Arc::new(NoopInferenceDrainHooks),
            Arc::new(StagedCrashLauncher {
                launches: Arc::clone(&launches),
            }),
            true,
        ));

        let req = ContainerLaunchRequest {
            run_id: "run-reset-1".into(),
            role: ContainerLaunchRole::Coordinator,
            node_id: "coord-0".into(),
            model_id: "Qwen/Qwen2.5-0.5B".into(),
            workload: "sft".into(),
            trainer_backend: "native".into(),
            parallelism_mode: "solo".into(),
            expected_nodes: 1,
            require_cluster: false,
            allow_degraded: true,
            advertise_ip: "127.0.0.1".into(),
            coordinator_endpoint: None,
            control_port: 29500,
            tensor_port: 29510,
            telemetry_port: 1,
            host_pid: std::process::id(),
            token_env_file: state_dir.join("reset.env"),
            oflo_state_dir: state_dir.clone(),
            hf_cache_dir: tmp.path().join("hf"),
            output_dir: tmp.path().join("out"),
            dataset_path: None,
            reward_plugin: None,
            steps: None,
            max_seq_len: None,
            diloco_sync_steps: None,
            hardware_backend: HardwareBackend::Cpu,
            runtime_mode: ContainerRuntimeMode::Native,
            image_tag: DEFAULT_IMAGE_CPU.into(),
            training_cluster_src_dir: None,
            native_python_exe: None,
            loop_config: ContainerTrainLaunchConfig {
                continuous: true,
                steps_per_round: 10,
                max_rounds: 0,
                max_consecutive_restarts: 3, // Would trip on 3rd crash WITHOUT reset!
                restart_backoff_base_ms: 40,
                restart_backoff_max_ms: 120,
                rollback_eval_tolerance: 0.05,
                eval_every_rounds: 1,
                resume_path: None,
                pause_file: None,
                stop_file: None,
                schedule_start: None,
                schedule_end: None,
                ..ContainerTrainLaunchConfig::default()
            },
        };

        orch.start_run(req, generate_cluster_token_hex(), Vec::new(), None)
            .await
            .expect("start reset test");

        // Wait until launch #3 (index 2) is running after 2 crashes
        let deadline = std::time::Instant::now() + Duration::from_secs(4);
        while std::time::Instant::now() < deadline {
            if launches.load(Ordering::SeqCst) >= 3
                && orch.snapshot().state == ContainerTrainState::Running
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(launches.load(Ordering::SeqCst), 3);
        let ep = orch.snapshot().run_epoch;
        assert_eq!(orch.snapshot().consecutive_failures, 2);

        // Deliver healthy completed round telemetry -> MUST reset consecutive_failures = 0 and loop_health = "healthy"!
        orch.record_telemetry(
            ep,
            ContainerTelemetrySnapshot {
                run_id: "run-reset-1".into(),
                state: "running".into(),
                continuous_enabled: true,
                round: 1,
                completed_rounds: 1,
                loop_health: "healthy".into(),
                best_eval_loss: Some(1.05),
                best_adapter_version: Some("round_1".into()),
                ..ContainerTelemetrySnapshot::default()
            },
        )
        .unwrap();
        let after_healthy = orch.snapshot();
        assert_eq!(after_healthy.consecutive_failures, 0);
        assert_eq!(after_healthy.loop_health, "healthy");
        assert_eq!(after_healthy.completed_rounds, 1);

        // Now let launch #3 crash after 500ms, followed by launches #4 and #5 -> circuit breaker opens AFTER 3 new consecutive crashes (5 total launches, not 3)!
        let cb_deadline = std::time::Instant::now() + Duration::from_secs(6);
        while std::time::Instant::now() < cb_deadline {
            if orch.snapshot().state == ContainerTrainState::Failed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }

        let final_snap = orch.snapshot();
        assert_eq!(final_snap.state, ContainerTrainState::Failed);
        assert_eq!(final_snap.loop_health, "circuit_open");
        assert_eq!(final_snap.consecutive_failures, 3);
        assert_eq!(
            launches.load(Ordering::SeqCst),
            5,
            "Healthy round reset must allow 3 fresh crashes (5 total launches) before circuit opens"
        );
    }

    #[tokio::test]
    async fn continuous_supervisor_circuit_breaker_trips_and_guarantees_raii_drain_restore() {
        use std::sync::atomic::AtomicUsize;

        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        struct CircuitDrainHooks {
            events: Arc<Mutex<Vec<String>>>,
        }
        impl InferenceDrainHooks for CircuitDrainHooks {
            fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push("drain:coordinator".into());
                    InferenceDrainResult {
                        node_id: "coord-0".into(),
                        target_ip: Some("127.0.0.1".into()),
                        ok: true,
                        stopped_processes: vec!["ollama.exe".into()],
                        vram_free_mb_after: Some(16_000),
                        error: None,
                    }
                })
            }
            fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push(format!("drain:{}", t.node_id));
                    InferenceDrainResult {
                        node_id: t.node_id,
                        target_ip: Some(t.peer_ip),
                        ok: true,
                        stopped_processes: vec!["rpc-server.exe".into()],
                        vram_free_mb_after: Some(12_000),
                        error: None,
                    }
                })
            }
            fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push("restore:coordinator".into());
                    Ok(())
                })
            }
            fn restore_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push(format!("restore:{}", t.node_id));
                    Ok(())
                })
            }
        }

        struct PermanentCrashLauncher {
            launches: Arc<AtomicUsize>,
        }
        impl ContainerProcessLauncher for PermanentCrashLauncher {
            fn launch(
                &self,
                _spec: &ContainerLaunchSpec,
                log_file: &Path,
            ) -> Result<Option<ZeroZombieChildGuard>, String> {
                self.launches.fetch_add(1, Ordering::SeqCst);
                spawn_test_script_child("PERMANENT_CUDA_FATAL_999", 1, 0, log_file)
            }
            fn cleanup_container(&self, _name: &str) {}
        }

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let token_file = state_dir.join("cb.env");
        let launches = Arc::new(AtomicUsize::new(0));
        let terminal_called = Arc::new(AtomicUsize::new(0));
        let term_clone = Arc::clone(&terminal_called);

        let orch = Arc::new(ContainerTrainOrchestrator::new(
            Arc::new(CircuitDrainHooks {
                events: Arc::clone(&events),
            }),
            Arc::new(PermanentCrashLauncher {
                launches: Arc::clone(&launches),
            }),
            true,
        ));

        let workers = vec![WorkerDrainTarget {
            node_id: "worker-1".into(),
            peer_ip: "169.254.42.11".into(),
            port: 11438,
            bearer_token: "tok".into(),
        }];
        let req = ContainerLaunchRequest {
            run_id: "run-cb-1".into(),
            role: ContainerLaunchRole::Coordinator,
            node_id: "coord-0".into(),
            model_id: "Qwen/Qwen2.5-7B".into(),
            workload: "sft".into(),
            trainer_backend: "native".into(),
            parallelism_mode: "pipeline_1f1b".into(),
            expected_nodes: 2,
            require_cluster: true,
            allow_degraded: false,
            advertise_ip: "169.254.42.10".into(),
            coordinator_endpoint: None,
            control_port: 29500,
            tensor_port: 29510,
            telemetry_port: 1,
            host_pid: std::process::id(),
            token_env_file: token_file.clone(),
            oflo_state_dir: state_dir.clone(),
            hf_cache_dir: tmp.path().join("hf"),
            output_dir: tmp.path().join("out"),
            dataset_path: None,
            reward_plugin: None,
            steps: None,
            max_seq_len: None,
            diloco_sync_steps: None,
            hardware_backend: HardwareBackend::Cuda,
            runtime_mode: ContainerRuntimeMode::Native,
            image_tag: DEFAULT_IMAGE_CUDA.into(),
            training_cluster_src_dir: None,
            native_python_exe: None,
            loop_config: ContainerTrainLaunchConfig {
                continuous: true,
                steps_per_round: 10,
                max_rounds: 0,
                max_consecutive_restarts: 3,
                restart_backoff_base_ms: 40,
                restart_backoff_max_ms: 160,
                rollback_eval_tolerance: 0.05,
                eval_every_rounds: 1,
                resume_path: None,
                pause_file: None,
                stop_file: None,
                schedule_start: None,
                schedule_end: None,
                ..ContainerTrainLaunchConfig::default()
            },
        };

        orch.start_run_with_hooks(
            req,
            generate_cluster_token_hex(),
            workers,
            None,
            None,
            Some(Arc::new(move |_ep, st, _err| {
                if st == ContainerTrainState::Failed {
                    term_clone.fetch_add(1, Ordering::SeqCst);
                }
            })),
        )
        .await
        .expect("start cb test");

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            if orch.snapshot().state == ContainerTrainState::Failed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        // Sleep briefly to ensure supervisor stopped retrying completely
        tokio::time::sleep(Duration::from_millis(150)).await;

        let snap = orch.snapshot();
        assert_eq!(snap.state, ContainerTrainState::Failed);
        assert_eq!(snap.loop_health, "circuit_open");
        assert_eq!(snap.consecutive_failures, 3);
        assert_eq!(launches.load(Ordering::SeqCst), 3);
        assert_eq!(terminal_called.load(Ordering::SeqCst), 1);
        assert!(snap
            .cluster_error
            .as_deref()
            .unwrap_or("")
            .contains("Circuit breaker OPEN"));
        assert!(snap
            .cluster_error
            .as_deref()
            .unwrap_or("")
            .contains("PERMANENT_CUDA_FATAL_999"));
        assert!(!token_file.exists());
        assert!(!state_dir.join("run-lock.json").exists());

        // Guaranteed RAII InferenceDrainGuard restore on BOTH Coordinator AND Worker!
        {
            let ev = events.lock().unwrap();
            assert!(ev.iter().any(|e| e == "restore:coordinator"), "events={ev:?}");
            assert!(ev.iter().any(|e| e == "restore:worker-1"), "events={ev:?}");
        }

        // training-status.json carries loud circuit_open error
        let disk: TrainingStatus = serde_json::from_str(
            &fs::read_to_string(state_dir.join("training-status.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(disk.state, "failed");
        assert_eq!(disk.loop_health, "circuit_open");
        assert_eq!(disk.consecutive_failures, 3);
        assert!(disk
            .cluster_error
            .as_deref()
            .unwrap_or("")
            .contains("PERMANENT_CUDA_FATAL_999"));
    }

    #[tokio::test]
    async fn continuous_supervisor_pause_for_query_restores_and_redrains_gpu_cleanly() {
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        struct PauseDrainHooks {
            events: Arc<Mutex<Vec<String>>>,
        }
        impl InferenceDrainHooks for PauseDrainHooks {
            fn drain_local(&self) -> BoxFuture<'_, InferenceDrainResult> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push("drain:coordinator".into());
                    InferenceDrainResult {
                        node_id: "coord-0".into(),
                        target_ip: Some("127.0.0.1".into()),
                        ok: true,
                        stopped_processes: vec!["llama-server.exe".into()],
                        vram_free_mb_after: Some(15_900),
                        error: None,
                    }
                })
            }
            fn drain_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, InferenceDrainResult> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push(format!("drain:{}", t.node_id));
                    InferenceDrainResult {
                        node_id: t.node_id,
                        target_ip: Some(t.peer_ip),
                        ok: true,
                        stopped_processes: vec!["rpc-server.exe".into()],
                        vram_free_mb_after: Some(11_900),
                        error: None,
                    }
                })
            }
            fn restore_local(&self) -> BoxFuture<'_, Result<(), String>> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push("restore:coordinator".into());
                    Ok(())
                })
            }
            fn restore_remote_worker(&self, t: WorkerDrainTarget) -> BoxFuture<'_, Result<(), String>> {
                let ev = Arc::clone(&self.events);
                Box::pin(async move {
                    ev.lock().unwrap().push(format!("restore:{}", t.node_id));
                    Ok(())
                })
            }
        }

        struct NoopAliveLauncher;
        impl ContainerProcessLauncher for NoopAliveLauncher {
            fn launch(
                &self,
                _spec: &ContainerLaunchSpec,
                _log_file: &Path,
            ) -> Result<Option<ZeroZombieChildGuard>, String> {
                Ok(None)
            }
            fn cleanup_container(&self, _name: &str) {}
        }

        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();
        let pause_path = state_dir.join("pause-for-query.json");
        let rewake_calls: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new(Vec::new()));
        let rewake_cb = Arc::clone(&rewake_calls);

        let orch = Arc::new(ContainerTrainOrchestrator::new(
            Arc::new(PauseDrainHooks {
                events: Arc::clone(&events),
            }),
            Arc::new(NoopAliveLauncher),
            true,
        ));
        let workers = vec![WorkerDrainTarget {
            node_id: "worker-1".into(),
            peer_ip: "169.254.42.11".into(),
            port: 11438,
            bearer_token: "tok".into(),
        }];
        let req = ContainerLaunchRequest {
            run_id: "run-pause-1".into(),
            role: ContainerLaunchRole::Coordinator,
            node_id: "coord-0".into(),
            model_id: "Qwen/Qwen2.5-7B".into(),
            workload: "sft".into(),
            trainer_backend: "native".into(),
            parallelism_mode: "weighted_diloco".into(),
            expected_nodes: 2,
            require_cluster: true,
            allow_degraded: false,
            advertise_ip: "169.254.42.10".into(),
            coordinator_endpoint: None,
            control_port: 29500,
            tensor_port: 29510,
            telemetry_port: 1,
            host_pid: std::process::id(),
            token_env_file: state_dir.join("pause.env"),
            oflo_state_dir: state_dir.clone(),
            hf_cache_dir: tmp.path().join("hf"),
            output_dir: tmp.path().join("out"),
            dataset_path: None,
            reward_plugin: None,
            steps: None,
            max_seq_len: None,
            diloco_sync_steps: None,
            hardware_backend: HardwareBackend::Cuda,
            runtime_mode: ContainerRuntimeMode::Native,
            image_tag: DEFAULT_IMAGE_CUDA.into(),
            training_cluster_src_dir: None,
            native_python_exe: None,
            loop_config: ContainerTrainLaunchConfig::default(),
        };

        orch.start_run_with_hooks(
            req,
            generate_cluster_token_hex(),
            workers,
            None,
            Some(Arc::new(move |_rid: &str, ep: u32| {
                rewake_cb.lock().unwrap().push(ep);
            })),
            None,
        )
        .await
        .expect("start pause test");
        assert_eq!(orch.snapshot().state, ContainerTrainState::Running);

        // 1. Live Oflo query writes pause-for-query.json -> supervisor pauses & restores GPU!
        write_atomic(
            &pause_path,
            r#"{"reason":"live_user_chat","idleResumeSecs":120}"#,
        )
        .unwrap();
        orch.notify_pause_file_changed();

        let pause_deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < pause_deadline {
            if orch.is_paused() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let paused_snap = orch.snapshot();
        assert_eq!(paused_snap.state, ContainerTrainState::Paused);
        assert_eq!(paused_snap.loop_health, "paused");
        assert_eq!(paused_snap.pause_reason.as_deref(), Some("live_user_chat"));
        {
            let ev = events.lock().unwrap();
            assert_eq!(
                ev.iter().filter(|e| *e == "restore:coordinator").count(),
                1,
                "Inference must be restored on coordinator during pause: {ev:?}"
            );
            assert_eq!(
                ev.iter().filter(|e| *e == "restore:worker-1").count(),
                1,
                "Inference must be restored on worker during pause: {ev:?}"
            );
        }
        let disk_paused: TrainingStatus = serde_json::from_str(
            &fs::read_to_string(state_dir.join("training-status.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(disk_paused.state, "paused");
        assert_eq!(disk_paused.loop_health, "paused");
        assert_eq!(disk_paused.pause_reason.as_deref(), Some("live_user_chat"));

        // 2. Query finishes and clears pause-for-query.json -> re-drains GPU & resumes!
        fs::remove_file(&pause_path).unwrap();
        orch.notify_pause_file_changed();

        let resume_deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < resume_deadline {
            if orch.snapshot().state == ContainerTrainState::Running {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let resumed_snap = orch.snapshot();
        assert_eq!(resumed_snap.state, ContainerTrainState::Running);
        assert_eq!(resumed_snap.loop_health, "healthy");
        assert!(resumed_snap.pause_reason.is_none());
        {
            let ev = events.lock().unwrap();
            assert_eq!(
                ev.iter().filter(|e| *e == "drain:coordinator").count(),
                2,
                "Coordinator must be re-drained on unpause: {ev:?}"
            );
            assert_eq!(
                ev.iter().filter(|e| *e == "drain:worker-1").count(),
                2,
                "Worker must be re-drained on unpause: {ev:?}"
            );
        }
        assert_eq!(
            rewake_calls.lock().unwrap().as_slice(),
            &[0],
            "In-place unpause must preserve worker restart_epoch=0 so live paused workers are not killed"
        );

        let disk_resumed: TrainingStatus = serde_json::from_str(
            &fs::read_to_string(state_dir.join("training-status.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(disk_resumed.state, "running");
        assert_eq!(disk_resumed.loop_health, "healthy");
        assert!(disk_resumed.pause_reason.is_none());

        // 3. Final stop restores the re-acquired InferenceDrainGuard cleanly
        let (stopped, _) = orch.stop_run("test_stop").await;
        assert!(stopped);
        {
            let ev = events.lock().unwrap();
            assert_eq!(ev.iter().filter(|e| *e == "restore:coordinator").count(), 2);
            assert_eq!(ev.iter().filter(|e| *e == "restore:worker-1").count(), 2);
        }
    }

    #[tokio::test]
    async fn sse_loop_telemetry_projects_all_fields_to_training_status_and_cluster_snapshot() {
        let tmp = TempDir::new().unwrap();
        let state_dir = tmp.path().join("state");
        fs::create_dir_all(&state_dir).unwrap();

        let loop_sse = serde_json::json!({
            "timestamp_utc": "2026-12-27T02:15:00Z",
            "run_id": "run-loop-sse",
            "state": "running",
            "parallelism_mode": "pipeline_1f1b",
            "workload": "dpo",
            "trainer_backend": "native",
            "step": 45,
            "total_steps": 60,
            "loss": 0.94,
            "eval_loss": 0.91,
            "tokens_per_sec": 420.0,
            "continuous_enabled": true,
            "round": 3,
            "completed_rounds": 2,
            "loop_health": "healthy",
            "pause_reason": null,
            "best_eval_loss": 0.89,
            "best_adapter_version": "round_2",
            "rollback_count": 1,
            "consecutive_failures": 0,
            "consecutive_rejections": 1,
            "promoted_count": 2,
            "nodes": [],
            "host_pid": 9090
        });

        let app = Router::new().route(
            "/api/v1/events",
            get({
                let payload = loop_sse.to_string();
                move || {
                    let p = payload.clone();
                    async move {
                        let stream = futures_util::stream::iter(vec![Ok::<Event, Infallible>(
                            Event::default().id("1").event("status").data(p),
                        )]);
                        Sse::new(stream).keep_alive(KeepAlive::default())
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let orch = Arc::new(ContainerTrainOrchestrator::new(
            Arc::new(NoopInferenceDrainHooks),
            Arc::new(LiveContainerProcessLauncher),
            false,
        ));
        let ep = orch.fsm.lock().unwrap().begin_run("run-loop-sse").unwrap();
        orch.fsm
            .lock()
            .unwrap()
            .transition(ep, ContainerTrainState::DrainingInference, "d")
            .unwrap();
        orch.fsm
            .lock()
            .unwrap()
            .transition(ep, ContainerTrainState::Launching, "l")
            .unwrap();
        orch.fsm
            .lock()
            .unwrap()
            .transition(ep, ContainerTrainState::Running, "r")
            .unwrap();

        let (tx, rx) = watch::channel(false);
        let orch_cb = Arc::clone(&orch);
        let state_dir_cb = state_dir.clone();
        let sub = spawn_sse_telemetry_subscriber(
            format!("http://{addr}"),
            ep,
            rx,
            Arc::new(move |epoch, snap| {
                let _ = orch_cb.record_telemetry(epoch, snap.clone());
                let _ = write_training_status_from_telemetry(
                    &state_dir_cb,
                    &snap,
                    "Qwen/Qwen2.5-14B",
                    ContainerRuntimeMode::DockerNat,
                    9090,
                );
            }),
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while std::time::Instant::now() < deadline {
            if orch.snapshot().round == 3 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = tx.send(true);
        sub.abort();
        srv.abort();

        let orch_snap = orch.snapshot();
        assert!(orch_snap.continuous_enabled);
        assert_eq!(orch_snap.round, 3);
        assert_eq!(orch_snap.completed_rounds, 2);
        assert_eq!(orch_snap.loop_health, "healthy");
        assert!(orch_snap.pause_reason.is_none());
        assert_eq!(orch_snap.best_eval_loss, Some(0.89));
        assert_eq!(orch_snap.best_adapter_version.as_deref(), Some("round_2"));
        assert_eq!(orch_snap.rollback_count, 1);
        assert_eq!(orch_snap.consecutive_failures, 0);
        assert_eq!(orch_snap.consecutive_rejections, 1);

        let disk_raw = fs::read_to_string(state_dir.join("training-status.json")).unwrap();
        let disk_val: serde_json::Value = serde_json::from_str(&disk_raw).unwrap();
        assert_eq!(disk_val["continuousEnabled"], true);
        assert_eq!(disk_val["round"], 3);
        assert_eq!(disk_val["completedRounds"], 2);
        assert_eq!(disk_val["loopHealth"], "healthy");
        assert!(disk_val.get("pauseReason").is_none() || disk_val["pauseReason"].is_null());
        assert_eq!(disk_val["bestEvalLoss"], 0.89);
        assert_eq!(disk_val["bestTestingLoss"], 0.89);
        assert_eq!(disk_val["bestAdapterVersion"], "round_2");
        assert_eq!(disk_val["rollbackCount"], 1);
        assert_eq!(disk_val["consecutiveFailures"], 0);
        assert_eq!(disk_val["consecutiveRejections"], 1);
        assert_eq!(disk_val["promotedCount"], 2);
    }

    #[tokio::test]
    async fn continuous_sse_subscriber_stays_connected_across_transient_error_and_stops_on_circuit_open() {
        let round1 = serde_json::json!({
            "timestamp_utc": "2026-12-27T02:20:00Z",
            "run_id": "run-cont-sse",
            "state": "running",
            "continuous_enabled": true,
            "round": 1,
            "completed_rounds": 1,
            "loop_health": "healthy"
        });
        // Transient error frame (`event: error` maps to state="failed" without circuit_open!)
        let transient_err = serde_json::json!({
            "timestamp_utc": "2026-12-27T02:20:02Z",
            "run_id": "run-cont-sse",
            "code": "TRANSIENT_STEP_RETRY",
            "message": "Simulated Wi-Fi TCP RST; recovering in-process"
        });
        let round2_recovered = serde_json::json!({
            "timestamp_utc": "2026-12-27T02:20:05Z",
            "run_id": "run-cont-sse",
            "state": "running",
            "continuous_enabled": true,
            "round": 2,
            "completed_rounds": 2,
            "loop_health": "healthy",
            "best_eval_loss": 0.84,
            "best_adapter_version": "round_2"
        });
        let circuit_open = serde_json::json!({
            "timestamp_utc": "2026-12-27T02:20:10Z",
            "run_id": "run-cont-sse",
            "state": "failed",
            "continuous_enabled": true,
            "round": 3,
            "completed_rounds": 2,
            "loop_health": "circuit_open",
            "consecutive_failures": 5,
            "cluster_error": "Circuit breaker open after 5 consecutive failures"
        });

        let app = Router::new().route(
            "/api/v1/events",
            get({
                let f1 = round1.to_string();
                let f2 = transient_err.to_string();
                let f3 = round2_recovered.to_string();
                let f4 = circuit_open.to_string();
                move || {
                    let s1 = f1.clone();
                    let s2 = f2.clone();
                    let s3 = f3.clone();
                    let s4 = f4.clone();
                    async move {
                        let stream = futures_util::stream::iter(vec![
                            Ok::<Event, Infallible>(Event::default().id("1").event("status").data(s1)),
                            Ok::<Event, Infallible>(Event::default().id("2").event("error").data(s2)),
                            Ok::<Event, Infallible>(Event::default().id("3").event("status").data(s3)),
                            Ok::<Event, Infallible>(Event::default().id("4").event("status").data(s4)),
                        ]);
                        Sse::new(stream).keep_alive(KeepAlive::default())
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let seen: Arc<Mutex<Vec<ContainerTelemetrySnapshot>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_cb = Arc::clone(&seen);
        let (tx, rx) = watch::channel(false);
        let sub = spawn_sse_telemetry_subscriber_with_options(
            format!("http://{addr}"),
            1,
            rx,
            Arc::new(move |_ep, snap| {
                seen_cb.lock().unwrap().push(snap);
            }),
            true,
        );

        let completed_in_time = tokio::time::timeout(Duration::from_secs(3), sub).await;
        let _ = tx.send(true);
        srv.abort();

        assert!(
            completed_in_time.is_ok(),
            "Continuous SSE subscriber must exit cleanly once circuit_open arrives"
        );
        let frames = seen.lock().unwrap();
        assert_eq!(
            frames.len(),
            4,
            "Must receive round 1, transient error, post-recovery round 2, AND terminal circuit_open without disconnecting early"
        );
        assert_eq!(frames[0].round, 1);
        assert_eq!(frames[1].state, "failed");
        assert!(frames[1]
            .cluster_error
            .as_deref()
            .unwrap_or("")
            .contains("TRANSIENT_STEP_RETRY"));
        assert_eq!(frames[2].round, 2);
        assert_eq!(frames[2].completed_rounds, 2);
        assert_eq!(frames[2].best_adapter_version.as_deref(), Some("round_2"));
        assert_eq!(frames[3].loop_health, "circuit_open");
    }
}
