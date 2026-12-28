//! Capability probing and binary resolution for stock `llama-server b13642+` and
//! Phase 1D generalized Strata C++/CUDA drop-in binaries (`<engine_dir>/strata/llama-server`).

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

/// Empirically verified or probed `--moe-cache-mib` allocation behavior across multi-GPU RPC topologies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub enum MoeCacheSplitBehavior {
    /// Unprobed binary: enforce doubly-safe bound `M_cli <= min(C0_avail, S_i / w_i)`.
    #[default]
    UnprobedConservative,
    /// Splits `--moe-cache-mib` proportionally across all devices like `--tensor-split`:
    /// enforce `M_cli <= min(C0_avail / w_0, S_i / w_i)`.
    ProportionalAllGpus,
    /// Empirically verified on real shipped `b13642` via live `-lv 4` loopback `CUDA0,RPC0` probe
    /// (`-ncmoe 34 --moe-cache-mib 2048` -> `CUDA0 = 2045.36 MiB`, `RPC0 = 0 MiB`):
    /// allocates MoE cache strictly on Coordinator devices holding CPU-offloaded MoE layers.
    CpuMoeDevicesOnly,
    /// Phase 1D generalized Strata binary accepting per-device list `--moe-cache-mib M0,M1,...`.
    PerDeviceList,
}

/// Probed runtime capabilities of a concrete `llama-server` executable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataBinaryCaps {
    pub binary_path: PathBuf,
    pub is_strata_accelerated: bool,
    pub supports_moe_cache: bool,
    pub moe_cache_split_behavior: MoeCacheSplitBehavior,
    pub supports_cuda_mailbox: bool,
    pub supports_moe_cache_metrics: bool,
    pub supports_ncffn: bool,
    pub supports_dio: bool,
    pub supports_lazy_mode: bool,
    /// Strictly `false` on Windows (`llama.cpp` `--kv-offload-dir` is Linux/macOS-only).
    pub supports_kv_offload_dir: bool,
    pub supports_fit_flag: bool,
    pub build_signature: String,
}

impl StrataBinaryCaps {
    /// Empirically verified capability profile for shipped stock `llama-server b13642`.
    pub fn stock_b13642(binary_path: PathBuf) -> Self {
        Self {
            binary_path,
            is_strata_accelerated: false,
            supports_moe_cache: true,
            moe_cache_split_behavior: MoeCacheSplitBehavior::CpuMoeDevicesOnly,
            supports_cuda_mailbox: false,
            supports_moe_cache_metrics: false,
            supports_ncffn: true,
            supports_dio: true,
            supports_lazy_mode: true,
            supports_kv_offload_dir: false,
            supports_fit_flag: true,
            build_signature: "stock-b13642".to_string(),
        }
    }

    /// Capability profile for the Phase 1D generalized Strata C++/CUDA drop-in binary.
    pub fn strata_accelerated(binary_path: PathBuf) -> Self {
        Self {
            binary_path,
            is_strata_accelerated: true,
            supports_moe_cache: true,
            moe_cache_split_behavior: MoeCacheSplitBehavior::PerDeviceList,
            supports_cuda_mailbox: true,
            supports_moe_cache_metrics: true,
            supports_ncffn: true,
            supports_dio: true,
            supports_lazy_mode: true,
            supports_kv_offload_dir: false,
            supports_fit_flag: true,
            build_signature: "strata-accelerated-b13642".to_string(),
        }
    }
}

impl Default for StrataBinaryCaps {
    fn default() -> Self {
        let exe = if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        };
        Self::stock_b13642(PathBuf::from(exe))
    }
}

/// Resolves the preferred `llama-server` executable in strict priority order:
/// 1. `OFLO_STRATA_LLAMA_SERVER_EXE` environment override (when pointing to an existing file)
/// 2. `<engine_dir>/strata/llama-server[.exe]` (or `<engine_dir>/strata/bin/llama-server[.exe]`)
/// 3. Standard `crate::engine::resolve_llama_server_exe(engine_dir)`.
pub fn resolve_strata_or_standard_exe(engine_dir: &Path) -> PathBuf {
    if let Ok(env_exe) = env::var("OFLO_STRATA_LLAMA_SERVER_EXE") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return p;
        }
    }
    let exe_name = if cfg!(windows) {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let strata_candidates = [
        engine_dir.join("strata").join(exe_name),
        engine_dir.join("strata").join("bin").join(exe_name),
    ];
    for cand in &strata_candidates {
        if cand.is_file() {
            return cand.clone();
        }
    }
    crate::engine::resolve_llama_server_exe(engine_dir)
}

/// Parses `llama-server --help` output into deterministic [`StrataBinaryCaps`].
///
/// - When `--moe-cache-mib M0,M1` or `--moe-cache-per-device` is detected -> `PerDeviceList`.
/// - When `--moe-cache-mib` is present without per-device list -> `CpuMoeDevicesOnly`
///   (empirically verified on shipped `b13642`).
/// - `--kv-offload-dir` is strictly forced `false` when `os_is_windows == true`.
pub fn parse_help_text_into_caps(
    binary_path: &Path,
    help_text: &str,
    os_is_windows: bool,
) -> StrataBinaryCaps {
    let lower = help_text.to_ascii_lowercase();
    let supports_moe_cache = lower.contains("--moe-cache-mib");
    let has_per_device_list = lower.contains("--moe-cache-per-device")
        || lower.contains("--moe-cache-mib m0,m1")
        || lower.contains("--moe-cache-mib c0,c1")
        || lower.contains("--moe-cache-mib <m0,m1")
        || lower.contains("--moe-cache-mib <c0,c1");
    let supports_cuda_mailbox = lower.contains("--strata-mailbox");
    let supports_moe_cache_metrics =
        lower.contains("moe_cache_hits") || lower.contains("--strata-metrics") || supports_cuda_mailbox;
    let supports_ncffn = lower.contains("-ncffn") || lower.contains("--n-cpu-ffn");
    let supports_dio = lower.contains("--load-mode") && lower.contains("dio");
    let supports_lazy_mode = lower.contains("--lazy-mode");
    let supports_kv_offload_dir = !os_is_windows && lower.contains("--kv-offload-dir");
    let supports_fit_flag = lower.contains("--fit");

    let moe_cache_split_behavior = if has_per_device_list {
        MoeCacheSplitBehavior::PerDeviceList
    } else if supports_moe_cache {
        MoeCacheSplitBehavior::CpuMoeDevicesOnly
    } else {
        MoeCacheSplitBehavior::UnprobedConservative
    };

    let is_strata_accelerated = supports_cuda_mailbox || has_per_device_list;
    let build_signature = extract_build_signature(help_text, is_strata_accelerated);

    StrataBinaryCaps {
        binary_path: binary_path.to_path_buf(),
        is_strata_accelerated,
        supports_moe_cache,
        moe_cache_split_behavior,
        supports_cuda_mailbox,
        supports_moe_cache_metrics,
        supports_ncffn,
        supports_dio,
        supports_lazy_mode,
        supports_kv_offload_dir,
        supports_fit_flag,
        build_signature,
    }
}

fn extract_build_signature(help_text: &str, is_strata_accelerated: bool) -> String {
    for line in help_text.lines().take(24) {
        let trimmed = line.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.contains("version:") || lower.contains("build") {
            return trimmed.chars().take(96).collect();
        }
    }
    if is_strata_accelerated {
        "strata-accelerated".to_string()
    } else {
        "stock-llama-server".to_string()
    }
}

type ProbeCacheKey = (PathBuf, u64, Option<SystemTime>);

fn probe_cache() -> &'static Mutex<FxHashMap<ProbeCacheKey, StrataBinaryCaps>> {
    static CACHE: OnceLock<Mutex<FxHashMap<ProbeCacheKey, StrataBinaryCaps>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(FxHashMap::default()))
}

#[cfg(windows)]
fn suppress_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(windows))]
fn suppress_window(_cmd: &mut Command) {}

/// Probes `binary_path --help` with an in-process `(path, len, mtime)` cache.
/// Falls back cleanly to [`StrataBinaryCaps::stock_b13642`] when the binary is not yet staged.
pub fn probe_binary_caps(binary_path: &Path) -> StrataBinaryCaps {
    let Ok(meta) = fs::metadata(binary_path) else {
        return StrataBinaryCaps::stock_b13642(binary_path.to_path_buf());
    };
    if !meta.is_file() {
        return StrataBinaryCaps::stock_b13642(binary_path.to_path_buf());
    }
    let key: ProbeCacheKey = (
        binary_path.to_path_buf(),
        meta.len(),
        meta.modified().ok(),
    );
    if let Ok(guard) = probe_cache().lock() {
        if let Some(cached) = guard.get(&key) {
            return cached.clone();
        }
    }

    let mut cmd = Command::new(binary_path);
    cmd.arg("--help");
    suppress_window(&mut cmd);

    let caps = match cmd.output() {
        Ok(output) => {
            let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
            if !output.stderr.is_empty() {
                text.push('\n');
                text.push_str(&String::from_utf8_lossy(&output.stderr));
            }
            if text.trim().is_empty() {
                StrataBinaryCaps::stock_b13642(binary_path.to_path_buf())
            } else {
                parse_help_text_into_caps(binary_path, &text, cfg!(windows))
            }
        }
        Err(_) => StrataBinaryCaps::stock_b13642(binary_path.to_path_buf()),
    };

    if let Ok(mut guard) = probe_cache().lock() {
        guard.insert(key, caps.clone());
    }
    caps
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stock_help_defaults_to_cpu_moe_devices_only_and_suppresses_windows_kv_offload() {
        let help = "usage: llama-server\n  --load-mode auto|none|mmap|dio\n  --lazy-mode auto|on|off\n  -cmoe, --cpu-moe\n  -ncmoe N\n  -ncffn N\n  --moe-cache-mib N\n  --moe-cache-cpu-share F\n  --kv-offload-dir DIR\n  --fit on|off\n";
        let win_caps = parse_help_text_into_caps(Path::new("llama-server.exe"), help, true);
        assert!(!win_caps.is_strata_accelerated);
        assert!(win_caps.supports_moe_cache);
        assert_eq!(
            win_caps.moe_cache_split_behavior,
            MoeCacheSplitBehavior::CpuMoeDevicesOnly
        );
        assert!(win_caps.supports_dio);
        assert!(win_caps.supports_lazy_mode);
        assert!(win_caps.supports_ncffn);
        assert!(
            !win_caps.supports_kv_offload_dir,
            "Windows must never enable --kv-offload-dir"
        );

        let linux_caps = parse_help_text_into_caps(Path::new("llama-server"), help, false);
        assert!(linux_caps.supports_kv_offload_dir);
    }

    #[test]
    fn strata_accelerated_help_detects_per_device_list_and_cuda_mailbox() {
        let help = "usage: llama-server (strata)\n  --load-mode auto|none|mmap|dio\n  --lazy-mode auto|on|off\n  --moe-cache-mib M0,M1\n  --strata-mailbox\n  --fit on|off\n";
        let caps = parse_help_text_into_caps(Path::new("strata/llama-server.exe"), help, true);
        assert!(caps.is_strata_accelerated);
        assert_eq!(
            caps.moe_cache_split_behavior,
            MoeCacheSplitBehavior::PerDeviceList
        );
        assert!(caps.supports_cuda_mailbox);
        assert!(caps.supports_moe_cache_metrics);
        assert!(!caps.supports_kv_offload_dir);
    }
}
