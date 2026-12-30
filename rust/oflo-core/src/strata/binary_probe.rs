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

/// Probed runtime capabilities of a concrete `llama-server` or native Oflo v8 executable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrataBinaryCaps {
    pub binary_path: PathBuf,
    /// True when the binary is native clean-slate `oflo-engine` / `oflo-rpc` v8 (zero llama.cpp).
    #[serde(default)]
    pub is_oflo_v8: bool,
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
    /// True when the binary exposes Patch `0003` `--strata-dio-qd N` pooled overlapped DirectIO.
    #[serde(default)]
    pub supports_async_dio_qd: bool,
    /// Maximum supported DirectIO queue depth (`8` stock b13642, `32` with Patch `0003`).
    #[serde(default = "default_stock_dio_max_qd")]
    pub dio_max_qd: u32,
    /// Speculative decoding engines advertised in `--spec-type` help text.
    #[serde(default)]
    pub supported_spec_types: Vec<String>,
    pub build_signature: String,
}

fn default_stock_dio_max_qd() -> u32 {
    8
}

fn default_b13642_spec_types() -> Vec<String> {
    vec![
        "draft-mtp".to_string(),
        "ngram-mod".to_string(),
        "ngram-map-k4v".to_string(),
        "ngram-map-k".to_string(),
        "ngram-simple".to_string(),
    ]
}

impl StrataBinaryCaps {
    /// Empirically verified capability profile for shipped stock `llama-server b13642`.
    pub fn stock_b13642(binary_path: PathBuf) -> Self {
        Self {
            binary_path,
            is_oflo_v8: false,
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
            supports_async_dio_qd: false,
            dio_max_qd: 8,
            supported_spec_types: default_b13642_spec_types(),
            build_signature: "stock-b13642".to_string(),
        }
    }

    /// Capability profile for the Phase 1D generalized Strata C++/CUDA drop-in binary.
    pub fn strata_accelerated(binary_path: PathBuf) -> Self {
        Self {
            binary_path,
            is_oflo_v8: false,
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
            supports_async_dio_qd: true,
            dio_max_qd: 32,
            supported_spec_types: default_b13642_spec_types(),
            build_signature: "strata-accelerated-b13642".to_string(),
        }
    }

    /// Capability profile for native clean-slate Oflo v8 Blackwell `oflo-engine` / `oflo-rpc`.
    pub fn oflo_v8_blackwell(binary_path: PathBuf) -> Self {
        Self {
            binary_path,
            is_oflo_v8: true,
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
            supports_async_dio_qd: true,
            dio_max_qd: 64,
            supported_spec_types: default_b13642_spec_types(),
            build_signature: "oflo-v8-blackwell".to_string(),
        }
    }

    pub fn supports_spec_type(&self, kind: &str) -> bool {
        self.supported_spec_types
            .iter()
            .any(|s| s.eq_ignore_ascii_case(kind))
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

/// Resolves the preferred `rpc-server` executable in strict priority order:
/// 1. `OFLO_STRATA_RPC_SERVER_EXE` environment override (when pointing to an existing file)
/// 2. `<engine_dir>/strata/rpc-server[.exe]` (or `<engine_dir>/strata/bin/rpc-server[.exe]`)
/// 3. Standard `crate::engine::resolve_rpc_server_exe(engine_dir)`.
pub fn resolve_strata_or_standard_rpc_exe(engine_dir: &Path) -> PathBuf {
    if let Ok(env_exe) = env::var("OFLO_STRATA_RPC_SERVER_EXE") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return p;
        }
    }
    let names: [&str; 2] = if cfg!(windows) {
        ["ggml-rpc-server.exe", "rpc-server.exe"]
    } else {
        ["ggml-rpc-server", "rpc-server"]
    };
    let strata_dirs = [engine_dir.join("strata"), engine_dir.join("strata").join("bin")];
    for dir in &strata_dirs {
        for exe_name in names {
            let cand = dir.join(exe_name);
            if cand.is_file() {
                return cand;
            }
        }
    }
    crate::engine::resolve_rpc_server_exe(engine_dir)
}

/// Resolves the preferred inference executable with Oflo v8 preference and full Strata /
/// `llama-server` fallback:
/// 1. `OFLO_V8_ENGINE_EXE` environment override
/// 2. `<engine_dir>/oflo-engine[.exe]`, `<engine_dir>/bin/oflo-engine[.exe]`, `<engine_dir>/v8/oflo-engine[.exe]`
/// 3. Fallback to [`resolve_strata_or_standard_exe`].
pub fn resolve_oflo_v8_or_strata_exe(engine_dir: &Path) -> PathBuf {
    if let Ok(env_exe) = env::var("OFLO_V8_ENGINE_EXE") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return p;
        }
    }
    let exe_name = if cfg!(windows) {
        "oflo-engine.exe"
    } else {
        "oflo-engine"
    };
    let candidates = [
        engine_dir.join(exe_name),
        engine_dir.join("bin").join(exe_name),
        engine_dir.join("v8").join(exe_name),
    ];
    for cand in &candidates {
        if cand.is_file() {
            return cand.clone();
        }
    }
    resolve_strata_or_standard_exe(engine_dir)
}

/// Resolves the preferred RPC worker executable with Oflo v8 `oflo-rpc` preference and full
/// Strata / `ggml-rpc-server` / `rpc-server` fallback.
pub fn resolve_oflo_v8_or_strata_rpc_exe(engine_dir: &Path) -> PathBuf {
    if let Ok(env_exe) = env::var("OFLO_V8_RPC_EXE") {
        let p = PathBuf::from(env_exe.trim());
        if p.is_file() {
            return p;
        }
    }
    let exe_name = if cfg!(windows) {
        "oflo-rpc.exe"
    } else {
        "oflo-rpc"
    };
    let candidates = [
        engine_dir.join(exe_name),
        engine_dir.join("bin").join(exe_name),
        engine_dir.join("v8").join(exe_name),
    ];
    for cand in &candidates {
        if cand.is_file() {
            return cand.clone();
        }
    }
    resolve_strata_or_standard_rpc_exe(engine_dir)
}

/// Parses JSON output emitted by `oflo-engine --oflo-v8-caps` or `oflo-rpc --oflo-v8-caps`.
pub fn parse_oflo_v8_caps_json(binary_path: &Path, json_text: &str) -> Option<StrataBinaryCaps> {
    let val: serde_json::Value = serde_json::from_str(json_text.trim()).ok()?;
    let engine = val.get("engine").and_then(|v| v.as_str()).unwrap_or("");
    let zero_llama = val
        .get("zeroLlamaCpp")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !zero_llama && engine != "oflo-engine" && engine != "oflo-rpc" {
        return None;
    }
    let mut caps = StrataBinaryCaps::oflo_v8_blackwell(binary_path.to_path_buf());
    let version = val
        .get("version")
        .and_then(|v| v.as_str())
        .unwrap_or("8.0.0");
    let tag = if engine.is_empty() {
        "oflo-v8"
    } else {
        engine
    };
    caps.build_signature = format!("{tag}-{version}");
    Some(caps)
}

fn is_oflo_v8_binary_name(binary_path: &Path) -> bool {
    binary_path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|n| {
            let lower = n.to_ascii_lowercase();
            lower.starts_with("oflo-engine") || lower.starts_with("oflo-rpc")
        })
}

/// Parses `llama-server --help` output into deterministic [`StrataBinaryCaps`].
///
/// - When `--moe-cache-mib N[,M1,...]`, `M0,M1`, or `--moe-cache-per-device` is detected -> `PerDeviceList`.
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
        || lower.contains("--moe-cache-mib n[,m1")
        || lower.contains("--moe-cache-mib m0,m1")
        || lower.contains("--moe-cache-mib m0[,m1")
        || lower.contains("--moe-cache-mib c0,c1")
        || lower.contains("--moe-cache-mib <m0,m1")
        || lower.contains("--moe-cache-mib <c0,c1")
        || lower.contains("per-device list m0,m1");
    let supports_cuda_mailbox = lower.contains("--strata-mailbox");
    let supports_async_dio_qd = lower.contains("--strata-dio-qd");
    let dio_max_qd = if supports_async_dio_qd { 32 } else { 8 };
    let supports_moe_cache_metrics =
        lower.contains("moe_cache_hits") || lower.contains("--strata-metrics") || supports_cuda_mailbox;
    let supports_ncffn = lower.contains("-ncffn") || lower.contains("--n-cpu-ffn");
    let supports_dio = lower.contains("--load-mode") && lower.contains("dio");
    let supports_lazy_mode = lower.contains("--lazy-mode");
    let supports_kv_offload_dir = !os_is_windows && lower.contains("--kv-offload-dir");
    let supports_fit_flag = lower.contains("--fit");

    let mut supported_spec_types = Vec::new();
    for spec_name in [
        "draft-mtp",
        "draft-simple",
        "ngram-mod",
        "ngram-map-k4v",
        "ngram-map-k",
        "ngram-simple",
        "ngram-cache",
    ] {
        if lower.contains(spec_name) {
            supported_spec_types.push(spec_name.to_string());
        }
    }
    if supported_spec_types.is_empty() && lower.contains("--spec-type") {
        supported_spec_types.push("ngram-simple".to_string());
    }

    let moe_cache_split_behavior = if has_per_device_list {
        MoeCacheSplitBehavior::PerDeviceList
    } else if supports_moe_cache {
        MoeCacheSplitBehavior::CpuMoeDevicesOnly
    } else {
        MoeCacheSplitBehavior::UnprobedConservative
    };

    let is_strata_accelerated =
        supports_cuda_mailbox || has_per_device_list || supports_async_dio_qd;
    let build_signature = extract_build_signature(help_text, is_strata_accelerated);

    StrataBinaryCaps {
        binary_path: binary_path.to_path_buf(),
        is_oflo_v8: false,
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
        supports_async_dio_qd,
        dio_max_qd,
        supported_spec_types,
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

    // Native Oflo v8 binaries expose JSON capabilities via `--oflo-v8-caps`.
    if is_oflo_v8_binary_name(binary_path) {
        let mut v8_cmd = Command::new(binary_path);
        v8_cmd.arg("--oflo-v8-caps");
        suppress_window(&mut v8_cmd);
        if let Ok(output) = v8_cmd.output() {
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout);
                if let Some(v8_caps) = parse_oflo_v8_caps_json(binary_path, &text) {
                    if let Ok(mut guard) = probe_cache().lock() {
                        guard.insert(key, v8_caps.clone());
                    }
                    return v8_caps;
                }
            }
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
        let help = "usage: llama-server (strata)\n  --load-mode auto|none|mmap|dio\n  --lazy-mode auto|on|off\n  --moe-cache-mib N[,M1,...]  per-device list M0,M1,...\n  --strata-mailbox\n  --strata-dio-qd N\n  --spec-type none,draft-mtp,ngram-simple,ngram-map-k4v,ngram-mod\n  --fit on|off\n";
        let caps = parse_help_text_into_caps(Path::new("strata/llama-server.exe"), help, true);
        assert!(caps.is_strata_accelerated);
        assert_eq!(
            caps.moe_cache_split_behavior,
            MoeCacheSplitBehavior::PerDeviceList
        );
        assert!(caps.supports_cuda_mailbox);
        assert!(caps.supports_async_dio_qd);
        assert_eq!(caps.dio_max_qd, 32);
        assert!(caps.supports_moe_cache_metrics);
        assert!(caps.supports_spec_type("ngram-mod"));
        assert!(caps.supports_spec_type("ngram-map-k4v"));
        assert!(caps.supports_spec_type("ngram-simple"));
        assert!(!caps.supports_kv_offload_dir);
    }

    #[test]
    fn oflo_v8_blackwell_caps_and_json_probe_parsing() {
        let caps = StrataBinaryCaps::oflo_v8_blackwell(PathBuf::from("oflo-engine.exe"));
        assert!(caps.is_oflo_v8);
        assert!(caps.is_strata_accelerated);
        assert_eq!(caps.dio_max_qd, 64);
        assert_eq!(
            caps.moe_cache_split_behavior,
            MoeCacheSplitBehavior::PerDeviceList
        );
        assert!(!caps.supports_kv_offload_dir);

        let sample_json = r#"{"engine":"oflo-engine","version":"8.0.0","zeroLlamaCpp":true,"zeroCudart":true,"hasCuda":true}"#;
        let parsed = parse_oflo_v8_caps_json(Path::new("oflo-engine.exe"), sample_json)
            .expect("should parse --oflo-v8-caps JSON");
        assert!(parsed.is_oflo_v8);
        assert_eq!(parsed.build_signature, "oflo-engine-8.0.0");
        assert_eq!(parsed.dio_max_qd, 64);

        assert!(parse_oflo_v8_caps_json(Path::new("llama-server.exe"), "not json").is_none());
    }
}
