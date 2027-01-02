//! Standalone `oflo-rpc` stage worker binary backed by the real `oflo-engine` runtime.
//!
//! Drop-in CLI replacement for `ggml-rpc-server.exe` / `rpc-server.exe` invoked by
//! `oflo-core::cluster::worker_agent` behind `rpc_guard` (`:50052 -> :50053`):
//! ```text
//! oflo-rpc --host 127.0.0.1 --port 50053 --cache -t 8 -d CUDA0
//! ```

use oflo_cuda::{ExecutionTrack, OfloGpuCapabilities};
use oflo_engine::{EngineStageRpcExecutor, HardwareBudgetSpec, OfloEngine};
use oflo_rpc::{
    spawn_rpc_server, CheckpointSsmPayload, KvRollbackPayload, LoadPlanRequest, LoadPlanResponse,
    RpcErrorCode, RpcServerConfig, RpcStageFrameHeader, StageExecutor, OFRP_PROTOCOL_VER,
};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Real stage worker executor that dynamically loads an [`OfloEngine`] layer range on
/// `OpKind::LoadPlan`, enforces `ValidatedModelContract` SHA-256 `contract_digest` parity,
/// and delegates `ForwardStage`, `KvRollback`, and `CheckpointSsm` to [`EngineStageRpcExecutor`].
type LoadedStageKey = (u16, u16, u16, [u8; 32]);

struct DynamicEngineStageExecutor {
    device_hint: String,
    mem_limit_mb: u64,
    loaded_key: Mutex<Option<LoadedStageKey>>,
    inner: Mutex<Option<EngineStageRpcExecutor>>,
}

impl DynamicEngineStageExecutor {
    fn with_vram_mb(device_hint: impl Into<String>, mem_limit_mb: u64) -> Self {
        Self {
            device_hint: device_hint.into(),
            mem_limit_mb,
            loaded_key: Mutex::new(None),
            inner: Mutex::new(None),
        }
    }

    fn resolve_local_model_path(raw_path: &str) -> std::path::PathBuf {
        let direct = Path::new(raw_path);
        if direct.is_file() {
            return direct.to_path_buf();
        }
        let Some(fname) = direct.file_name().and_then(|n| n.to_str()) else {
            return direct.to_path_buf();
        };
        let mut roots: Vec<std::path::PathBuf> = Vec::new();
        if let Ok(cache) = std::env::var("OFLO_CACHE") {
            if !cache.trim().is_empty() {
                roots.push(std::path::PathBuf::from(cache.trim()));
            }
        }
        if let Some(home) = std::env::var_os("USERPROFILE")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(std::path::PathBuf::from))
        {
            let state_cfg = home.join("local-aide").join("state").join("oflo-config.json");
            if let Ok(raw) = std::fs::read_to_string(&state_cfg) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    if let Some(arr) = val.get("ggufModelDirs").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Some(s) = item.as_str() {
                                if !s.trim().is_empty() {
                                    roots.push(std::path::PathBuf::from(s.trim()));
                                }
                            }
                        }
                    }
                }
            }
            roots.push(home.join("local-aide").join("cluster-workspace").join("models"));
            roots.push(home.join("local-aide").join("models"));
        }
        #[cfg(windows)]
        for drive in ["D:\\models", "C:\\models", "E:\\models", "F:\\models"] {
            let p = std::path::PathBuf::from(drive);
            if p.is_dir() {
                roots.push(p);
            }
        }
        fn find_recursive(dir: &Path, target: &str, depth: u8) -> Option<std::path::PathBuf> {
            if depth == 0 || !dir.is_dir() {
                return None;
            }
            let Ok(rd) = std::fs::read_dir(dir) else {
                return None;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if p.is_file() {
                    if p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case(target))
                    {
                        return Some(p);
                    }
                } else if p.is_dir() {
                    if let Some(found) = find_recursive(&p, target, depth - 1) {
                        return Some(found);
                    }
                }
            }
            None
        }
        for root in roots {
            if let Some(found) = find_recursive(&root, fname, 4) {
                return found;
            }
        }
        direct.to_path_buf()
    }

    fn build_budget(&self, plan: &LoadPlanRequest) -> HardwareBudgetSpec {
        let hint = if !plan.device_hint.trim().is_empty() {
            plan.device_hint.trim()
        } else {
            self.device_hint.trim()
        };
        let mut budget = if hint.eq_ignore_ascii_case("cpu")
            || hint.to_ascii_lowercase().starts_with("cpu")
        {
            let caps = OfloGpuCapabilities::probe_with_override(0, Some(ExecutionTrack::CpuAvx2));
            HardwareBudgetSpec::from_gpu_caps(&caps)
        } else {
            HardwareBudgetSpec::detect_local()
        };

        if plan.max_context > 0 {
            budget.max_context_tokens = plan.max_context as usize;
        }

        let cap_mb = match (plan.vram_budget_mb, self.mem_limit_mb) {
            (0, m) => m,
            (p, 0) => p,
            (p, m) => p.min(m),
        };
        if cap_mb > 0 && budget.has_cuda {
            let cap_bytes = cap_mb.saturating_mul(1024 * 1024);
            if cap_bytes < budget.total_vram_bytes {
                budget.total_vram_bytes = cap_bytes;
                budget.wddm_headroom_bytes = budget
                    .wddm_headroom_bytes
                    .min(cap_bytes.saturating_sub(256 * 1024 * 1024));
            }
        }
        budget
    }
}

impl StageExecutor for DynamicEngineStageExecutor {
    fn device_name(&self) -> String {
        if let Some(exec) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            exec.device_name()
        } else {
            self.device_hint.clone()
        }
    }

    fn free_vram_mb(&self) -> u64 {
        if let Some(exec) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let reported = exec.free_vram_mb();
            if reported > 0 {
                return reported;
            }
        }
        self.mem_limit_mb
    }

    fn load_plan(&self, plan: &LoadPlanRequest) -> Result<LoadPlanResponse, (RpcErrorCode, String)> {
        if plan.model_path.trim().is_empty() {
            return Err((
                RpcErrorCode::InvalidRequest,
                "LoadPlan model_path must not be empty".to_string(),
            ));
        }
        if plan.layer_end < plan.layer_start {
            return Err((
                RpcErrorCode::InvalidRequest,
                format!(
                    "LoadPlan invalid layer range {}..{}",
                    plan.layer_start, plan.layer_end
                ),
            ));
        }

        // Fast path: reuse already-loaded identical stage on reconnect (0 ms reload).
        let req_key = (plan.stage_id, plan.layer_start, plan.layer_end, plan.contract_digest);
        if *self.loaded_key.lock().unwrap_or_else(|e| e.into_inner()) == Some(req_key) {
            if let Some(exec) = self.inner.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                let eng = &exec.engine;
                return Ok(LoadPlanResponse {
                    stage_id: plan.stage_id,
                    layer_start: plan.layer_start,
                    layer_end: plan.layer_end,
                    hidden_dim: eng.plan.hyper.stream_width() as u32,
                    vocab_size: eng.plan.hyper.vocab_size as u32,
                    arch_name: eng.plan.hyper.raw_arch_name.clone(),
                    device_name: exec.device_name(),
                    ready: true,
                    contract_digest: eng.contract_digest(),
                });
            }
        }

        let resolved_model_path = Self::resolve_local_model_path(&plan.model_path);
        let budget = self.build_budget(plan);
        let stage_range = if plan.layer_end > plan.layer_start {
            Some(plan.layer_start as usize..plan.layer_end as usize)
        } else {
            None
        };
        let engine = OfloEngine::load_from_gguf_stage_range(
            &resolved_model_path,
            &budget,
            &[],
            stage_range,
        )
            .map_err(|e| {
                (
                    RpcErrorCode::ExecutionFailed,
                    format!("failed to load GGUF model '{}': {e}", resolved_model_path.display()),
                )
            })?;

        let local_digest = engine.contract_digest();
        if plan.contract_digest != [0u8; 32] && local_digest != plan.contract_digest {
            return Err((
                RpcErrorCode::ContractMismatch,
                format!(
                    "ValidatedModelContract digest mismatch for '{}': coordinator {:02x?} != worker {:02x?}",
                    plan.model_path,
                    &plan.contract_digest[..8],
                    &local_digest[..8]
                ),
            ));
        }

        let engine_arc = Arc::new(engine);
        let hidden_dim = engine_arc.plan.hyper.stream_width() as u32;
        let vocab_size = engine_arc.plan.hyper.vocab_size as u32;
        let arch_name = engine_arc.plan.hyper.raw_arch_name.clone();
        let exec = EngineStageRpcExecutor::new(
            engine_arc,
            plan.stage_id,
            plan.layer_start as usize,
            plan.layer_end as usize,
        );
        let device_name = exec.device_name();
        let resp = LoadPlanResponse {
            stage_id: plan.stage_id,
            layer_start: plan.layer_start,
            layer_end: plan.layer_end,
            hidden_dim,
            vocab_size,
            arch_name,
            device_name,
            ready: true,
            contract_digest: local_digest,
        };
        *self.inner.lock().unwrap_or_else(|e| e.into_inner()) = Some(exec);
        *self.loaded_key.lock().unwrap_or_else(|e| e.into_inner()) = Some(req_key);
        Ok(resp)
    }

    fn forward_stage(
        &self,
        header: &RpcStageFrameHeader,
        input_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(exec) = guard.as_ref() else {
            return Err((RpcErrorCode::StageNotLoaded, "no plan loaded".to_string()));
        };
        exec.forward_stage(header, input_payload, out_payload)
    }

    fn kv_rollback(
        &self,
        seq_id: u32,
        payload: KvRollbackPayload,
    ) -> Result<(), (RpcErrorCode, String)> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(exec) = guard.as_ref() else {
            return Err((RpcErrorCode::StageNotLoaded, "no plan loaded".to_string()));
        };
        exec.kv_rollback(seq_id, payload)
    }

    fn checkpoint_ssm(
        &self,
        seq_id: u32,
        payload: CheckpointSsmPayload,
    ) -> Result<u16, (RpcErrorCode, String)> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(exec) = guard.as_ref() else {
            return Err((RpcErrorCode::StageNotLoaded, "no plan loaded".to_string()));
        };
        exec.checkpoint_ssm(seq_id, payload)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RpcCliArgs {
    host: IpAddr,
    port: u16,
    cache_enabled: bool,
    cache_dir: Option<String>,
    threads: usize,
    device: String,
    mem_limit_mb: u64,
    cluster_epoch: u64,
    ratchet_epoch: bool,
    print_caps: bool,
    print_help: bool,
    print_version: bool,
}

impl Default for RpcCliArgs {
    fn default() -> Self {
        let env_epoch = std::env::var("OFLO_CLUSTER_EPOCH")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        Self {
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 50052,
            cache_enabled: false,
            cache_dir: std::env::var("OFLO_CACHE")
                .or_else(|_| std::env::var("LLAMA_CACHE"))
                .ok()
                .filter(|s| !s.trim().is_empty()),
            threads: std::thread::available_parallelism()
                .map(|n| n.get().max(1))
                .unwrap_or(8),
            device: "CPU".to_string(),
            mem_limit_mb: 0,
            cluster_epoch: env_epoch,
            ratchet_epoch: true,
            print_caps: false,
            print_help: false,
            print_version: false,
        }
    }
}

fn parse_host_addr(val: &str) -> Result<IpAddr, String> {
    let ip = if val.eq_ignore_ascii_case("localhost") {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        val.parse::<IpAddr>()
            .map_err(|e| format!("invalid --host '{val}': {e}"))?
    };
    oflo_rpc::validate_rpc_bind_ip(ip)
}

fn split_flag_eq(arg: &str) -> (&str, Option<&str>) {
    if let Some((flag, val)) = arg.split_once('=') {
        if flag.starts_with("--") {
            return (flag, Some(val));
        }
    }
    (arg, None)
}

fn take_value<'a>(
    raw: &'a [String],
    idx: &mut usize,
    inline_val: Option<&'a str>,
    flag_name: &str,
) -> Result<&'a str, String> {
    if let Some(v) = inline_val {
        *idx += 1;
        return Ok(v);
    }
    let val = raw
        .get(*idx + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag_name}"))?;
    *idx += 2;
    Ok(val)
}

fn parse_cli_args<I, S>(iter: I) -> Result<RpcCliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = iter.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut args = RpcCliArgs::default();
    let mut i = 0;
    while i < raw.len() {
        let (flag, inline_val) = split_flag_eq(&raw[i]);
        match flag {
            "-h" | "--help" => {
                args.print_help = true;
                i += 1;
            }
            "-V" | "--version" => {
                args.print_version = true;
                i += 1;
            }
            "--oflo-v8-caps" => {
                args.print_caps = true;
                i += 1;
            }
            "--no-ratchet" => {
                args.ratchet_epoch = false;
                i += 1;
            }
            "-H" | "--host" => {
                let val = take_value(&raw, &mut i, inline_val, "--host")?;
                args.host = parse_host_addr(val)?;
            }
            "-p" | "--port" => {
                let val = take_value(&raw, &mut i, inline_val, "--port")?;
                args.port = val
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --port '{val}': {e}"))?;
            }
            "-c" | "--cache" => {
                args.cache_enabled = true;
                if let Some(dir) = inline_val {
                    if !dir.is_empty() {
                        args.cache_dir = Some(dir.to_string());
                    }
                    i += 1;
                    continue;
                }
                // Support both flag-only `--cache` (used by worker_agent.rs) and `--cache <dir>`.
                if let Some(next) = raw.get(i + 1) {
                    if !next.starts_with('-') {
                        args.cache_dir = Some(next.clone());
                        i += 2;
                        continue;
                    }
                }
                i += 1;
            }
            "-t" | "--threads" => {
                let val = take_value(&raw, &mut i, inline_val, "-t/--threads")?;
                args.threads = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid -t/--threads '{val}': {e}"))?
                    .max(1);
            }
            "-d" | "--device" => {
                let val = take_value(&raw, &mut i, inline_val, "-d/--device")?;
                args.device = val.to_string();
            }
            "-m" | "--mem" => {
                let val = take_value(&raw, &mut i, inline_val, "-m/--mem")?;
                args.mem_limit_mb = val
                    .parse::<u64>()
                    .map_err(|e| format!("invalid -m/--mem '{val}': {e}"))?;
            }
            "--cluster-epoch" => {
                let val = take_value(&raw, &mut i, inline_val, "--cluster-epoch")?;
                args.cluster_epoch = val
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --cluster-epoch '{val}': {e}"))?;
            }
            other => {
                return Err(format!("unrecognized argument '{other}'"));
            }
        }
    }
    Ok(args)
}

fn build_caps_json(args: &RpcCliArgs) -> serde_json::Value {
    let wddm_zero_spill = std::env::var("OFLO_WDDM_ZERO_SPILL")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    serde_json::json!({
        "engine": "oflo-rpc",
        "version": "8.0.0",
        "protocol": format!("OFRP/{OFRP_PROTOCOL_VER}"),
        "zeroLlamaCpp": true,
        "zeroCudart": true,
        "wireDtypes": ["fp16", "bf16", "fp8_e4m3", "f32"],
        "supportsEpochFencing": true,
        "supportsKvRollback": true,
        "supportsCheckpointSsm": true,
        "pinnedHostBuffers": true,
        "zeroAllocSteadyState": true,
        "tcpNoDelay": true,
        "windowsDelayedAckDisabled": cfg!(windows),
        "wddmZeroSpill": wddm_zero_spill,
        "threads": args.threads,
        "cacheEnabled": args.cache_enabled,
        "memLimitMb": args.mem_limit_mb,
        "device": args.device,
    })
}

fn print_help() {
    println!(
        "oflo-rpc 8.0.0 (OFRP/{OFRP_PROTOCOL_VER}) - Oflo v8 Pinned Stage Activation RPC Worker\n\
         USAGE:\n\
           oflo-rpc [--host <IP>] [--port <PORT>] [--cache [DIR]] [-t <THREADS>] [-d <DEVICE>]\n\
                    [-m <VRAM_MB>] [--cluster-epoch <U64>] [--no-ratchet]\n\
           oflo-rpc --oflo-v8-caps"
    );
}

fn resolve_cache_dir(args: &RpcCliArgs) -> Option<String> {
    if args.cache_enabled {
        if let Some(ref dir) = args.cache_dir {
            let _ = std::fs::create_dir_all(dir);
        }
        args.cache_dir.clone()
    } else {
        None
    }
}

fn build_server_config(args: &RpcCliArgs, worker_threads: usize) -> RpcServerConfig {
    RpcServerConfig {
        bind_addr: SocketAddr::new(args.host, args.port),
        min_cluster_epoch: args.cluster_epoch,
        ratchet_epoch: args.ratchet_epoch,
        device_label: args.device.clone(),
        threads: worker_threads,
        cache_dir: resolve_cache_dir(args),
    }
}

fn main() {
    let args = match parse_cli_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("oflo-rpc error: {e}");
            std::process::exit(2);
        }
    };

    // Fast synchronous paths avoid spinning up Tokio worker threads for capability probes.
    if args.print_help {
        print_help();
        return;
    }
    if args.print_version {
        println!("oflo-rpc 8.0.0 (OFRP/{OFRP_PROTOCOL_VER})");
        return;
    }
    if args.print_caps {
        println!("{}", build_caps_json(&args));
        return;
    }

    let worker_threads = args.threads.clamp(1, 32);
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads)
        .thread_name("oflo-rpc-worker")
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("oflo-rpc failed initializing runtime ({worker_threads} threads): {e}");
            std::process::exit(1);
        }
    };

    runtime.block_on(async move {
        let cfg = build_server_config(&args, worker_threads);
        let bind_addr = cfg.bind_addr;
        let cache_label = cfg.cache_dir.clone();
        let executor = Arc::new(DynamicEngineStageExecutor::with_vram_mb(
            args.device.clone(),
            args.mem_limit_mb,
        ));
        let handle = match spawn_rpc_server(cfg, executor).await {
            Ok(h) => h,
            Err(e) => {
                eprintln!("oflo-rpc failed binding {bind_addr}: {e}");
                std::process::exit(1);
            }
        };

        eprintln!(
            "oflo-rpc listening on {} (protocol OFRP/{}, device={}, threads={}, epoch_floor={}, ratchet={}, pinned_os={}, cache={})",
            handle.local_addr,
            OFRP_PROTOCOL_VER,
            args.device,
            worker_threads,
            args.cluster_epoch,
            args.ratchet_epoch,
            handle.is_os_pinning_active(),
            cache_label.as_deref().unwrap_or("off")
        );

        let _ = tokio::signal::ctrl_c().await;
        let metrics = Arc::clone(&handle.metrics);
        handle.shutdown().await;
        eprintln!(
            "oflo-rpc shutdown (frames={}, forward_hops={}, zero_alloc_hops={}, rejected_epoch={}, bytes_rx={}, bytes_tx={})",
            metrics.frames_processed.load(Ordering::Relaxed),
            metrics.forward_stage_frames.load(Ordering::Relaxed),
            metrics.hops_zero_alloc.load(Ordering::Relaxed),
            metrics.frames_rejected_epoch.load(Ordering::Relaxed),
            metrics.bytes_rx.load(Ordering::Relaxed),
            metrics.bytes_tx.load(Ordering::Relaxed),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_worker_agent_exact_cli_args() {
        let parsed = parse_cli_args([
            "--host",
            "127.0.0.1",
            "--port",
            "50053",
            "--cache",
            "-t",
            "8",
            "-d",
            "CUDA0",
        ])
        .expect("parse worker_agent args");
        assert_eq!(parsed.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(parsed.port, 50053);
        assert!(parsed.cache_enabled);
        assert_eq!(parsed.threads, 8);
        assert_eq!(parsed.device, "CUDA0");
        assert!(parsed.ratchet_epoch);
    }

    #[test]
    fn parses_cache_with_dir_and_caps() {
        let parsed = parse_cli_args([
            "--host",
            "0.0.0.0",
            "--port",
            "50052",
            "--cache",
            "D:\\rpc-cache",
            "--cluster-epoch",
            "42",
            "--oflo-v8-caps",
        ])
        .expect("parse");
        assert_eq!(parsed.cache_dir.as_deref(), Some("D:\\rpc-cache"));
        assert_eq!(parsed.cluster_epoch, 42);
        assert!(parsed.print_caps);
    }

    #[test]
    fn parses_equals_syntax_localhost_mem_and_no_ratchet() {
        let parsed = parse_cli_args([
            "--host=localhost",
            "--port=50053",
            "--cache=C:\\tmp\\rpc-cache",
            "--threads=12",
            "--device=CUDA1",
            "-m",
            "14900",
            "--cluster-epoch=9",
            "--no-ratchet",
        ])
        .expect("parse equals syntax");
        assert_eq!(parsed.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(parsed.port, 50053);
        assert!(parsed.cache_enabled);
        assert_eq!(parsed.cache_dir.as_deref(), Some("C:\\tmp\\rpc-cache"));
        assert_eq!(parsed.threads, 12);
        assert_eq!(parsed.device, "CUDA1");
        assert_eq!(parsed.mem_limit_mb, 14900);
        assert_eq!(parsed.cluster_epoch, 9);
        assert!(!parsed.ratchet_epoch);
    }

    #[test]
    fn oflo_v8_caps_json_matches_binary_probe_contract() {
        let parsed = parse_cli_args(["-d", "CUDA0", "-t", "8", "--cache", "-m", "14900"])
            .expect("parse");
        let caps = build_caps_json(&parsed);
        assert_eq!(caps["engine"], "oflo-rpc");
        assert_eq!(caps["zeroLlamaCpp"], true);
        assert_eq!(caps["zeroCudart"], true);
        assert_eq!(caps["supportsEpochFencing"], true);
        assert_eq!(caps["supportsKvRollback"], true);
        assert_eq!(caps["supportsCheckpointSsm"], true);
        assert_eq!(caps["pinnedHostBuffers"], true);
        assert_eq!(caps["zeroAllocSteadyState"], true);
        assert_eq!(caps["tcpNoDelay"], true);
        assert_eq!(caps["device"], "CUDA0");
        assert_eq!(caps["threads"], 8);
        assert_eq!(caps["cacheEnabled"], true);
        assert_eq!(caps["memLimitMb"], 14900);
    }

    #[test]
    fn rejects_invalid_cli_flags_and_missing_values() {
        assert!(parse_cli_args(["--unknown-flag"]).is_err());
        assert!(parse_cli_args(["--port"]).is_err());
        assert!(parse_cli_args(["--host", "not-an-ip"]).is_err());
        assert!(parse_cli_args(["--port", "99999"]).is_err());
    }

    #[tokio::test]
    async fn server_daemon_runs_with_worker_agent_cli_config_and_rejects_unloaded_stage() {
        let parsed = parse_cli_args([
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--cache",
            "-t",
            "4",
            "-d",
            "CUDA0",
            "-m",
            "14900",
            "--cluster-epoch",
            "7",
        ])
        .expect("parse cli");
        let cfg = build_server_config(&parsed, parsed.threads);
        let exec = Arc::new(DynamicEngineStageExecutor::with_vram_mb(
            parsed.device.clone(),
            parsed.mem_limit_mb,
        ));
        let handle = spawn_rpc_server(cfg, exec).await.expect("spawn");

        let mut stale = oflo_rpc::OfloRpcClient::connect(handle.local_addr, 6)
            .await
            .expect("connect stale");
        assert!(matches!(
            stale.ping().await,
            Err(oflo_rpc::ProtocolError::StaleEpoch {
                got: 6,
                expected_min: 7
            })
        ));

        let mut client = oflo_rpc::OfloRpcClient::connect(handle.local_addr, 7)
            .await
            .expect("connect valid");
        let pong = client.ping().await.expect("ping");
        assert_eq!(pong.device, "CUDA0");
        assert_eq!(pong.free_vram_mb, 14900);
        assert_eq!(pong.server_epoch, 7);

        // Before LoadPlan, forward_stage / checkpoint_ssm / kv_rollback must cleanly return StageNotLoaded.
        let payload = [0x3Cu8; 2 * 64 * 2];
        let fwd_err = client
            .forward_stage_raw(1, 5, 0, 2, 64, oflo_rpc::WireDtype::Fp16, 0, &payload)
            .await
            .expect_err("unloaded forward must return StageNotLoaded");
        assert!(matches!(
            fwd_err,
            oflo_rpc::ProtocolError::RemoteError(oflo_rpc::ErrorPayload {
                code: RpcErrorCode::StageNotLoaded,
                ..
            })
        ));

        let ckpt_err = client
            .checkpoint_ssm(5, 1, false)
            .await
            .expect_err("unloaded checkpoint must return StageNotLoaded");
        assert!(matches!(
            ckpt_err,
            oflo_rpc::ProtocolError::RemoteError(oflo_rpc::ErrorPayload {
                code: RpcErrorCode::StageNotLoaded,
                ..
            })
        ));

        let rb_err = client
            .kv_rollback(5, 1, 1)
            .await
            .expect_err("unloaded rollback must return StageNotLoaded");
        assert!(matches!(
            rb_err,
            oflo_rpc::ProtocolError::RemoteError(oflo_rpc::ErrorPayload {
                code: RpcErrorCode::StageNotLoaded,
                ..
            })
        ));

        handle.shutdown().await;
    }
}
