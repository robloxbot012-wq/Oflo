//! Standalone `oflo-rpc` stage worker binary.
//!
//! Drop-in CLI replacement for `ggml-rpc-server.exe` / `rpc-server.exe` invoked by
//! `oflo-core::cluster::worker_agent` behind `rpc_guard` (`:50052 -> :50053`):
//! ```text
//! oflo-rpc --host 127.0.0.1 --port 50053 --cache -t 8 -d CUDA0
//! ```

use oflo_rpc::{
    spawn_rpc_server, PassthroughStageExecutor, RpcServerConfig, OFRP_PROTOCOL_VER,
};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::Ordering;
use std::sync::Arc;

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
                .map(|n| n.get().clamp(1, 16))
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
        let executor = Arc::new(PassthroughStageExecutor::with_vram_mb(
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
    async fn server_daemon_runs_with_worker_agent_cli_config() {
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
        let exec = Arc::new(PassthroughStageExecutor::with_vram_mb(
            parsed.device.clone(),
            parsed.mem_limit_mb,
        ));
        let handle = spawn_rpc_server(cfg, exec.clone()).await.expect("spawn");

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

        let payload = [0x3Cu8; 2 * 64 * 2];
        let (rh, out) = client
            .forward_stage_raw(1, 5, 0, 2, 64, oflo_rpc::WireDtype::Fp16, 0, &payload)
            .await
            .expect("forward");
        assert_eq!(rh.op_kind, oflo_rpc::OpKind::ResponseOk);
        assert_eq!(out, payload.as_slice());
        assert_eq!(exec.kv_len(5), 2);
        assert_eq!(client.checkpoint_ssm(5, 1, false).await.expect("ckpt"), 1);
        client.kv_rollback(5, 1, 1).await.expect("rollback");
        assert_eq!(exec.kv_len(5), 1);

        handle.shutdown().await;
    }
}
