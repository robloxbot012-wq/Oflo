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
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq)]
struct RpcCliArgs {
    host: IpAddr,
    port: u16,
    cache_enabled: bool,
    cache_dir: Option<String>,
    threads: usize,
    device: String,
    cluster_epoch: u64,
    print_caps: bool,
    print_help: bool,
    print_version: bool,
}

impl Default for RpcCliArgs {
    fn default() -> Self {
        Self {
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 50052,
            cache_enabled: false,
            cache_dir: std::env::var("OFLO_CACHE")
                .or_else(|_| std::env::var("LLAMA_CACHE"))
                .ok(),
            threads: std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 16))
                .unwrap_or(8),
            device: "CPU".to_string(),
            cluster_epoch: 0,
            print_caps: false,
            print_help: false,
            print_version: false,
        }
    }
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
        match raw[i].as_str() {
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
            "-H" | "--host" => {
                let val = raw
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --host".to_string())?;
                args.host = val
                    .parse::<IpAddr>()
                    .map_err(|e| format!("invalid --host '{val}': {e}"))?;
                i += 2;
            }
            "-p" | "--port" => {
                let val = raw
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --port".to_string())?;
                args.port = val
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --port '{val}': {e}"))?;
                i += 2;
            }
            "-c" | "--cache" => {
                args.cache_enabled = true;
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
                let val = raw
                    .get(i + 1)
                    .ok_or_else(|| "missing value for -t/--threads".to_string())?;
                args.threads = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid -t/--threads '{val}': {e}"))?
                    .max(1);
                i += 2;
            }
            "-d" | "--device" => {
                let val = raw
                    .get(i + 1)
                    .ok_or_else(|| "missing value for -d/--device".to_string())?;
                args.device = val.clone();
                i += 2;
            }
            "--cluster-epoch" => {
                let val = raw
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --cluster-epoch".to_string())?;
                args.cluster_epoch = val
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --cluster-epoch '{val}': {e}"))?;
                i += 2;
            }
            other => {
                return Err(format!("unrecognized argument '{other}'"));
            }
        }
    }
    Ok(args)
}

fn print_help() {
    println!(
        "oflo-rpc 8.0.0 (OFRP/{OFRP_PROTOCOL_VER}) - Oflo v8 Stage Activation RPC Worker\n\
         USAGE:\n\
           oflo-rpc [--host <IP>] [--port <PORT>] [--cache [DIR]] [-t <THREADS>] [-d <DEVICE>] [--cluster-epoch <U64>]\n\
           oflo-rpc --oflo-v8-caps"
    );
}

#[tokio::main]
async fn main() {
    let args = match parse_cli_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("oflo-rpc error: {e}");
            std::process::exit(2);
        }
    };

    if args.print_help {
        print_help();
        return;
    }
    if args.print_version {
        println!("oflo-rpc 8.0.0 (OFRP/{OFRP_PROTOCOL_VER})");
        return;
    }
    if args.print_caps {
        let caps = serde_json::json!({
            "engine": "oflo-rpc",
            "version": "8.0.0",
            "protocol": format!("OFRP/{OFRP_PROTOCOL_VER}"),
            "zeroLlamaCpp": true,
            "zeroCudart": true,
            "wireDtypes": ["fp16", "bf16", "fp8_e4m3", "f32"],
            "supportsEpochFencing": true,
            "supportsKvRollback": true,
            "supportsCheckpointSsm": true,
            "device": args.device,
        });
        println!("{caps}");
        return;
    }

    let bind_addr = SocketAddr::new(args.host, args.port);
    let cfg = RpcServerConfig {
        bind_addr,
        min_cluster_epoch: args.cluster_epoch,
        ratchet_epoch: true,
        device_label: args.device.clone(),
        threads: args.threads,
        cache_dir: if args.cache_enabled {
            args.cache_dir.clone()
        } else {
            None
        },
    };
    let executor = Arc::new(PassthroughStageExecutor::new(args.device.clone()));
    let handle = match spawn_rpc_server(cfg, executor).await {
        Ok(h) => h,
        Err(e) => {
            eprintln!("oflo-rpc failed binding {bind_addr}: {e}");
            std::process::exit(1);
        }
    };

    eprintln!(
        "oflo-rpc listening on {} (protocol OFRP/{}, device={}, threads={}, epoch_floor={})",
        handle.local_addr, OFRP_PROTOCOL_VER, args.device, args.threads, args.cluster_epoch
    );

    let _ = tokio::signal::ctrl_c().await;
    handle.shutdown().await;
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
}
