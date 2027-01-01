//! Standalone `oflo-rpc` OFRP worker binary.
//!
//! Listens for trusted LAN/loopback stage-activation connections. GPU/CPU stage execution is
//! attached by the worker supervisor; this process itself only has to be reachable on TCP.

use oflo_rpc::{spawn_rpc_server, PassthroughStageExecutor, RpcServerConfig};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

#[derive(Debug, Clone)]
struct RpcCliArgs {
    host: IpAddr,
    port: u16,
    threads: usize,
    cache_dir: Option<String>,
    print_help: bool,
    print_version: bool,
    print_caps: bool,
}

impl Default for RpcCliArgs {
    fn default() -> Self {
        Self {
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 50052,
            threads: std::thread::available_parallelism()
                .map(|n| n.get().max(1))
                .unwrap_or(8),
            cache_dir: None,
            print_help: false,
            print_version: false,
            print_caps: false,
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
            "--host" => {
                let v = raw.get(i + 1).ok_or("missing value for --host")?;
                args.host = v.parse().map_err(|e| format!("invalid --host '{v}': {e}"))?;
                i += 2;
            }
            "--port" => {
                let v = raw.get(i + 1).ok_or("missing value for --port")?;
                args.port = v.parse().map_err(|e| format!("invalid --port '{v}': {e}"))?;
                i += 2;
            }
            "-t" | "--threads" => {
                let v = raw.get(i + 1).ok_or("missing value for -t/--threads")?;
                args.threads = v
                    .parse()
                    .map_err(|e| format!("invalid --threads '{v}': {e}"))?;
                if args.threads == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                i += 2;
            }
            "--cache" => {
                if let Some(next) = raw.get(i + 1) {
                    if !next.starts_with('-') {
                        args.cache_dir = Some(next.clone());
                        i += 2;
                        continue;
                    }
                }
                args.cache_dir = std::env::var("OFLO_CACHE").ok().filter(|s| !s.is_empty());
                i += 1;
            }
            "--device" | "-d" => {
                let _ = raw.get(i + 1).ok_or("missing value for --device")?;
                i += 2;
            }
            other => {
                return Err(format!("unknown argument '{other}'"));
            }
        }
    }
    Ok(args)
}

#[tokio::main]
async fn main() {
    let args = match parse_cli_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("oflo-rpc: {e}");
            std::process::exit(2);
        }
    };
    if args.print_help {
        println!(
            "oflo-rpc — OFRP v2 stage worker\n\nUsage:\n  oflo-rpc --host <IP> --port <PORT> [-t <THREADS>] [--cache <DIR>]"
        );
        return;
    }
    if args.print_version {
        println!("oflo-rpc 8.1.0");
        return;
    }
    if args.print_caps {
        println!(
            "{}",
            serde_json::json!({
                "engine": "oflo-rpc",
                "version": "8.1.0",
                "zeroLlamaCpp": true,
                "zeroCudart": true
            })
        );
        return;
    }

    let bind_addr = SocketAddr::new(args.host, args.port);
    let cfg = RpcServerConfig {
        bind_addr,
        min_cluster_epoch: 0,
        ratchet_epoch: true,
        device_label: "CPU".to_string(),
        threads: args.threads,
        cache_dir: args.cache_dir,
    };
    let exec = Arc::new(PassthroughStageExecutor::new("CPU"));
    match spawn_rpc_server(cfg, exec).await {
        Ok(handle) => {
            eprintln!("oflo-rpc listening on {}", handle.local_addr);
            let _ = tokio::signal::ctrl_c().await;
            handle.shutdown().await;
        }
        Err(e) => {
            eprintln!("oflo-rpc failed to bind {bind_addr}: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_worker_supervisor_cli_flags() {
        let parsed = parse_cli_args([
            "--host",
            "127.0.0.1",
            "--port",
            "50053",
            "--cache",
            "-t",
            "8",
        ])
        .expect("parse");
        assert_eq!(parsed.port, 50053);
        assert_eq!(parsed.threads, 8);
        assert_eq!(parsed.host, IpAddr::V4(Ipv4Addr::LOCALHOST));
    }
}
