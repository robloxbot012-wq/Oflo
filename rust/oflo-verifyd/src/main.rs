//! `oflo-verifyd`: Zero-compile runtime-loaded loopback verification sidecar.
//!
//! Solves upstream `llama-server`'s missing prompt-token logprobs limitation
//! without requiring any C++ compiler, CUDA SDK, or `llama.cpp` headers at build
//! time. Dynamically loads pinned upstream `llama.dll` / `libllama.so` +
//! `ggml-rpc` at runtime, runs 1-pass batched `llama_decode`, executes strictly
//! lossless full-vocabulary Leviathan/Chen rejection & residual sampling in
//! process, and rolls back rejected KV cache positions in O(1).

mod ffi;
mod oflo_session;
mod sampler;
mod server;

use crate::ffi::{LlamaLibrary, LlamaLoadConfig};
use crate::oflo_session::OfloNativeSession;
use crate::server::{
    format_capabilities_json, serve_loopback, validate_loopback_bind, ServerState, SimConfig,
    VerifyBackend, DEFAULT_VERIFYD_PORT,
};
use std::net::{IpAddr, Ipv4Addr};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug)]
struct CliArgs {
    host: IpAddr,
    port: u16,
    engine_v8: bool,
    sim_backend: bool,
    sim_vocab_size: usize,
    sim_eos_token: i32,
    llama_lib: Option<PathBuf>,
    llama_lib_dir: Option<PathBuf>,
    expected_build_rev: Option<String>,
    expected_sha256: Option<String>,
    model_path: Option<PathBuf>,
    n_gpu_layers: i32,
    n_ctx: u32,
    n_batch: u32,
    n_seq_max: u32,
    rpc_endpoints: Vec<String>,
    device_order: Vec<String>,
    split_mode: Option<String>,
    tensor_split: Vec<f32>,
    load_mode: String,
    tensor_overrides: Vec<String>,
    serve_unavailable: bool,
    check_only: bool,
    show_help: bool,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: DEFAULT_VERIFYD_PORT,
            engine_v8: false,
            sim_backend: false,
            sim_vocab_size: 64,
            sim_eos_token: 2,
            llama_lib: None,
            llama_lib_dir: None,
            expected_build_rev: None,
            expected_sha256: None,
            model_path: None,
            n_gpu_layers: -1,
            n_ctx: 4096,
            n_batch: 2048,
            n_seq_max: 4,
            rpc_endpoints: Vec::new(),
            device_order: Vec::new(),
            split_mode: None,
            tensor_split: Vec::new(),
            load_mode: "auto".to_string(),
            tensor_overrides: Vec::new(),
            serve_unavailable: false,
            check_only: false,
            show_help: false,
        }
    }
}

fn parse_args<I: IntoIterator<Item = String>>(iter: I) -> Result<CliArgs, String> {
    let mut cfg = CliArgs::default();
    let mut it = iter.into_iter();
    let _bin = it.next();

    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => cfg.show_help = true,
            "--engine-v8" | "--oflo-v8" => cfg.engine_v8 = true,
            "--legacy-llama-ffi" => cfg.engine_v8 = false,
            "--sim-backend" => cfg.sim_backend = true,
            "--serve-unavailable" => cfg.serve_unavailable = true,
            "--check" => cfg.check_only = true,
            "--host" => {
                let raw = it.next().ok_or("--host requires an IP address")?;
                cfg.host = raw
                    .parse::<IpAddr>()
                    .map_err(|e| format!("invalid --host '{raw}': {e}"))?;
            }
            "--port" => {
                let raw = it.next().ok_or("--port requires a u16 port")?;
                cfg.port = raw
                    .parse::<u16>()
                    .map_err(|e| format!("invalid --port '{raw}': {e}"))?;
            }
            "--sim-vocab-size" => {
                let raw = it.next().ok_or("--sim-vocab-size requires an integer")?;
                cfg.sim_vocab_size = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --sim-vocab-size '{raw}': {e}"))?;
            }
            "--sim-eos-token" => {
                let raw = it.next().ok_or("--sim-eos-token requires an integer")?;
                cfg.sim_eos_token = raw
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --sim-eos-token '{raw}': {e}"))?;
            }
            "--llama-lib" => {
                let raw = it.next().ok_or("--llama-lib requires a path")?;
                cfg.llama_lib = Some(PathBuf::from(raw));
            }
            "--llama-lib-dir" | "--llama-dir" => {
                let raw = it.next().ok_or("--llama-lib-dir requires a directory path")?;
                cfg.llama_lib_dir = Some(PathBuf::from(raw));
            }
            "--expected-build-rev" => {
                cfg.expected_build_rev =
                    Some(it.next().ok_or("--expected-build-rev requires a revision string")?);
            }
            "--expected-sha256" => {
                cfg.expected_sha256 =
                    Some(it.next().ok_or("--expected-sha256 requires a hex digest")?);
            }
            "--model" | "-m" => {
                let raw = it.next().ok_or("--model requires a GGUF file path")?;
                cfg.model_path = Some(PathBuf::from(raw));
            }
            "--n-gpu-layers" | "-ngl" => {
                let raw = it.next().ok_or("--n-gpu-layers requires an integer")?;
                cfg.n_gpu_layers = raw
                    .parse::<i32>()
                    .map_err(|e| format!("invalid --n-gpu-layers '{raw}': {e}"))?;
            }
            "--n-ctx" | "-c" => {
                let raw = it.next().ok_or("--n-ctx requires an integer")?;
                cfg.n_ctx = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --n-ctx '{raw}': {e}"))?;
            }
            "--n-batch" | "-b" => {
                let raw = it.next().ok_or("--n-batch requires an integer")?;
                cfg.n_batch = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --n-batch '{raw}': {e}"))?;
            }
            "--n-ubatch" | "-ub" => {
                let raw = it.next().ok_or("--n-ubatch requires an integer")?;
                let _ = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --n-ubatch '{raw}': {e}"))?;
            }
            "--threads" | "-t" => {
                let raw = it.next().ok_or("--threads requires an integer")?;
                let _ = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --threads '{raw}': {e}"))?;
            }
            "--threads-batch" | "-tb" => {
                let raw = it.next().ok_or("--threads-batch requires an integer")?;
                let _ = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --threads-batch '{raw}': {e}"))?;
            }
            "--n-seq-max" => {
                let raw = it.next().ok_or("--n-seq-max requires an integer")?;
                cfg.n_seq_max = raw
                    .parse::<u32>()
                    .map_err(|e| format!("invalid --n-seq-max '{raw}': {e}"))?;
            }
            "--rpc" => {
                let raw = it.next().ok_or("--rpc requires comma-separated host:port endpoints")?;
                for ep in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    cfg.rpc_endpoints.push(ep.to_string());
                }
            }
            "--device" | "-dev" => {
                let raw = it.next().ok_or("--device requires comma-separated device names")?;
                for dev in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    cfg.device_order.push(dev.to_string());
                }
            }
            "--split-mode" | "-sm" => {
                let raw = it.next().ok_or("--split-mode requires none|layer|row")?;
                cfg.split_mode = Some(raw);
            }
            "--tensor-split" | "-ts" => {
                let raw = it.next().ok_or("--tensor-split requires comma-separated floats")?;
                cfg.tensor_split.clear();
                for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let val = part
                        .parse::<f32>()
                        .map_err(|e| format!("invalid --tensor-split value '{part}': {e}"))?;
                    cfg.tensor_split.push(val);
                }
            }
            "--load-mode" => {
                cfg.load_mode = it.next().ok_or("--load-mode requires auto|none|mmap|mmap+mlock|dio")?;
            }
            "-ot" | "--override-tensor" => {
                let raw = it.next().ok_or("-ot requires pattern=device")?;
                cfg.tensor_overrides.push(raw);
            }
            unknown => {
                return Err(format!("unknown argument '{unknown}' (use --help for usage)"));
            }
        }
    }

    validate_loopback_bind(cfg.host)?;
    Ok(cfg)
}

fn print_usage() {
    println!(
        "oflo-verifyd v{} — Zero-compile runtime-loaded loopback verification sidecar\n\n\
         USAGE:\n\
         \toflo-verifyd [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--host <IP>                  Loopback bind IP (default: 127.0.0.1; non-loopback rejected)\n\
         \t--port <PORT>                HTTP port (default: 11441)\n\
         \t--engine-v8                  Use in-process native Oflo v8 engine (zero llama.dll)\n\
         \t--sim-backend                Run deterministic in-memory simulator (no llama.dll/GPU needed)\n\
         \t--sim-vocab-size <N>         Simulator vocabulary size (default: 64)\n\
         \t--sim-eos-token <ID>         Simulator EOS token ID (default: 2)\n\
         \t--llama-lib <PATH>           Explicit path to llama.dll / libllama.so\n\
         \t--llama-lib-dir, --llama-dir <DIR> Directory containing staged llama.dll + ggml-rpc.dll\n\
         \t--expected-build-rev <REV>   Require exact pinned llama_build_rev metadata\n\
         \t--expected-sha256 <HEX>      Require exact SHA-256 of llama.dll / libllama.so\n\
         \t--model, -m <PATH>           GGUF model path to load via runtime FFI\n\
         \t--n-gpu-layers, -ngl <N>     GPU offload layer count (default: -1 = all)\n\
         \t--n-ctx, -c <N>              Context window tokens (default: 4096)\n\
         \t--n-batch, -b <N>            Max batch size (default: 512)\n\
         \t--n-seq-max <N>              Max concurrent KV slots (default: 4)\n\
         \t--rpc <HOST:PORT,...>        Optional ggml-rpc worker endpoints\n\
         \t--serve-unavailable          Serve structured 503 Unavailable JSON when llama.dll is absent\n\
         \t--check                      Probe llama.dll / capabilities as JSON and exit\n\
         \t-h, --help                   Show this help message",
        env!("CARGO_PKG_VERSION")
    );
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = match parse_args(std::env::args()) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("oflo-verifyd: {msg}");
            return ExitCode::from(2);
        }
    };

    if args.show_help {
        print_usage();
        return ExitCode::SUCCESS;
    }

    if args.sim_backend {
        let sim_cfg = SimConfig {
            vocab_size: args.sim_vocab_size,
            eos_token: args.sim_eos_token,
            ..Default::default()
        };
        let state = ServerState::new_sim(sim_cfg);
        if args.check_only {
            let guard = state.backend.lock().await;
            println!(
                "{}",
                serde_json::to_string_pretty(&format_capabilities_json(&guard))
                    .unwrap_or_else(|_| "{}".to_string())
            );
            return ExitCode::SUCCESS;
        }
        eprintln!(
            "oflo-verifyd listening on http://{}:{} [backend=sim, loopback-only]",
            args.host, args.port
        );
        return match serve_loopback(args.host, args.port, state).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("oflo-verifyd fatal: {e}");
                ExitCode::from(1)
            }
        };
    }

    let prefer_v8 = args.engine_v8
        || (args.llama_lib.is_none()
            && args.llama_lib_dir.is_none()
            && std::env::var("OFLO_VERIFYD_ENGINE")
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("v8")));

    if prefer_v8 {
        let Some(model_path) = args.model_path.as_ref() else {
            let report = serde_json::json!({
                "service": "oflo-verifyd",
                "available": true,
                "backend": "oflo-native-v8",
                "zeroLlamaDll": true,
                "modelLoaded": false,
                "kvRollbackApi": "oflo_kv_cow_ssm_rollback",
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
            );
            return if args.check_only {
                ExitCode::SUCCESS
            } else {
                eprintln!("oflo-verifyd: --model <path.gguf> is required with --engine-v8");
                ExitCode::from(2)
            };
        };
        let session = match OfloNativeSession::load_gguf(model_path, &args.rpc_endpoints) {
            Ok(s) => s,
            Err(msg) => {
                eprintln!("oflo-verifyd (--engine-v8) load failed: {msg}");
                return ExitCode::from(2);
            }
        };
        let state = ServerState::new_oflo_native(session);
        if args.check_only {
            let guard = state.backend.lock().await;
            println!(
                "{}",
                serde_json::to_string_pretty(&format_capabilities_json(&guard))
                    .unwrap_or_else(|_| "{}".to_string())
            );
            return ExitCode::SUCCESS;
        }
        eprintln!(
            "oflo-verifyd listening on http://{}:{} [backend=oflo-native-v8, loopback-only]",
            args.host, args.port
        );
        return match serve_loopback(args.host, args.port, state).await {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("oflo-verifyd fatal: {e}");
                ExitCode::from(1)
            }
        };
    }

    let load_cfg = LlamaLoadConfig {
        explicit_lib_path: args.llama_lib.clone(),
        lib_dir: args.llama_lib_dir.clone(),
        expected_build_rev: args.expected_build_rev.clone(),
        expected_sha256: args.expected_sha256.clone(),
        rpc_endpoints: args.rpc_endpoints.clone(),
        require_rpc_plugin: !args.rpc_endpoints.is_empty(),
    };

    let lib = match LlamaLibrary::load(&load_cfg) {
        Ok(lib) => lib,
        Err(err) => {
            let info = err.to_unavailable_info();
            let unavailable_json =
                format_capabilities_json(&VerifyBackend::Unavailable(info.clone()));
            if args.check_only {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&unavailable_json)
                        .unwrap_or_else(|_| "{}".to_string())
                );
                return ExitCode::from(2);
            }
            if args.serve_unavailable {
                eprintln!(
                    "oflo-verifyd listening on http://{}:{} [backend=unavailable: {}]",
                    args.host, args.port, info.code
                );
                let state = ServerState::new_unavailable(info);
                return match serve_loopback(args.host, args.port, state).await {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(e) => {
                        eprintln!("oflo-verifyd fatal: {e}");
                        ExitCode::from(1)
                    }
                };
            }
            eprintln!(
                "{}",
                serde_json::to_string_pretty(&unavailable_json)
                    .unwrap_or_else(|_| err.to_string())
            );
            return ExitCode::from(2);
        }
    };

    let Some(model_path) = args.model_path.as_ref() else {
        let meta = lib.metadata();
        let report = serde_json::json!({
            "service": "oflo-verifyd",
            "available": true,
            "backend": "llama-ffi",
            "modelLoaded": false,
            "libraryPath": meta.library_path.display().to_string(),
            "librarySha256": meta.library_sha256,
            "llamaBuildRev": meta.llama_build_rev,
            "kvRollbackApi": meta.kv_rollback_api,
            "vocabApi": meta.vocab_api,
            "rpcPluginLoaded": meta.rpc_plugin_loaded,
            "systemInfo": meta.system_info,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
        );
        return if args.check_only {
            ExitCode::SUCCESS
        } else {
            eprintln!("oflo-verifyd: --model <path.gguf> is required when running without --check or --sim-backend");
            ExitCode::from(2)
        };
    };

    let strata_opts = crate::ffi::VerifydStrataOptions {
        device_order: args.device_order.clone(),
        split_mode: args.split_mode.clone(),
        tensor_split: args.tensor_split.clone(),
        load_mode: args.load_mode.clone(),
        tensor_overrides: args.tensor_overrides.clone(),
    };
    let session = match lib.load_model_session_with_strata(
        model_path,
        args.n_gpu_layers,
        args.n_ctx,
        args.n_batch,
        args.n_seq_max,
        &args.rpc_endpoints,
        &strata_opts,
    ) {
        Ok(s) => s,
        Err(err) => {
            let info = err.to_unavailable_info();
            let report = format_capabilities_json(&VerifyBackend::Unavailable(info));
            eprintln!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_else(|_| err.to_string())
            );
            return ExitCode::from(2);
        }
    };

    let state = ServerState::new_llama(session);
    if args.check_only {
        let guard = state.backend.lock().await;
        println!(
            "{}",
            serde_json::to_string_pretty(&format_capabilities_json(&guard))
                .unwrap_or_else(|_| "{}".to_string())
        );
        return ExitCode::SUCCESS;
    }

    eprintln!(
        "oflo-verifyd listening on http://{}:{} [backend=llama-ffi, loopback-only]",
        args.host, args.port
    );
    match serve_loopback(args.host, args.port, state).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("oflo-verifyd fatal: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_rejects_non_loopback_host_and_parses_sim_backend() {
        let bad = parse_args([
            "oflo-verifyd".to_string(),
            "--host".to_string(),
            "0.0.0.0".to_string(),
        ]);
        assert!(bad.is_err());

        let ok = parse_args([
            "oflo-verifyd".to_string(),
            "--sim-backend".to_string(),
            "--port".to_string(),
            "11441".to_string(),
            "--sim-vocab-size".to_string(),
            "128".to_string(),
        ])
        .expect("valid sim cli args");
        assert!(ok.sim_backend);
        assert_eq!(ok.port, 11441);
        assert_eq!(ok.sim_vocab_size, 128);
        assert!(ok.host.is_loopback());

        let alias = parse_args([
            "oflo-verifyd".to_string(),
            "--llama-dir".to_string(),
            "C:\\temp\\llama".to_string(),
            "--check".to_string(),
        ])
        .expect("valid --llama-dir alias");
        assert_eq!(alias.llama_lib_dir, Some(PathBuf::from("C:\\temp\\llama")));
        assert!(alias.check_only);

        let strata = parse_args([
            "oflo-verifyd".to_string(),
            "--rpc".to_string(),
            "169.254.10.2:50052".to_string(),
            "--device".to_string(),
            "CUDA0,RPC0".to_string(),
            "--split-mode".to_string(),
            "layer".to_string(),
            "--tensor-split".to_string(),
            "0.875,0.125".to_string(),
            "--load-mode".to_string(),
            "mmap".to_string(),
            "-ot".to_string(),
            ".*engram.*=CPU".to_string(),
        ])
        .expect("valid Strata verifyd args");
        assert_eq!(strata.rpc_endpoints, vec!["169.254.10.2:50052"]);
        assert_eq!(strata.device_order, vec!["CUDA0", "RPC0"]);
        assert_eq!(strata.split_mode.as_deref(), Some("layer"));
        assert_eq!(strata.tensor_split, vec![0.875, 0.125]);
        assert_eq!(strata.load_mode, "mmap");
        assert_eq!(strata.tensor_overrides, vec![".*engram.*=CPU"]);
    }
}
