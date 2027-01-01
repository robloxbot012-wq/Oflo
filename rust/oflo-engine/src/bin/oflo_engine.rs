//! Standalone `oflo-engine` HTTP inference server binary.
//!
//! Pure local `/v1/*` inference server with zero `llama.cpp`, Ollama, `ggml`, or `cudart`
//! runtime dependencies. Exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
//! `/v1/health`, `/tokenize`, `/detokenize`, `/health` (HTTP 503 during load -> HTTP 200 ready),
//! and `/metrics`.

use oflo_engine::{
    build_http_router, summarize_plan, ChatMessage, EngineTelemetry, GenerationEvent,
    GenerationRequest, HardwareBudgetSpec, HttpEngineBackend, HttpServerState, LoadPhase,
    OfloEngine, RemoteStagePeer, StartupProgress,
};
use oflo_rpc::WireDtype;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use tokio::net::TcpListener;
use tokio::sync::mpsc;

/// Serves `/health` 503 until the real engine is installed after model load.
struct DeferredHttpBackend {
    inner: RwLock<Option<Arc<dyn HttpEngineBackend>>>,
    telemetry: Arc<EngineTelemetry>,
    model_id: RwLock<String>,
}

impl DeferredHttpBackend {
    fn loading(model_id: impl Into<String>) -> Arc<Self> {
        Arc::new(Self {
            inner: RwLock::new(None),
            telemetry: Arc::new(EngineTelemetry::default()),
            model_id: RwLock::new(model_id.into()),
        })
    }

    fn install(&self, backend: Arc<dyn HttpEngineBackend>) {
        if let Ok(mut id) = self.model_id.write() {
            *id = backend.model_id();
        }
        if let Ok(mut inner) = self.inner.write() {
            *inner = Some(backend);
        }
    }
}

impl HttpEngineBackend for DeferredHttpBackend {
    fn model_id(&self) -> String {
        if let Ok(inner) = self.inner.read() {
            if let Some(backend) = inner.as_ref() {
                return backend.model_id();
            }
        }
        self.model_id
            .read()
            .map(|s| s.clone())
            .unwrap_or_else(|_| "loading".to_string())
    }

    fn is_ready(&self) -> bool {
        self.inner
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|backend| backend.is_ready()))
            .unwrap_or(false)
    }

    fn telemetry(&self) -> Arc<EngineTelemetry> {
        if let Ok(inner) = self.inner.read() {
            if let Some(backend) = inner.as_ref() {
                return backend.telemetry();
            }
        }
        Arc::clone(&self.telemetry)
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, String> {
        let inner = self.inner.read().map_err(|e| e.to_string())?;
        match inner.as_ref() {
            Some(backend) => backend.tokenize(text, add_special),
            None => Err("Loading model".to_string()),
        }
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        let inner = self.inner.read().map_err(|e| e.to_string())?;
        match inner.as_ref() {
            Some(backend) => backend.detokenize(tokens),
            None => Err("Loading model".to_string()),
        }
    }

    fn format_chat(&self, messages: &[ChatMessage]) -> String {
        if let Ok(inner) = self.inner.read() {
            if let Some(backend) = inner.as_ref() {
                return backend.format_chat(messages);
            }
        }
        String::new()
    }

    fn format_chat_with_options(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> oflo_gguf::FormattedPrompt {
        if let Ok(inner) = self.inner.read() {
            if let Some(backend) = inner.as_ref() {
                return backend.format_chat_with_options(messages, enable_thinking);
            }
        }
        oflo_gguf::FormattedPrompt {
            text: String::new(),
            already_has_bos: false,
        }
    }

    fn eog_tokens(&self) -> Vec<u32> {
        if let Ok(inner) = self.inner.read() {
            if let Some(backend) = inner.as_ref() {
                return backend.eog_tokens();
            }
        }
        Vec::new()
    }

    fn start_generation(&self, req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
        if let Ok(inner) = self.inner.read() {
            if let Some(backend) = inner.as_ref() {
                return backend.start_generation(req);
            }
        }
        let (tx, rx) = mpsc::channel(1);
        let _ = tx.try_send(GenerationEvent::Error("Loading model".into()));
        rx
    }
}

#[derive(Debug, Clone)]
struct EngineCliArgs {
    model: Option<PathBuf>,
    host: IpAddr,
    port: u16,
    ctx_size: usize,
    ubatch_size: usize,
    threads: usize,
    vram_cache_frac: f32,
    rpc_peers: Vec<SocketAddr>,
    wire_dtype: WireDtype,
    cluster_epoch: u64,
    force_track: Option<oflo_cuda::ExecutionTrack>,
    print_caps: bool,
    print_help: bool,
    print_version: bool,
}

impl Default for EngineCliArgs {
    fn default() -> Self {
        Self {
            model: None,
            host: IpAddr::V4(Ipv4Addr::LOCALHOST),
            port: 11436,
            ctx_size: 32_768,
            ubatch_size: 2048,
            threads: std::thread::available_parallelism()
                .map(|n| n.get().max(1))
                .unwrap_or(8),
            vram_cache_frac: 1.0,
            rpc_peers: Vec::new(),
            wire_dtype: WireDtype::F32,
            cluster_epoch: 1,
            force_track: None,
            print_caps: false,
            print_help: false,
            print_version: false,
        }
    }
}

fn parse_cli_args<I, S>(iter: I) -> Result<EngineCliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = iter.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut args = EngineCliArgs::default();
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
            "-m" | "--model" => {
                let v = raw.get(i + 1).ok_or("missing value for -m/--model")?;
                args.model = Some(PathBuf::from(v));
                i += 2;
            }
            "--shard" => {
                let _ = raw.get(i + 1).ok_or("missing value for --shard")?;
                i += 2;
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
            "-c" | "--ctx-size" => {
                let v = raw.get(i + 1).ok_or("missing value for -c/--ctx-size")?;
                args.ctx_size = v
                    .parse()
                    .map_err(|e| format!("invalid --ctx-size '{v}': {e}"))?;
                if args.ctx_size == 0 {
                    return Err("--ctx-size must be >= 1".to_string());
                }
                i += 2;
            }
            "-ub" | "--ubatch-size" => {
                let v = raw.get(i + 1).ok_or("missing value for -ub/--ubatch-size")?;
                args.ubatch_size = v
                    .parse()
                    .map_err(|e| format!("invalid --ubatch-size '{v}': {e}"))?;
                if args.ubatch_size == 0 {
                    return Err("--ubatch-size must be >= 1".to_string());
                }
                i += 2;
            }
            "-t" | "--threads" => {
                let v = raw.get(i + 1).ok_or("missing value for -t/--threads")?;
                args.threads = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads '{v}': {e}"))?
                    .max(1);
                i += 2;
            }
            "--vram-cache-frac" => {
                let v = raw
                    .get(i + 1)
                    .ok_or("missing value for --vram-cache-frac")?;
                let parsed = v
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --vram-cache-frac '{v}': {e}"))?;
                if !parsed.is_finite() {
                    return Err(format!("--vram-cache-frac must be finite, got '{v}'"));
                }
                args.vram_cache_frac = parsed.clamp(0.0, 1.0);
                i += 2;
            }
            "--rpc" => {
                let v = raw.get(i + 1).ok_or("missing value for --rpc")?;
                for part in v.split(',').filter(|s| !s.trim().is_empty()) {
                    let addr: SocketAddr = part
                        .trim()
                        .parse()
                        .map_err(|e| format!("invalid --rpc peer '{part}': {e}"))?;
                    args.rpc_peers.push(addr);
                }
                i += 2;
            }
            "--wire-dtype" => {
                let v = raw.get(i + 1).ok_or("missing value for --wire-dtype")?;
                args.wire_dtype = WireDtype::from_cli_str(v).map_err(|e| e.to_string())?;
                i += 2;
            }
            "--cluster-epoch" => {
                let v = raw.get(i + 1).ok_or("missing value for --cluster-epoch")?;
                args.cluster_epoch = v
                    .parse()
                    .map_err(|e| format!("invalid --cluster-epoch '{v}': {e}"))?;
                i += 2;
            }
            "--force-track" => {
                let v = raw.get(i + 1).ok_or("missing value for --force-track")?;
                let parsed = oflo_cuda::ExecutionTrack::parse(v)
                    .ok_or_else(|| format!("invalid --force-track '{v}'"))?;
                args.force_track = Some(parsed);
                i += 2;
            }
            // Drop-in llama-server flag compatibility (accepted cleanly without error).
            "-b" | "--batch-size" | "-np" | "--parallel" | "-ngl" | "--n-gpu-layers"
            | "--cache-type-k" | "--cache-type-v" | "--spec-type" | "--draft-max"
            | "--slot-prompt-similarity" | "--alias" => {
                i += 2;
            }
            "--metrics" | "--flash-attn" | "-fa" | "--cont-batching" | "--no-mmap"
            | "--mlock" => {
                i += 1;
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
        "oflo-engine 8.0.0 - Clean-Slate Blackwell GGUF Inference Server\n\
         USAGE:\n\
           oflo-engine -m <GGUF_OR_SHARD_DIR> [--host <IP>] [--port <PORT>] [-c <CTX>] [-ub <UBATCH>]\n\
                       [-t <THREADS>] [--rpc <HOST:PORT,...>] [--vram-cache-frac <0..1>]\n\
           oflo-engine --oflo-v8-caps"
    );
}

fn print_cli_error(code: &str, message: &str, remediation: &str) {
    let payload = serde_json::json!({
        "error": {
            "code": code,
            "message": message,
            "remediation": remediation,
        }
    });
    eprintln!("{payload}");
}

#[tokio::main]
async fn main() {
    let args = match parse_cli_args(std::env::args().skip(1)) {
        Ok(a) => a,
        Err(e) => {
            print_cli_error(
                "OFLO_CLI_ERR_INVALID_ARG",
                &e,
                "Run `oflo-engine --help` to inspect supported CLI flags and syntax.",
            );
            std::process::exit(2);
        }
    };

    if args.print_help {
        print_help();
        return;
    }
    if args.print_version {
        println!("oflo-engine 8.1.0 (Oflo v8.1 Clean-Slate Heterogeneous Runtime)");
        return;
    }
    if args.print_caps {
        let gpu_caps = match args.force_track {
            Some(ft) => oflo_cuda::OfloGpuCapabilities::probe_with_override(0, Some(ft)),
            None => oflo_cuda::OfloGpuCapabilities::probe(),
        };
        let hw = HardwareBudgetSpec::from_gpu_caps(&gpu_caps);
        let caps = serde_json::json!({
            "engine": "oflo-engine",
            "version": "8.1.0",
            "zeroLlamaCpp": true,
            "zeroCudart": true,
            "device": hw.device_name,
            "hasCuda": hw.has_cuda,
            "hasAvx512": hw.has_avx512,
            "totalVramMiB": hw.total_vram_bytes / (1024 * 1024),
            "executionTrack": gpu_caps.track.as_str(),
            "nativeTrack": gpu_caps.native_track.as_str(),
            "gpuCapabilities": gpu_caps,
            "architectures": [
                "qwen4exp", "qwen3", "qwen3moe", "qwen35", "qwen2", "muse-glimmer",
                "llama", "llama4", "deepseek", "deepseek2", "deepseek3", "deepseek4", "deepseek41",
                "glm4", "glm4moe", "gemma", "mistral", "mixtral", "phi", "command-r",
                "granite", "internlm", "yi", "olmo", "falcon", "starcoder", "baichuan",
                "nemotron", "gpt-oss", "minimax", "kimi", "generic-gguf"
            ],
            "features": [
                "oflo_tile128_v2",
                "nvfp4_quant_abi_40",
                "fp8_e4m3_abi_43",
                "heterogeneous_sm_dispatch",
                "ofrp_rpc_v2",
                "radix_prefix_tree",
                "cow_deltanet_ssm_rollback",
                "ttft_chunked_prefill",
                "adaptive_mtp_blk40",
                "zero_vram_ngram_spec",
                "dual_oflo_llamacpp_prometheus_metrics"
            ]
        });
        println!("{caps}");
        return;
    }

    let Some(model_path) = args.model else {
        print_cli_error(
            "OFLO_CLI_ERR_MISSING_MODEL",
            "-m/--model <path> is required",
            "Pass `-m <path-to-gguf-or-shard-dir>` (or run `oflo-engine --help`).",
        );
        std::process::exit(2);
    };
    if !model_path.exists() {
        print_cli_error(
            "OFLO_CLI_ERR_MODEL_NOT_FOUND",
            &format!("model path does not exist: {}", model_path.display()),
            "Verify the GGUF file or shard directory path and permissions.",
        );
        std::process::exit(1);
    }

    let gpu_caps = match args.force_track {
        Some(ft) => oflo_cuda::OfloGpuCapabilities::probe_with_override(0, Some(ft)),
        None => oflo_cuda::OfloGpuCapabilities::probe(),
    };
    let mut budget = HardwareBudgetSpec::from_gpu_caps(&gpu_caps);
    budget.cpu_physical_cores = args.threads;
    budget.vram_cache_fraction = args.vram_cache_frac;
    budget.prefill_ubatch_tokens = args.ubatch_size;
    budget.max_context_tokens = args.ctx_size;

    let startup = Arc::new(StartupProgress::new());
    let discovered = match oflo_engine::discover_and_parse_gguf(&model_path, true) {
        Ok(d) => d,
        Err(e) => {
            print_cli_error(
                "OFLO_CLI_ERR_MODEL_DISCOVERY",
                &format!("failed discovering GGUF {}: {e}", model_path.display()),
                "Ensure the path contains valid GGUF v2/v3 shard files and is not truncated.",
            );
            std::process::exit(1);
        }
    };

    let n_backbone = discovered.hyper.backbone_blocks;
    let mut peers = Vec::new();
    if !args.rpc_peers.is_empty() {
        let split_start = n_backbone / 2;
        let per_peer = (n_backbone - split_start).div_ceil(args.rpc_peers.len());
        for (idx, &addr) in args.rpc_peers.iter().enumerate() {
            let start = split_start + idx * per_peer;
            let end = (start + per_peer).min(n_backbone);
            if start < end {
                peers.push(RemoteStagePeer {
                    stage_id: (idx + 1) as u16,
                    endpoint: addr,
                    layer_range: start..end,
                    wire_dtype: args.wire_dtype,
                    cluster_epoch: args.cluster_epoch,
                });
            }
        }
    }

    // Bind HTTP before weight load so GET /health is reachable (503) during initialization.
    let deferred = DeferredHttpBackend::loading(discovered.hyper.model_name.clone());
    let state = HttpServerState::new(Arc::clone(&deferred) as Arc<dyn HttpEngineBackend>);
    let app = build_http_router(state.clone());
    let bind_addr = SocketAddr::new(args.host, args.port);
    let listener = match TcpListener::bind(bind_addr).await {
        Ok(l) => l,
        Err(e) => {
            print_cli_error(
                "OFLO_CLI_ERR_PORT_BIND",
                &format!("failed binding HTTP server on {bind_addr}: {e}"),
                "Choose a free port via `--port <PORT>` or stop the process holding this port.",
            );
            std::process::exit(1);
        }
    };
    eprintln!("oflo-engine HTTP server listening on http://{bind_addr} (loading)");

    let serve_task = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
    });

    let engine = match tokio::task::spawn_blocking(move || {
        OfloEngine::from_discovered(discovered, &budget, &peers, startup)
    })
    .await
    {
        Ok(Ok(e)) => Arc::new(e),
        Ok(Err(e)) => {
            print_cli_error(
                "OFLO_CLI_ERR_ENGINE_INIT",
                &format!("engine initialization failed: {e}"),
                "Check available VRAM/RAM, or pass `--force-track cpu` to force CPU execution.",
            );
            std::process::exit(1);
        }
        Err(e) => {
            print_cli_error(
                "OFLO_CLI_ERR_ENGINE_INIT",
                &format!("engine load task failed: {e}"),
                "Inspect stderr logs and restart oflo-engine.",
            );
            std::process::exit(1);
        }
    };
    engine.startup.set(LoadPhase::Ready);
    deferred.install(Arc::clone(&engine) as Arc<dyn HttpEngineBackend>);
    state.set_ready(true);
    eprintln!("oflo-engine loaded: {}", summarize_plan(&engine.plan));

    match serve_task.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            print_cli_error(
                "OFLO_CLI_ERR_SERVER_RUNTIME",
                &format!("HTTP server exited with error: {e}"),
                "Inspect stderr logs and restart oflo-engine.",
            );
            std::process::exit(1);
        }
        Err(e) => {
            print_cli_error(
                "OFLO_CLI_ERR_SERVER_RUNTIME",
                &format!("HTTP server task failed: {e}"),
                "Inspect stderr logs and restart oflo-engine.",
            );
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_drop_in_llama_server_cli_flags() {
        let parsed = parse_cli_args([
            "-m",
            "D:\\models\\qwen4",
            "--host",
            "127.0.0.1",
            "--port",
            "11436",
            "-c",
            "65536",
            "-ub",
            "2048",
            "-b",
            "2048",
            "-np",
            "4",
            "--flash-attn",
            "--metrics",
            "--cont-batching",
            "--vram-cache-frac",
            "0.6",
            "--rpc",
            "127.0.0.1:50052",
        ])
        .expect("parse");
        assert_eq!(parsed.port, 11436);
        assert_eq!(parsed.ctx_size, 65536);
        assert_eq!(parsed.ubatch_size, 2048);
        assert!((parsed.vram_cache_frac - 0.6).abs() < 1e-6);
        assert_eq!(parsed.rpc_peers.len(), 1);
    }

    #[test]
    fn rejects_invalid_zero_or_nan_cli_flags() {
        assert!(parse_cli_args(["-c", "0"]).is_err());
        assert!(parse_cli_args(["-ub", "0"]).is_err());
        assert!(parse_cli_args(["--vram-cache-frac", "NaN"]).is_err());
        assert!(parse_cli_args(["--unknown-flag"]).is_err());
    }

    struct StubReadyBackend {
        ready: std::sync::atomic::AtomicBool,
        telemetry: Arc<EngineTelemetry>,
    }

    impl HttpEngineBackend for StubReadyBackend {
        fn model_id(&self) -> String {
            "Qwen4-35B-A3B".into()
        }
        fn is_ready(&self) -> bool {
            self.ready.load(std::sync::atomic::Ordering::Acquire)
        }
        fn telemetry(&self) -> Arc<EngineTelemetry> {
            Arc::clone(&self.telemetry)
        }
        fn tokenize(&self, _text: &str, _add_special: bool) -> Result<Vec<u32>, String> {
            Ok(vec![1])
        }
        fn detokenize(&self, _tokens: &[u32]) -> Result<String, String> {
            Ok("ok".into())
        }
        fn format_chat(&self, _messages: &[ChatMessage]) -> String {
            String::new()
        }
        fn start_generation(&self, _req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
            let (_tx, rx) = mpsc::channel(1);
            rx
        }
    }

    #[tokio::test]
    async fn health_is_reachable_with_503_before_backend_install() {
        let deferred = DeferredHttpBackend::loading("Qwen4-35B-A3B");
        let state = HttpServerState::new(Arc::clone(&deferred) as Arc<dyn HttpEngineBackend>);
        let app = build_http_router(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::new();
        let loading = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .expect("health while loading");
        assert_eq!(loading.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        let body = loading.text().await.expect("body");
        assert!(body.contains("Loading model"), "{body}");

        let backend = Arc::new(StubReadyBackend {
            ready: std::sync::atomic::AtomicBool::new(true),
            telemetry: Arc::new(EngineTelemetry::default()),
        });
        deferred.install(backend);
        state.set_ready(true);

        let ready = client
            .get(format!("http://{addr}/health"))
            .send()
            .await
            .expect("health after install");
        assert_eq!(ready.status(), reqwest::StatusCode::OK);
        let ready_json: serde_json::Value = ready.json().await.expect("json");
        assert_eq!(ready_json["status"], "ok");

        server.abort();
    }
}
