//! Standalone `oflo-engine` HTTP inference server binary.
//!
//! Pure local `/v1/*` inference server with zero `llama.cpp`, Ollama, `ggml`, or `cudart`
//! runtime dependencies. Exposes `/v1/chat/completions`, `/v1/completions`, `/v1/models`,
//! `/v1/health`, `/tokenize`, `/detokenize`, `/health` (HTTP 503 during load -> HTTP 200 ready),
//! and `/metrics`.

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use oflo_engine::startup::{
    GraphPrewarmConfig, StaticPrefetchMode, WarmStartupConfig, WarmStartupLoader,
};
use oflo_engine::{
    build_http_router, summarize_plan, ChatMessage, EngineTelemetry, GenerationEvent,
    GenerationRequest, HardwareBudgetSpec, HttpEngineBackend, HttpServerState, LoadPhase,
    OfloEngine, RemoteStagePeer, StartupProgress,
};
use oflo_rpc::WireDtype;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Notify};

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
            // Drop-in Strata / RPC arg compatibility (accepted cleanly without error).
            "-b" | "--batch-size" | "-np" | "--parallel" | "-ngl" | "--n-gpu-layers"
            | "--cache-type-k" | "--cache-type-v" | "--spec-type" | "--draft-max"
            | "--draft-min" | "--draft-p-min" | "--slot-prompt-similarity" | "--alias"
            | "--load-mode" | "--fit" | "-cram" | "--cache-ram" | "--prio" | "--prio-batch"
            | "--poll" | "--poll-batch" | "--cache-reuse" | "--keep" | "--log-verbosity"
            | "-ot" | "--override-tensor" | "--device" | "-dev" | "--tensor-split" | "-ts"
            | "--split-mode" | "-sm" | "-ncmoe" | "-ncffn" | "--moe-cache-mib"
            | "--moe-cache-cpu-share" | "--strata-dio-qd" | "--spec-draft-n-max"
            | "--spec-ngram-mod-n-min" | "--spec-ngram-mod-n-max" | "--spec-ngram-mod-n-match"
            | "--spec-ngram-simple-size-n" | "--spec-ngram-simple-size-m" | "--kv-offload-dir"
            | "--kv-unified-per-slot" | "--reasoning-format" | "--chat-template"
            | "--chat-template-file" | "--moe-cache-mb" | "--lazy-mode" | "--strata-mode"
            | "--kv-per-slot" | "--threads-batch" | "-tb" | "--threads-http" | "--api-key"
            | "--timeout" | "--lora" | "--model-draft" | "--n-gpu-layers-draft"
            | "--fit-target" => {
                i += 2;
            }
            "--flash-attn" | "-fa" => {
                // Accepts both bare `--flash-attn` and `--flash-attn on|off|auto`.
                if raw
                    .get(i + 1)
                    .is_some_and(|next| !next.starts_with('-'))
                {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "--metrics" | "--cont-batching" | "--no-cont-batching" | "-cb"
            | "--no-mmap" | "--mlock" | "--no-webui" | "--offline" | "--no-cache-idle-slots"
            | "--kv-unified" | "-kvu" | "--jinja" | "--lazy-load" | "--dio" | "--direct-io"
            | "--no-warmup" | "--no-context-shift" | "--context-shift" | "--embeddings"
            | "--reranking" | "--verbose" | "-v" | "--slots" | "-cmoe" | "--strata-mailbox" => {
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

/// Shared `t = 0` bootstrap state enabling immediate `/health` and `/v1/health` HTTP responses
/// (`503` with live `LoadPhase` JSON while loading -> `200` on `ReadyStreaming`/`Ready`) on the
/// already-bound [`TcpListener`] before GGUF discovery or VRAM initialization begins.
#[derive(Clone)]
struct BootstrapState {
    model_hint: String,
    startup: Arc<StartupProgress>,
    boot_t0: Instant,
    boot_telemetry: Arc<EngineTelemetry>,
    engine: Arc<OnceLock<Arc<OfloEngine>>>,
    load_error: Arc<OnceLock<String>>,
}

impl BootstrapState {
    fn new(model_hint: String, startup: Arc<StartupProgress>, boot_t0: Instant) -> Self {
        Self {
            model_hint,
            startup,
            boot_t0,
            boot_telemetry: Arc::new(EngineTelemetry::default()),
            engine: Arc::new(OnceLock::new()),
            load_error: Arc::new(OnceLock::new()),
        }
    }

    fn is_serving_ready(&self) -> bool {
        self.startup.is_ready() && self.engine.get().is_some()
    }

    fn loading_503_response(&self) -> Response {
        let phase = self.startup.get();
        let failed = phase == LoadPhase::Failed;
        let elapsed_ms = self.boot_t0.elapsed().as_secs_f64() * 1000.0;
        let msg = if failed {
            self.load_error
                .get()
                .cloned()
                .unwrap_or_else(|| "Model initialization failed".to_string())
        } else {
            format!("Loading model ({})", phase.as_str())
        };
        let payload = serde_json::json!({
            "status": if failed { "failed" } else { "loading" },
            "ready": false,
            "phase": phase.as_str(),
            "phase_code": phase as u8,
            "elapsed_ms": elapsed_ms,
            "warm_index_hit": self.startup.warm_index_hit(),
            "engine": "oflo-engine",
            "version": "8.9.9-r2",
            "model": self.model_hint,
            "error": {
                "code": if failed { "OFLO_ERR_MODEL_LOAD_FAILED" } else { "OFLO_ERR_MODEL_LOADING" },
                "message": msg,
                "type": "unavailable_error",
                "remediation": "Wait for model initialization to complete and retry after the Retry-After interval.",
                "retryable": !failed,
                "http_status": 503,
            }
        });
        let mut resp = (StatusCode::SERVICE_UNAVAILABLE, Json(payload)).into_response();
        resp.headers_mut()
            .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
        resp
    }

    fn health_response(&self, detailed: bool) -> Response {
        let phase = self.startup.get();
        if !phase.is_ready() {
            return self.loading_503_response();
        }
        let Some(engine) = self.engine.get() else {
            return self.loading_503_response();
        };
        let startup_report = engine.startup_timing_report();
        if detailed {
            let tel = engine.telemetry();
            let req_proc = tel.requests_processing.load(Ordering::Relaxed);
            let req_total = tel.requests_total.load(Ordering::Relaxed);
            let last_ttft_ms = tel.last_ttft_us.load(Ordering::Relaxed) as f64 / 1000.0;
            let prompt_toks = tel.prompt_tokens_total.load(Ordering::Relaxed);
            let pred_toks = tel.tokens_predicted_total.load(Ordering::Relaxed);
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "status": "ok",
                    "ready": true,
                    "phase": phase.as_str(),
                    "phase_code": phase as u8,
                    "engine": "oflo-engine",
                    "version": "8.9.9-r2",
                    "model": engine.model_id(),
                    "startup": startup_report,
                    "requests_processing": req_proc,
                    "requests_total": req_total,
                    "prompt_tokens_total": prompt_toks,
                    "tokens_predicted_total": pred_toks,
                    "last_ttft_ms": last_ttft_ms,
                })),
            )
                .into_response()
        } else {
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "status": "ok",
                    "ready": true,
                    "phase": phase.as_str(),
                    "phase_code": phase as u8,
                    "engine": "oflo-engine",
                    "version": "8.9.9-r2",
                    "model": engine.model_id(),
                    "startup": startup_report,
                })),
            )
                .into_response()
        }
    }

    fn models_response(&self) -> Response {
        if !self.is_serving_ready() {
            return self.loading_503_response();
        }
        let Some(engine) = self.engine.get() else {
            return self.loading_503_response();
        };
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        (
            StatusCode::OK,
            Json(serde_json::json!({
                "object": "list",
                "data": [{
                    "id": engine.model_id(),
                    "object": "model",
                    "created": created,
                    "owned_by": "oflo-engine",
                }]
            })),
        )
            .into_response()
    }
}

/// Lock-free `OnceLock`-backed [`HttpEngineBackend`] adapter bound at `t = 0` and populated as
/// soon as background model initialization finishes.
struct LazyEngineBackend {
    bootstrap: BootstrapState,
}

impl HttpEngineBackend for LazyEngineBackend {
    fn model_id(&self) -> String {
        self.bootstrap
            .engine
            .get()
            .map(|e| e.model_id())
            .unwrap_or_else(|| self.bootstrap.model_hint.clone())
    }

    fn is_ready(&self) -> bool {
        self.bootstrap.is_serving_ready()
    }

    fn telemetry(&self) -> Arc<EngineTelemetry> {
        self.bootstrap
            .engine
            .get()
            .map(|e| e.telemetry())
            .unwrap_or_else(|| Arc::clone(&self.bootstrap.boot_telemetry))
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, String> {
        let engine = self
            .bootstrap
            .engine
            .get()
            .ok_or_else(|| "engine is still loading".to_string())?;
        engine.tokenize(text, add_special)
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        let engine = self
            .bootstrap
            .engine
            .get()
            .ok_or_else(|| "engine is still loading".to_string())?;
        engine.detokenize(tokens)
    }

    fn format_chat(&self, messages: &[ChatMessage]) -> String {
        self.bootstrap
            .engine
            .get()
            .map(|e| e.format_chat(messages))
            .unwrap_or_default()
    }

    fn format_chat_with_options(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> oflo_gguf::FormattedPrompt {
        if let Some(engine) = self.bootstrap.engine.get() {
            engine.format_chat_with_options(messages, enable_thinking)
        } else {
            oflo_gguf::FormattedPrompt {
                text: String::new(),
                already_has_bos: false,
            }
        }
    }

    fn eog_tokens(&self) -> Vec<u32> {
        self.bootstrap
            .engine
            .get()
            .map(|e| e.eog_tokens().to_vec())
            .unwrap_or_default()
    }

    fn start_generation(&self, req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
        if let Some(engine) = self.bootstrap.engine.get() {
            Arc::clone(engine).start_generation_arc(req)
        } else {
            let (tx, rx) = mpsc::channel(1);
            let _ = tx.try_send(GenerationEvent::Error("engine is still loading".to_string()));
            rx
        }
    }

    fn start_generation_arc(
        self: Arc<Self>,
        req: GenerationRequest,
    ) -> mpsc::Receiver<GenerationEvent> {
        if let Some(engine) = self.bootstrap.engine.get() {
            Arc::clone(engine).start_generation_arc(req)
        } else {
            let (tx, rx) = mpsc::channel(1);
            let _ = tx.try_send(GenerationEvent::Error("engine is still loading".to_string()));
            rx
        }
    }
}

async fn bootstrap_gate_middleware(
    State(bs): State<BootstrapState>,
    req: Request,
    next: Next,
) -> Response {
    match req.uri().path() {
        "/health" => bs.health_response(false),
        "/v1/health" => bs.health_response(true),
        "/v1/models" => bs.models_response(),
        "/metrics" => next.run(req).await,
        _ => {
            if !bs.is_serving_ready() {
                bs.loading_503_response()
            } else {
                next.run(req).await
            }
        }
    }
}

fn build_bootstrap_app(bootstrap: BootstrapState, http_state: HttpServerState) -> Router {
    build_http_router(http_state)
        .layer(middleware::from_fn_with_state(bootstrap, bootstrap_gate_middleware))
}

#[tokio::main]
async fn main() {
    let boot_t0 = Instant::now();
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

    let Some(model_path) = args.model.clone() else {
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

    // Bind `TcpListener` at t = 0 BEFORE GPU probing, GGUF discovery, or model loading so
    // `/health` and `/v1/health` respond immediately with live `503` `LoadPhase` JSON and flip
    // to `200` on the exact same listener the instant `ReadyStreaming` / `Ready` is reached!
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
    eprintln!(
        "oflo-engine HTTP server listening on http://{bind_addr} (t=0 bind in {:.2} ms; loading model...)",
        boot_t0.elapsed().as_secs_f64() * 1000.0
    );

    let model_hint = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("loading")
        .to_string();
    let startup = Arc::new(StartupProgress::new());
    let bootstrap = BootstrapState::new(model_hint, Arc::clone(&startup), boot_t0);
    let lazy_backend: Arc<dyn HttpEngineBackend> = Arc::new(LazyEngineBackend {
        bootstrap: bootstrap.clone(),
    });
    let http_state = HttpServerState::new(lazy_backend);
    let app = build_bootstrap_app(bootstrap.clone(), http_state.clone());

    let load_failed_notify = Arc::new(Notify::new());
    let load_failed_notify_bg = Arc::clone(&load_failed_notify);
    let bootstrap_bg = bootstrap.clone();
    let http_state_bg = http_state.clone();
    let args_bg = args.clone();
    let model_path_bg = model_path.clone();
    let rt_handle_bg = tokio::runtime::Handle::current();

    let loader_thread = std::thread::Builder::new()
        .name("oflo-bootstrap-loader".to_string())
        .spawn(move || {
            let gpu_caps = match args_bg.force_track {
                Some(ft) => oflo_cuda::OfloGpuCapabilities::probe_with_override(0, Some(ft)),
                None => oflo_cuda::OfloGpuCapabilities::probe(),
            };
            let mut budget = HardwareBudgetSpec::from_gpu_caps(&gpu_caps);
            budget.cpu_physical_cores = args_bg.threads;
            budget.vram_cache_fraction = args_bg.vram_cache_frac;
            budget.prefill_ubatch_tokens = args_bg.ubatch_size;
            budget.max_context_tokens = args_bg.ctx_size;

            let preload_mtp = std::env::var("OFLO_MTP_DRAFT_TOKENS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
                > 0;
            let bw_cache_dir = std::env::var("OFLO_BW_CACHE_DIR")
                .ok()
                .filter(|s| !s.is_empty())
                .map(PathBuf::from);
            let warm_cfg = WarmStartupConfig {
                bw_cache_dir,
                load_vocab: true,
                preload_mtp,
                static_prefetch_mode: StaticPrefetchMode::MmapPageWarm,
                num_threads: budget.cpu_physical_cores.max(1),
                graph_prewarm: GraphPrewarmConfig {
                    enabled: budget.has_cuda,
                    async_background: true,
                    ..GraphPrewarmConfig::default()
                },
                ..WarmStartupConfig::default()
            };

            let build_peers = |n_backbone: usize| -> Vec<RemoteStagePeer> {
                let mut peers = Vec::new();
                if !args_bg.rpc_peers.is_empty() {
                    let split_start = n_backbone / 2;
                    let per_peer = (n_backbone - split_start).div_ceil(args_bg.rpc_peers.len());
                    for (idx, &addr) in args_bg.rpc_peers.iter().enumerate() {
                        let start = split_start + idx * per_peer;
                        let end = (start + per_peer).min(n_backbone);
                        if start < end {
                            peers.push(RemoteStagePeer {
                                stage_id: (idx + 1) as u16,
                                endpoint: addr,
                                layer_range: start..end,
                                wire_dtype: args_bg.wire_dtype,
                                cluster_epoch: args_bg.cluster_epoch,
                            });
                        }
                    }
                }
                peers
            };

            let engine_res = match WarmStartupLoader::load(&model_path_bg, &warm_cfg, &startup) {
                Ok(warm) => {
                    let peers = build_peers(warm.discovered.hyper.backbone_blocks);
                    OfloEngine::from_warm_startup(warm, &budget, &peers, Arc::clone(&startup))
                }
                Err(warm_err) => {
                    // Fallback cleanly for any non-standard GGUF input where fast fingerprint fails.
                    match oflo_engine::discover_and_parse_gguf(&model_path_bg, true) {
                        Ok(discovered) => {
                            let peers = build_peers(discovered.hyper.backbone_blocks);
                            OfloEngine::from_discovered(
                                discovered,
                                &budget,
                                &peers,
                                Arc::clone(&startup),
                            )
                        }
                        Err(e) => Err(format!(
                            "failed discovering GGUF {} ({warm_err}; fallback: {e})",
                            model_path_bg.display()
                        )),
                    }
                }
            };

            match engine_res {
                Ok(engine) => {
                    let engine = Arc::new(engine);
                    let rep = engine.startup_timing_report();
                    let _ = bootstrap_bg.engine.set(Arc::clone(&engine));
                    http_state_bg.set_ready(true);
                    let gov_engine = Arc::clone(&engine);
                    rt_handle_bg.spawn(async move {
                        let mut ticker = tokio::time::interval(std::time::Duration::from_secs(2));
                        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                        loop {
                            ticker.tick().await;
                            let eng = Arc::clone(&gov_engine);
                            let _ = tokio::task::spawn_blocking(move || {
                                let _ = eng.reconcile_vram_pressure_and_idle();
                            })
                            .await;
                        }
                    });
                    eprintln!(
                        "oflo-engine loaded: {} (ready_streaming={:.1} ms, ready_full={:.1} ms, warm_index_hit={}, vram_layers={}/{})",
                        summarize_plan(&engine.plan),
                        rep.ready_streaming_ms,
                        rep.ready_full_ms,
                        rep.warm_index_hit,
                        rep.layers_in_vram,
                        rep.layers_total,
                    );
                }
                Err(e) => {
                    let _ = bootstrap_bg.load_error.set(e.clone());
                    startup.set(LoadPhase::Failed);
                    print_cli_error(
                        "OFLO_CLI_ERR_ENGINE_INIT",
                        &format!("engine initialization failed: {e}"),
                        "Ensure the path contains valid GGUF v2/v3 shards and check available VRAM/RAM, or pass `--force-track cpu`.",
                    );
                    load_failed_notify_bg.notify_waiters();
                }
            }
        })
        .expect("spawn oflo-bootstrap-loader thread");

    let serve = axum::serve(listener, app).with_graceful_shutdown(async move {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = load_failed_notify.notified() => {}
        }
    });
    if let Err(e) = serve.await {
        print_cli_error(
            "OFLO_CLI_ERR_SERVER_RUNTIME",
            &format!("HTTP server exited with error: {e}"),
            "Inspect stderr logs and restart oflo-engine.",
        );
        std::process::exit(1);
    }
    let _ = loader_thread.join();
    if bootstrap.startup.get() == LoadPhase::Failed {
        std::process::exit(1);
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
    fn parses_full_strata_worker_slot_flags_without_error() {
        let parsed = parse_cli_args([
            "--host", "127.0.0.1",
            "--port", "11442",
            "--model", "D:\\models\\dsv41.gguf",
            "--no-webui",
            "--offline",
            "--load-mode", "mmap",
            "--fit", "off",
            "-cram", "0",
            "--no-cache-idle-slots",
            "--kv-unified",
            "--prio", "1",
            "--poll", "50",
            "--cache-reuse", "256",
            "--keep", "512",
            "--log-verbosity", "1",
            "--jinja",
            "-c", "32768",
            "-ub", "2048",
        ])
        .expect("parse full strata flags");
        assert_eq!(parsed.port, 11442);
        assert_eq!(parsed.ctx_size, 32768);
        assert_eq!(parsed.ubatch_size, 2048);
    }

    #[test]
    fn rejects_invalid_zero_or_nan_cli_flags() {
        assert!(parse_cli_args(["-c", "0"]).is_err());
        assert!(parse_cli_args(["-ub", "0"]).is_err());
        assert!(parse_cli_args(["--vram-cache-frac", "NaN"]).is_err());
        assert!(parse_cli_args(["--unknown-flag"]).is_err());
    }

    #[tokio::test]
    async fn t0_bind_serves_503_load_phase_json_then_flips_to_200_on_ready_streaming_and_ready() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind t=0");
        let addr = listener.local_addr().expect("local addr");

        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::DiscoveringShards);
        let bootstrap = BootstrapState::new(
            "test-model.gguf".to_string(),
            Arc::clone(&startup),
            Instant::now(),
        );
        let lazy_backend: Arc<dyn HttpEngineBackend> = Arc::new(LazyEngineBackend {
            bootstrap: bootstrap.clone(),
        });
        let http_state = HttpServerState::new(lazy_backend);
        let app = build_bootstrap_app(bootstrap.clone(), http_state.clone());

        let shutdown = Arc::new(Notify::new());
        let shutdown_bg = Arc::clone(&shutdown);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move { shutdown_bg.notified().await })
                .await;
        });

        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        // Phase 1: DiscoveringShards -> 503 with LoadPhase JSON on both /health and /v1/health
        for ep in ["/health", "/v1/health"] {
            let resp = client.get(format!("{base}{ep}")).send().await.expect("get");
            assert_eq!(resp.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
            let body: serde_json::Value = resp.json().await.expect("json");
            assert_eq!(body["ready"], false);
            assert_eq!(body["phase"], "discovering_shards");
            assert_eq!(body["phase_code"], LoadPhase::DiscoveringShards as u8);
        }

        // Phase 2: AllocatingVram -> still 503 with updated LoadPhase JSON
        startup.set(LoadPhase::AllocatingVram);
        let resp = client
            .get(format!("{base}/v1/health"))
            .send()
            .await
            .expect("get");
        assert_eq!(resp.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
        let body: serde_json::Value = resp.json().await.expect("json");
        assert_eq!(body["phase"], "allocating_vram");

        // Phase 3: Install engine & transition to ReadyStreaming -> flips to HTTP 200 OK!
        let hyper = oflo_engine::arch::ModelHyperParams {
            arch: oflo_engine::arch::ModelArchKind::Qwen3,
            raw_arch_name: "qwen3".to_string(),
            model_name: "test-model".to_string(),
            vocab_size: 16,
            block_count: 2,
            backbone_blocks: 2,
            nextn_predict_layers: 0,
            context_length: 256,
            embedding_length: 32,
            head_count: 2,
            head_count_kv: 2,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 64,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_length: 0,
            shared_ffn_length: 0,
            rope_dim: 16,
            rope_freq_base: 10_000.0,
            rope_sections: [0; 4],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 16,
            ssm_group_count: 2,
            ssm_time_step_rank: 2,
            ssm_inner_size: 32,
            recurrent_layers: Vec::new(),
            full_attention_interval: 1,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 0,
            hyper_connection: None,
            ple: None,
            engram: None,
        };
        let plan = oflo_engine::compile_execution_plan(
            hyper,
            &HardwareBudgetSpec::default(),
            &[],
        );
        let backend: Arc<dyn oflo_engine::LayerComputeBackend> =
            Arc::new(oflo_engine::ReferenceCpuBackend::from_plan(&plan));
        let engine = Arc::new(OfloEngine::with_backend(
            plan,
            backend,
            vec!["<bos>".into(), "<eos>".into()],
            0,
            1,
            Arc::clone(&startup),
        ));
        let _ = bootstrap.engine.set(engine);
        startup.set(LoadPhase::ReadyStreaming);
        http_state.set_ready(true);

        for ep in ["/health", "/v1/health"] {
            let resp = client.get(format!("{base}{ep}")).send().await.expect("get");
            assert_eq!(resp.status(), reqwest::StatusCode::OK);
            let body: serde_json::Value = resp.json().await.expect("json");
            assert_eq!(body["ready"], true);
            assert_eq!(body["phase"], "ready_streaming");
            assert_eq!(body["status"], "ok");
        }

        // Phase 4: Ready -> remains HTTP 200 OK with phase = "ready"
        startup.set(LoadPhase::Ready);
        let resp = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("get");
        assert_eq!(resp.status(), reqwest::StatusCode::OK);
        let body: serde_json::Value = resp.json().await.expect("json");
        assert_eq!(body["phase"], "ready");

        shutdown.notify_waiters();
        let _ = server.await;
    }

    #[test]
    fn parses_full_wired_rpc_strata_plan_cli_args_and_preserves_rpc_peers() {
        let parsed = parse_cli_args([
            "--host", "127.0.0.1", "--port", "11436", "--model", "model.gguf",
            "--no-webui", "--offline", "--load-mode", "mmap", "--lazy-mode", "on",
            "--log-verbosity", "1", "-ngl", "999", "-np", "1", "-c", "32768",
            "-b", "2048", "-ub", "2048", "--flash-attn", "on", "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0", "--context-shift", "--keep", "512",
            "--slot-prompt-similarity", "0.1", "--slots", "--metrics", "-cb", "-kvu",
            "--kv-unified-per-slot", "32768", "-t", "5", "-tb", "5", "--prio", "1",
            "--prio-batch", "0", "--poll", "50", "--poll-batch", "0",
            "--cache-reuse", "256", "-cram", "256", "--rpc", "192.168.0.49:50052",
            "--fit", "off", "--device", "CUDA0,RPC0", "--split-mode", "layer",
            "--tensor-split", "0.9000,0.1000", "-ncmoe", "36", "--moe-cache-mib", "12036,0",
            "--moe-cache-cpu-share", "0.54", "--strata-mailbox", "--strata-dio-qd", "32",
            "-ot", ".*engram.*=CPU", "-ot", "token_embd\\.weight=RPC0[192.168.0.49:50052]",
            "--spec-type", "ngram-mod,ngram-simple", "--spec-draft-n-max", "8",
            "--spec-ngram-mod-n-min", "4", "--spec-ngram-mod-n-max", "8",
            "--spec-ngram-mod-n-match", "8", "--spec-ngram-simple-size-n", "3",
            "--spec-ngram-simple-size-m", "8",
        ])
        .expect("parse full wired_rpc strata args");
        assert_eq!(parsed.port, 11436);
        assert_eq!(parsed.rpc_peers.len(), 1);
        assert_eq!(parsed.rpc_peers[0].to_string(), "192.168.0.49:50052");
    }
}
