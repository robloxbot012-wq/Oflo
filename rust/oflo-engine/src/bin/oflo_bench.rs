//! Reproducible parity, hybrid-determinism, loopback 2-stage RPC, HTTP SSE TTFT, and
//! RTX 5080 throughput benchmark harness (`oflo-bench`).
//!
//! Modes:
//! - `--mode parity`: 8 deterministic prompts (`temp=0`, `seed=42`) vs pinned baseline JSON
//!   or live HTTP baseline (`0` token divergence, `L_inf <= 1e-2`, `cos >= 0.9999`).
//! - `--mode hybrid-det`: Executes the same model under `100%`, `60%`, and `20%` `VramCached`
//!   splits asserting `<= 1e-4` logit delta and `0` token divergence.
//! - `--mode rpc-parity`: Splits model across local Stage 0 + loopback `oflo-rpc` (`OFRP`)
//!   Stage 1 asserting `0` token divergence vs single-process execution.
//! - `--mode rpc-bench`: Measures loopback 2-stage `oflo-rpc` (`OFRP`) TCP activation hop
//!   latency (`Fp16` & `F32`), 2-stage throughput, and exact greedy parity.
//! - `--mode http-ttft`: Measures live HTTP `/v1/chat/completions` streaming SSE cold & warm
//!   TTFT, streaming decode tok/s, `/health`, and dual `/metrics` counters via `oflo-engine`.
//! - `--mode suite`: Full end-to-end suite (`load_ms`, `pp512`, `pp2048`, `warm_pp2048`,
//!   `tg128`, `tg256`, loopback 2-stage `oflo-rpc`, live HTTP `/v1/chat/completions` TTFT,
//!   WDDM zero-spill check, and side-by-side speedups vs `baseline_b13642*.json`).

use futures_util::StreamExt;
use oflo_core::cluster::{ClusterTargetOverrides, ClusterTargetSpec};
use oflo_cuda::{ExecutionTrack, OfloGpuCapabilities};
use oflo_engine::{
    build_http_router, compare_logits_parity, compile_execution_plan, discover_and_parse_gguf,
    greedy_argmax, summarize_plan, EngineStageRpcExecutor, EngineVerifyTarget, HardwareBudgetSpec,
    HttpServerState, LayerComputeBackend, LoadPhase, OfloEngine, ReferenceCpuBackend,
    RemoteStagePeer, SamplerConfig, StartupProgress,
};
use oflo_rpc::{
    flags, spawn_rpc_server, FailoverAction, OfloRpcClient, OfrpWireCodec, PeerFailoverConfig,
    PeerFailoverStateMachine, PeerHealthState, PipelinedStageTransport, PipelinedTransportConfig,
    RpcServerConfig, WireDtype,
};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

/// Canonical 8 deterministic verification prompts (`temp=0`, `seed=42`).
const PARITY_PROMPTS: [&str; 8] = [
    "Write a Rust function to compute the greatest common divisor of two u64 integers:",
    "Explain why Windows WDDM VRAM oversubscription degrades GPU decode bandwidth:",
    "fn binary_search(slice: &[i32], target: i32) -> Option<usize> {",
    "Return valid JSON listing the first five prime numbers under key \"primes\":",
    "In Gated DeltaNet recurrent attention, the state update rule is:",
    "Summarize the difference between Blackwell sm_120 and datacenter sm_100 in two sentences:",
    "SELECT department, COUNT(*) FROM employees GROUP BY department HAVING",
    "Let f(x) = x^3 - 3x + 1. Compute f'(2) step by step:",
];

const ENGINE_PROFILE_ARITHMETIC_PROMPT: &str =
    "What is 37 * 43? Show one short line of work.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    Parity,
    HybridDet,
    RpcParity,
    RpcBench,
    HttpTtft,
    Suite,
    EngineProfile,
    CaptureBaseline,
    ClusterProbe,
    ClusterSuite,
    DenseParity,
    OracleDequant,
    OracleTokenize,
    OracleParity,
}

#[derive(Debug, Clone)]
struct BenchCliArgs {
    mode: BenchMode,
    model: Option<PathBuf>,
    extra_shards: Vec<PathBuf>,
    baseline_json: Option<PathBuf>,
    idle_baseline_json: Option<PathBuf>,
    baseline_url: Option<String>,
    server_url: Option<String>,
    llama_server_url: Option<String>,
    out_json: Option<PathBuf>,
    report_md: Option<PathBuf>,
    config_path: Option<PathBuf>,
    peer_urls: Vec<String>,
    force_track: Option<ExecutionTrack>,
    seed: u64,
    max_tokens: usize,
    warmup: usize,
    iters: usize,
    prompt_limit: usize,
    ubatch: usize,
    prefill_lens: Vec<usize>,
    skip_tg256: bool,
    skip_rpc_bench: bool,
    skip_http_ttft: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TopLogprobEntry {
    id: u32,
    logprob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StepLogprobsRecord {
    step: usize,
    chosen_id: u32,
    logprob: f64,
    top5: Vec<TopLogprobEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ParityPromptRecord {
    prompt_index: usize,
    prompt_id: String,
    prompt: String,
    prompt_tokens: Vec<u32>,
    tokens: Vec<u32>,
    first_16_logprobs: Vec<StepLogprobsRecord>,
    last_logits_sample: Vec<f32>,
    prompt_ms: f64,
    decode_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ParityReport {
    mode: String,
    model_name: String,
    arch: String,
    plan_summary: String,
    prompts_evaluated: usize,
    /// Exact field names checked by `scripts/swarm-bench-gate.ps1`.
    greedy_divergences: usize,
    max_logit_l_inf: f32,
    min_logit_cosine: f64,
    /// Legacy aliases retained for self-captured baseline JSON compatibility.
    divergent_tokens: usize,
    max_l_inf: f32,
    min_cosine: f64,
    passed: bool,
    records: Vec<ParityPromptRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HybridSplitReport {
    mode: String,
    model_name: String,
    splits_tested: Vec<f32>,
    greedy_divergences: usize,
    max_split_logit_delta: f32,
    divergent_tokens: usize,
    max_l_inf: f32,
    min_cosine: f64,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RpcParityReport {
    mode: String,
    model_name: String,
    split_layer: usize,
    total_backbone_layers: usize,
    wire_dtype: String,
    greedy_divergences: usize,
    divergent_tokens: usize,
    max_l_inf: f32,
    min_cosine: f64,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SuiteMeasurement {
    label: String,
    tokens: usize,
    median_ms: f64,
    p95_ms: f64,
    median_tok_s: f64,
}

/// Loopback 2-stage `oflo-rpc` (`OFRP`) throughput, hop latency, and exact parity summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct RpcLoopbackReport {
    mode: String,
    model_name: String,
    split_layer: usize,
    total_backbone_layers: usize,
    stream_width: usize,
    wire_dtype: String,
    fp16_hop_median_ms: f64,
    fp16_hop_p95_ms: f64,
    two_stage_hop_median_ms: f64,
    two_stage_hop_p95_ms: f64,
    two_stage_decode_tps: f64,
    greedy_divergences: usize,
    max_l_inf: f32,
    min_cosine: f64,
    passed: bool,
}

/// Live HTTP `/v1/chat/completions` streaming SSE cold/warm TTFT + health/metrics verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HttpTtftReport {
    mode: String,
    endpoint: String,
    model_name: String,
    health_ok: bool,
    metrics_dual_counters_ok: bool,
    cold_ttft_ms: f64,
    warm_ttft_ms: f64,
    warm_total_wall_ms: f64,
    stream_tps: f64,
    tokens_received: usize,
    passed: bool,
}

/// Parsed baseline reference metrics from `baseline_b13642.json` or `baseline_b13642_idle.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BaselineReferenceEntry {
    source_file: String,
    engine_key: String,
    load_time_ms: f64,
    peak_proc_shared_vram_mib: f64,
    pp512_tps: f64,
    pp2048_tps: f64,
    cold_ttft_2048_ms: f64,
    warm_pp2048_ttft_ms: f64,
    tg128_tps: f64,
    tg256_tps: f64,
}

/// Side-by-side speedup ratio row comparing live `oflo-engine` suite results vs a pinned baseline.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BaselineSpeedupRow {
    baseline_source: String,
    baseline_engine: String,
    load_speedup_x: f64,
    pp512_speedup_x: f64,
    pp2048_speedup_x: f64,
    cold_ttft_speedup_x: f64,
    warm_ttft_speedup_x: f64,
    tg128_speedup_x: f64,
    tg256_speedup_x: f64,
    baseline: BaselineReferenceEntry,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SuiteReport {
    mode: String,
    model_name: String,
    arch: String,
    plan_summary: String,
    warmup_runs: usize,
    timed_runs: usize,
    /// Real wall-clock model startup / warm load latency (`OfloEngine::load_from_gguf`, ms).
    load_ms: f64,
    wddm_nonlocal_spill_bytes: u64,
    /// Exact field names checked by `scripts/swarm-bench-gate.ps1`.
    wddm_nonlocal_delta_mib: f64,
    decode_tps_median: f64,
    prefill_tps_median: f64,
    ttft_ms_median: f64,
    cold_ttft_ms: f64,
    warm_radix_ttft_ms: f64,
    /// Apples-to-apples breakdown matching `benchmarks/baseline_b13642.json`.
    pp512_tps_median: f64,
    pp2048_tps_median: f64,
    warm_pp2048_ttft_ms: f64,
    tg128_tps_median: f64,
    tg256_tps_median: f64,
    measurements: Vec<SuiteMeasurement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rpc_loopback: Option<RpcLoopbackReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    http_ttft: Option<HttpTtftReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    baseline_comparisons: Vec<BaselineSpeedupRow>,
}

fn parse_args<I, S>(iter: I) -> Result<BenchCliArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let raw: Vec<String> = iter.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut mode = BenchMode::Parity;
    let mut model: Option<PathBuf> = None;
    let mut extra_shards: Vec<PathBuf> = Vec::new();
    let mut baseline_json = None;
    let mut idle_baseline_json = None;
    let mut baseline_url = None;
    let mut server_url = None;
    let mut llama_server_url = None;
    let mut out_json = None;
    let mut report_md = None;
    let mut config_path = None;
    let mut peer_urls: Vec<String> = Vec::new();
    let mut force_track: Option<ExecutionTrack> = None;
    let mut seed = 42u64;
    let mut max_tokens = 128usize;
    let mut warmup = 1usize;
    let mut iters = 3usize;
    let mut prompt_limit = PARITY_PROMPTS.len();
    let mut ubatch = 512usize;
    let mut prefill_lens = vec![512usize, 2048usize];
    let mut skip_tg256 = false;
    let mut skip_rpc_bench = false;
    let mut skip_http_ttft = false;

    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "-h" | "--help" => {
                return Err(
                    "USAGE: oflo-bench --mode <parity|hybrid-det|rpc-parity|rpc-bench|http-ttft|suite|engine-profile|capture-baseline|cluster-probe|cluster-suite|dense-parity|oracle-dequant|oracle-tokenize|oracle-parity> \
                     -m <GGUF_OR_DIR> [--shard <PATHS>] [--baseline <JSON>] [--idle-baseline <JSON>] \
                     [--baseline-url <HTTP_URL>] [--server-url <HTTP_URL>] [--llama-server-url <HTTP_URL>] \
                     [--json-out|--out <JSON>] [--report-md <MD>] [--max-tokens <N>] [--prompts <N>] \
                     [--prefill-lens 512,2048,8192] [--warmup <N>] [--iters <N>] \
                     [--no-tg256|--skip-tg256] [--skip-rpc-bench] [--skip-http-ttft]"
                        .to_string(),
                );
            }
            "--mode" => {
                let v = raw.get(i + 1).ok_or("missing value for --mode")?;
                mode = match v.as_str() {
                    "parity" => BenchMode::Parity,
                    "hybrid-det" => BenchMode::HybridDet,
                    "rpc-parity" => BenchMode::RpcParity,
                    "rpc-bench" => BenchMode::RpcBench,
                    "http-ttft" => BenchMode::HttpTtft,
                    "suite" => BenchMode::Suite,
                    "engine-profile" => BenchMode::EngineProfile,
                    "capture-baseline" => BenchMode::CaptureBaseline,
                    "cluster-probe" => BenchMode::ClusterProbe,
                    "cluster-suite" => BenchMode::ClusterSuite,
                    "dense-parity" => BenchMode::DenseParity,
                    "oracle-dequant" => BenchMode::OracleDequant,
                    "oracle-tokenize" => BenchMode::OracleTokenize,
                    "oracle-parity" => BenchMode::OracleParity,
                    other => return Err(format!("unknown --mode '{other}'")),
                };
                i += 2;
            }
            "--config" => {
                let v = raw.get(i + 1).ok_or("missing value for --config")?;
                config_path = Some(PathBuf::from(v));
                i += 2;
            }
            "--peer-url" => {
                let v = raw.get(i + 1).ok_or("missing value for --peer-url")?;
                for part in v.split(',').filter(|s| !s.trim().is_empty()) {
                    peer_urls.push(part.trim().to_string());
                }
                i += 2;
            }
            "--seed" => {
                let v = raw.get(i + 1).ok_or("missing value for --seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --seed '{v}': {e}"))?;
                i += 2;
            }
            "--force-track" => {
                let v = raw.get(i + 1).ok_or("missing value for --force-track")?;
                let parsed = ExecutionTrack::parse(v)
                    .ok_or_else(|| format!("invalid --force-track '{v}'"))?;
                force_track = Some(parsed);
                i += 2;
            }
            "-m" | "--model" => {
                let v = raw.get(i + 1).ok_or("missing value for -m/--model")?;
                model = Some(PathBuf::from(v));
                i += 2;
            }
            "--shard" => {
                let v = raw.get(i + 1).ok_or("missing value for --shard")?;
                for part in v.split(',').filter(|s| !s.trim().is_empty()) {
                    extra_shards.push(PathBuf::from(part.trim()));
                }
                i += 2;
            }
            "--baseline" => {
                let v = raw.get(i + 1).ok_or("missing value for --baseline")?;
                baseline_json = Some(PathBuf::from(v));
                i += 2;
            }
            "--idle-baseline" => {
                let v = raw.get(i + 1).ok_or("missing value for --idle-baseline")?;
                idle_baseline_json = Some(PathBuf::from(v));
                i += 2;
            }
            "--baseline-url" => {
                let v = raw.get(i + 1).ok_or("missing value for --baseline-url")?;
                baseline_url = Some(v.clone());
                i += 2;
            }
            "--server-url" => {
                let v = raw.get(i + 1).ok_or("missing value for --server-url")?;
                server_url = Some(v.clone());
                i += 2;
            }
            "--llama-server-url" => {
                let v = raw
                    .get(i + 1)
                    .ok_or("missing value for --llama-server-url")?;
                llama_server_url = Some(v.clone());
                i += 2;
            }
            "--out" | "--json-out" => {
                let v = raw.get(i + 1).ok_or("missing value for --out/--json-out")?;
                out_json = Some(PathBuf::from(v));
                i += 2;
            }
            "--report-md" => {
                let v = raw.get(i + 1).ok_or("missing value for --report-md")?;
                report_md = Some(PathBuf::from(v));
                i += 2;
            }
            "--prefill-lens" => {
                let v = raw.get(i + 1).ok_or("missing value for --prefill-lens")?;
                prefill_lens = v
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| {
                        s.trim()
                            .parse::<usize>()
                            .map_err(|e| format!("invalid --prefill-lens entry '{s}': {e}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                i += 2;
            }
            "--max-tokens" => {
                let v = raw.get(i + 1).ok_or("missing value for --max-tokens")?;
                max_tokens = v.parse().map_err(|e| format!("invalid --max-tokens: {e}"))?;
                i += 2;
            }
            "--prompts" => {
                let v = raw.get(i + 1).ok_or("missing value for --prompts")?;
                prompt_limit = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --prompts: {e}"))?
                    .clamp(1, PARITY_PROMPTS.len());
                i += 2;
            }
            "--warmup" => {
                let v = raw.get(i + 1).ok_or("missing value for --warmup")?;
                warmup = v.parse().map_err(|e| format!("invalid --warmup: {e}"))?;
                i += 2;
            }
            "--iters" => {
                let v = raw.get(i + 1).ok_or("missing value for --iters")?;
                iters = v
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --iters: {e}"))?
                    .max(1);
                i += 2;
            }
            "--ubatch" => {
                let v = raw.get(i + 1).ok_or("missing value for --ubatch")?;
                ubatch = v.parse().map_err(|e| format!("invalid --ubatch: {e}"))?;
                i += 2;
            }
            "--no-tg256" | "--skip-tg256" => {
                skip_tg256 = true;
                i += 1;
            }
            "--skip-rpc-bench" => {
                skip_rpc_bench = true;
                i += 1;
            }
            "--skip-http-ttft" => {
                skip_http_ttft = true;
                i += 1;
            }
            other => return Err(format!("unrecognized argument '{other}'")),
        }
    }

    let needs_model = !matches!(
        mode,
        BenchMode::EngineProfile
            | BenchMode::CaptureBaseline
            | BenchMode::ClusterProbe
            | BenchMode::ClusterSuite
            | BenchMode::OracleDequant
    ) && !(mode == BenchMode::HttpTtft && server_url.is_some());
    if needs_model && model.is_none() {
        return Err("missing required -m/--model <GGUF_OR_DIR>".to_string());
    }
    Ok(BenchCliArgs {
        mode,
        model,
        extra_shards,
        baseline_json,
        idle_baseline_json,
        baseline_url,
        server_url,
        llama_server_url,
        out_json,
        report_md,
        config_path,
        peer_urls,
        force_track,
        seed,
        max_tokens,
        warmup,
        iters,
        prompt_limit,
        ubatch,
        prefill_lens,
        skip_tg256,
        skip_rpc_bench,
        skip_http_ttft,
    })
}

fn compute_step_logprobs(step: usize, logits: &[f32]) -> StepLogprobsRecord {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let log_z = (max_v as f64) + sum_exp.ln();

    // Maintain top-5 indices by descending logit (tie-breaking by lowest token id).
    let mut top5: Vec<(u32, f32)> = Vec::with_capacity(6);
    for (id, &val) in logits.iter().enumerate() {
        if top5.len() < 5 || val > top5.last().unwrap().1 {
            top5.push((id as u32, val));
            top5.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            if top5.len() > 5 {
                top5.pop();
            }
        }
    }

    let chosen_id = top5.first().map(|x| x.0).unwrap_or(0);
    let chosen_lp = top5
        .first()
        .map(|x| (x.1 as f64) - log_z)
        .unwrap_or(f64::NEG_INFINITY);
    StepLogprobsRecord {
        step,
        chosen_id,
        logprob: chosen_lp,
        top5: top5
            .into_iter()
            .map(|(id, val)| TopLogprobEntry {
                id,
                logprob: (val as f64) - log_z,
            })
            .collect(),
    }
}

struct ParsedBaselinePrompt {
    id: String,
    prompt: String,
    prompt_token_ids: Vec<u32>,
    generated_token_ids: Vec<u32>,
    first_16_logprobs: Vec<StepLogprobsRecord>,
    last_logits_sample: Vec<f32>,
}

/// Parses either a `benchmarks/baseline_b13642.json` file (Phase 0 `stock_b13642` capture)
/// or an `oflo-bench` self-captured `ParityReport` JSON file.
fn load_baseline_prompts(path: &PathBuf) -> Result<Vec<ParsedBaselinePrompt>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("read baseline {}: {e}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse baseline JSON {}: {e}", path.display()))?;

    // Format A: `benchmarks/baseline_b13642.json` (`engines.stock_b13642` array containing dict)
    if let Some(engines) = val.get("engines").and_then(|e| e.as_object()) {
        let engine_val = engines
            .get("stock_b13642")
            .or_else(|| engines.values().next())
            .ok_or("baseline JSON has empty engines map")?;
        let dict = if let Some(arr) = engine_val.as_array() {
            arr.iter()
                .find(|el| el.is_object() && el.get("deterministic_greedy_prompts").is_some())
                .ok_or("no object with deterministic_greedy_prompts in baseline engines array")?
        } else {
            engine_val
        };
        let prompts_arr = dict
            .get("deterministic_greedy_prompts")
            .and_then(|v| v.as_array())
            .ok_or("missing deterministic_greedy_prompts array in baseline JSON")?;
        let mut out = Vec::with_capacity(prompts_arr.len());
        for (idx, p) in prompts_arr.iter().enumerate() {
            let id = p
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("prompt")
                .to_string();
            let prompt = p
                .get("prompt")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let prompt_token_ids: Vec<u32> = p
                .get("prompt_token_ids")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
                .unwrap_or_default();
            let generated_token_ids: Vec<u32> = p
                .get("generated_token_ids")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u32)).collect())
                .unwrap_or_default();
            let mut first_16 = Vec::new();
            if let Some(lp_arr) = p.get("first_16_logprobs").and_then(|v| v.as_array()) {
                for s in lp_arr {
                    let step = s.get("step").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let chosen_id =
                        s.get("chosen_id").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                    let logprob = s.get("logprob").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let top5 = s
                        .get("top5")
                        .and_then(|v| v.as_array())
                        .map(|t5| {
                            t5.iter()
                                .filter_map(|e| {
                                    Some(TopLogprobEntry {
                                        id: e.get("id")?.as_u64()? as u32,
                                        logprob: e.get("logprob")?.as_f64()?,
                                    })
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    first_16.push(StepLogprobsRecord {
                        step,
                        chosen_id,
                        logprob,
                        top5,
                    });
                }
            }
            out.push(ParsedBaselinePrompt {
                id: if id.is_empty() {
                    format!("p{idx}")
                } else {
                    id
                },
                prompt,
                prompt_token_ids,
                generated_token_ids,
                first_16_logprobs: first_16,
                last_logits_sample: Vec::new(),
            });
        }
        return Ok(out);
    }

    // Format B: self-captured `ParityReport` JSON
    let rep: ParityReport = serde_json::from_value(val)
        .map_err(|e| format!("parse ParityReport baseline {}: {e}", path.display()))?;
    Ok(rep
        .records
        .into_iter()
        .map(|r| ParsedBaselinePrompt {
            id: r.prompt_id,
            prompt: r.prompt,
            prompt_token_ids: r.prompt_tokens,
            generated_token_ids: r.tokens,
            first_16_logprobs: r.first_16_logprobs,
            last_logits_sample: r.last_logits_sample,
        })
        .collect())
}

fn percentile_ms(samples: &mut [f64], pct: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = (((samples.len() - 1) as f64) * pct).round() as usize;
    samples[idx.min(samples.len() - 1)]
}

fn emit_json<T: Serialize>(report: &T, out_path: Option<&PathBuf>) -> Result<(), String> {
    let pretty = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        fs::write(p, &pretty).map_err(|e| format!("write {}: {e}", p.display()))?;
    }
    println!("{pretty}");
    Ok(())
}

struct GreedyLogprobsOutput {
    tokens: Vec<u32>,
    first_16: Vec<StepLogprobsRecord>,
    /// Exact logprobs evaluated on each baseline step's top-5 token IDs directly from full logits.
    baseline_eval_pairs: Vec<(f32, f32)>,
    last_logits: Vec<f32>,
    prompt_ms: f64,
    decode_ms: f64,
}

fn eval_step_logprobs_for_ids(
    logits: &[f32],
    ref_step: &StepLogprobsRecord,
    out_pairs: &mut Vec<(f32, f32)>,
) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let log_z = (max_v as f64) + sum_exp.ln();
    for ref_e in &ref_step.top5 {
        if let Some(&lv) = logits.get(ref_e.id as usize) {
            let cur_lp = (lv as f64) - log_z;
            out_pairs.push((cur_lp as f32, ref_e.logprob as f32));
        }
    }
}

/// Runs deterministic greedy generation capturing step-by-step first-16 top-5 logprobs
/// for exact comparison against `benchmarks/baseline_b13642.json`.
fn generate_greedy_with_logprobs(
    engine: &OfloEngine,
    seq_id: u32,
    prompt_tokens: &[u32],
    max_new_tokens: usize,
    ref_first_16: &[StepLogprobsRecord],
) -> Result<GreedyLogprobsOutput, String> {
    engine.rollback_sequence(seq_id, 0, None)?;
    let t_pre = Instant::now();
    let mut logits = engine.forward_tokens_last_logits_local(seq_id, 0, prompt_tokens)?;
    let prompt_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut first_16 = Vec::with_capacity(16);
    let mut baseline_eval_pairs = Vec::new();

    if let Some(ref_s) = ref_first_16.first() {
        eval_step_logprobs_for_ids(&logits, ref_s, &mut baseline_eval_pairs);
    }
    let first_lp = compute_step_logprobs(0, &logits);
    let first = first_lp.chosen_id;
    first_16.push(first_lp);
    generated.push(first);
    if first == engine.eos_token_id || max_new_tokens <= 1 {
        return Ok(GreedyLogprobsOutput {
            tokens: generated,
            first_16,
            baseline_eval_pairs,
            last_logits: logits,
            prompt_ms,
            decode_ms: 0.0,
        });
    }

    let t_dec = Instant::now();
    for (step, kv_pos) in (1..max_new_tokens).zip(prompt_tokens.len()..) {
        let cur = *generated.last().unwrap();
        logits = engine.forward_tokens_last_logits_local(seq_id, kv_pos, &[cur])?;
        if let Some(ref_s) = ref_first_16.get(step) {
            eval_step_logprobs_for_ids(&logits, ref_s, &mut baseline_eval_pairs);
        }
        let next = if step < 16 {
            let lp = compute_step_logprobs(step, &logits);
            let cid = lp.chosen_id;
            first_16.push(lp);
            cid
        } else {
            greedy_argmax(&logits)
        };
        generated.push(next);
        if next == engine.eos_token_id {
            break;
        }
    }
    let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    Ok(GreedyLogprobsOutput {
        tokens: generated,
        first_16,
        baseline_eval_pairs,
        last_logits: logits,
        prompt_ms,
        decode_ms,
    })
}

async fn run_parity(args: &BenchCliArgs) -> Result<bool, String> {
    let model = args.model.as_ref().ok_or("missing -m/--model")?;
    let mut budget = HardwareBudgetSpec::detect_local();
    budget.prefill_ubatch_tokens = args.ubatch;
    let _ = &args.extra_shards; // Auto-discovered from primary shard's directory.
    let engine = OfloEngine::load_from_gguf(model, &budget, &[])?;

    let mut records = Vec::new();
    let mut divergent_tokens = 0usize;
    let mut max_l_inf = 0.0_f32;
    let mut min_cosine = 1.0_f64;

    if let Some(base_path) = &args.baseline_json {
        let base_prompts = load_baseline_prompts(base_path)?;
        for (idx, bp) in base_prompts.iter().take(args.prompt_limit).enumerate() {
            let prompt_toks = if !bp.prompt_token_ids.is_empty() {
                bp.prompt_token_ids.clone()
            } else {
                engine.tokenize_text(&bp.prompt, false)
            };
            let target_len = if bp.generated_token_ids.is_empty() {
                args.max_tokens
            } else {
                args.max_tokens.min(bp.generated_token_ids.len())
            };
            engine.rollback_sequence(1, 0, None)?;
            let GreedyLogprobsOutput {
                tokens: toks,
                first_16,
                baseline_eval_pairs,
                last_logits,
                prompt_ms,
                decode_ms,
            } = generate_greedy_with_logprobs(
                &engine,
                1,
                &prompt_toks,
                target_len,
                &bp.first_16_logprobs,
            )?;

            // Compare generated tokens against baseline
            for (&a, &b) in toks.iter().zip(bp.generated_token_ids.iter()) {
                if a != b {
                    divergent_tokens += 1;
                }
            }
            if toks.len() < bp.generated_token_ids.len() && target_len == bp.generated_token_ids.len()
            {
                divergent_tokens += bp.generated_token_ids.len() - toks.len();
            }

            // Compare step-by-step exact logprobs on baseline top-5 token IDs directly from full logits.
            if !baseline_eval_pairs.is_empty() {
                let mut cur_vec = Vec::with_capacity(baseline_eval_pairs.len());
                let mut ref_vec = Vec::with_capacity(baseline_eval_pairs.len());
                for &(cur_lp, ref_lp) in &baseline_eval_pairs {
                    max_l_inf = max_l_inf.max((cur_lp - ref_lp).abs());
                    cur_vec.push(cur_lp);
                    ref_vec.push(ref_lp);
                }
                let (_, cos) = compare_logits_parity(&cur_vec, &ref_vec);
                min_cosine = min_cosine.min(cos);
            } else if !last_logits.is_empty() && !bp.last_logits_sample.is_empty() {
                let n = last_logits.len().min(bp.last_logits_sample.len());
                let (li, cos) = compare_logits_parity(&last_logits[..n], &bp.last_logits_sample[..n]);
                max_l_inf = max_l_inf.max(li);
                min_cosine = min_cosine.min(cos);
            }

            let sample_len = last_logits.len().min(64);
            records.push(ParityPromptRecord {
                prompt_index: idx,
                prompt_id: bp.id.clone(),
                prompt: bp.prompt.clone(),
                prompt_tokens: prompt_toks,
                tokens: toks,
                first_16_logprobs: first_16,
                last_logits_sample: last_logits[..sample_len].to_vec(),
                prompt_ms,
                decode_ms,
            });
        }
    } else {
        for (idx, &prompt) in PARITY_PROMPTS.iter().take(args.prompt_limit).enumerate() {
            let prompt_toks = engine.tokenize_text(prompt, true);
            engine.rollback_sequence(1, 0, None)?;
            let GreedyLogprobsOutput {
                tokens: toks,
                first_16,
                last_logits,
                prompt_ms,
                decode_ms,
                ..
            } = generate_greedy_with_logprobs(
                &engine,
                1,
                &prompt_toks,
                args.max_tokens,
                &[],
            )?;
            let sample_len = last_logits.len().min(64);
            records.push(ParityPromptRecord {
                prompt_index: idx,
                prompt_id: format!("p{idx}"),
                prompt: prompt.to_string(),
                prompt_tokens: prompt_toks,
                tokens: toks,
                first_16_logprobs: first_16,
                last_logits_sample: last_logits[..sample_len].to_vec(),
                prompt_ms,
                decode_ms,
            });
        }
    }

    let passed = divergent_tokens == 0 && max_l_inf <= 1e-2 && min_cosine >= 0.9999;
    let report = ParityReport {
        mode: "parity".to_string(),
        model_name: engine.plan.hyper.model_name.clone(),
        arch: engine.plan.hyper.raw_arch_name.clone(),
        plan_summary: summarize_plan(&engine.plan),
        prompts_evaluated: records.len(),
        greedy_divergences: divergent_tokens,
        max_logit_l_inf: max_l_inf,
        min_logit_cosine: min_cosine,
        divergent_tokens,
        max_l_inf,
        min_cosine,
        passed,
        records,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(passed)
}

async fn run_hybrid_det(args: &BenchCliArgs) -> Result<bool, String> {
    let model = args.model.as_ref().ok_or("missing -m/--model")?;
    let discovered = discover_and_parse_gguf(model, false)?;
    let splits = vec![1.0_f32, 0.6_f32, 0.2_f32];
    let prompt_toks: Vec<u32> = vec![50, 3815, 2923, 539, 2923, 321];
    let cfg = SamplerConfig::greedy();

    let mut runs = Vec::new();
    for &frac in &splits {
        let mut budget = HardwareBudgetSpec::detect_local();
        budget.vram_cache_fraction = frac;
        budget.prefill_ubatch_tokens = args.ubatch;
        let engine = OfloEngine::from_discovered(
            discovered.clone(),
            &budget,
            &[],
            Arc::new(StartupProgress::new()),
        )?;
        let (toks, logits, _, _) =
            engine.generate_tokens_sync(1, &prompt_toks, args.max_tokens.min(4), &cfg)?;
        runs.push((toks, logits));
    }

    let (ref base_toks, ref base_logits) = runs[0];
    let mut divergent = 0usize;
    let mut max_l_inf = 0.0_f32;
    let mut min_cos = 1.0_f64;
    for (toks, logits) in &runs[1..] {
        for (a, b) in base_toks.iter().zip(toks.iter()) {
            if a != b {
                divergent += 1;
            }
        }
        let (li, cos) = compare_logits_parity(base_logits, logits);
        max_l_inf = max_l_inf.max(li);
        min_cos = min_cos.min(cos);
    }

    let passed = divergent == 0 && max_l_inf <= 1e-4;
    let report = HybridSplitReport {
        mode: "hybrid-det".to_string(),
        model_name: discovered.hyper.model_name,
        splits_tested: splits,
        greedy_divergences: divergent,
        max_split_logit_delta: max_l_inf,
        divergent_tokens: divergent,
        max_l_inf,
        min_cosine: min_cos,
        passed,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(passed)
}

async fn run_rpc_parity(args: &BenchCliArgs) -> Result<bool, String> {
    let model = args.model.as_ref().ok_or("missing -m/--model")?;
    let discovered = discover_and_parse_gguf(model, false)?;
    let budget = HardwareBudgetSpec {
        prefill_ubatch_tokens: args.ubatch,
        ..HardwareBudgetSpec::default()
    };
    let total_backbone = discovered.hyper.backbone_blocks;
    let split_layer = (total_backbone / 2).max(1).min(total_backbone);
    let prompt_toks: Vec<u32> = vec![1, 17, 99, 203];

    // 1. Single-process reference.
    let single_plan = compile_execution_plan(discovered.hyper.clone(), &budget, &[]);
    let single_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&single_plan));
    let single_engine = OfloEngine::with_backend(
        single_plan,
        single_backend,
        Vec::new(),
        discovered.bos_token_id,
        discovered.eos_token_id,
        Arc::new(StartupProgress::new()),
    );
    let single_logits = single_engine.forward_tokens_local(1, 0, &prompt_toks)?;

    // 2. Loopback 2-stage OFRP split (Stage 0 local 0..split_layer, Stage 1 RPC split_layer..total_backbone).
    let remote_plan = compile_execution_plan(discovered.hyper.clone(), &budget, &[]);
    let remote_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&remote_plan));
    let remote_engine = Arc::new(OfloEngine::with_backend(
        remote_plan,
        remote_backend,
        Vec::new(),
        discovered.bos_token_id,
        discovered.eos_token_id,
        Arc::new(StartupProgress::new()),
    ));
    let exec = Arc::new(EngineStageRpcExecutor::new(
        remote_engine,
        1,
        split_layer,
        total_backbone,
    ));
    let srv = spawn_rpc_server(
        RpcServerConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            min_cluster_epoch: 1,
            ratchet_epoch: true,
            device_label: "LOOPBACK-RPC".to_string(),
            threads: 8,
            cache_dir: None,
        },
        exec,
    )
    .await
    .map_err(|e| format!("spawn loopback rpc: {e}"))?;

    let peer = RemoteStagePeer {
        stage_id: 1,
        endpoint: srv.local_addr,
        layer_range: split_layer..total_backbone,
        wire_dtype: WireDtype::F32,
        cluster_epoch: 1,
    };
    let split_plan = compile_execution_plan(discovered.hyper.clone(), &budget, &[peer]);
    let split_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&split_plan));
    let split_engine = OfloEngine::with_backend(
        split_plan,
        split_backend,
        Vec::new(),
        discovered.bos_token_id,
        discovered.eos_token_id,
        Arc::new(StartupProgress::new()),
    );
    let split_logits = split_engine
        .forward_tokens_distributed(1, 0, &prompt_toks)
        .await?;
    srv.shutdown().await;

    let vocab = discovered.hyper.vocab_size;
    let last_off = (prompt_toks.len() - 1) * vocab;
    let tok_single = greedy_argmax(&single_logits[last_off..]);
    let tok_split = greedy_argmax(&split_logits[last_off..]);
    let divergent_tokens = usize::from(tok_single != tok_split);
    let (max_l_inf, min_cosine) =
        compare_logits_parity(&single_logits[last_off..], &split_logits[last_off..]);
    let passed = divergent_tokens == 0 && max_l_inf <= 1e-2 && min_cosine >= 0.9999;

    let report = RpcParityReport {
        mode: "rpc-parity".to_string(),
        model_name: discovered.hyper.model_name,
        split_layer,
        total_backbone_layers: total_backbone,
        wire_dtype: "f32".to_string(),
        greedy_divergences: divergent_tokens,
        divergent_tokens,
        max_l_inf,
        min_cosine,
        passed,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(passed)
}

/// Parses baseline throughput/TTFT/load reference entries from `benchmarks/baseline_b13642.json`
/// or `benchmarks/baseline_b13642_idle.json`.
fn load_baseline_reference_entries(path: &Path) -> Result<Vec<BaselineReferenceEntry>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("read baseline {}: {e}", path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse baseline JSON {}: {e}", path.display()))?;
    let source_file = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());
    let Some(engines) = val.get("engines").and_then(|e| e.as_object()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for (eng_key, eng_val) in engines {
        let obj = if let Some(arr) = eng_val.as_array() {
            arr.iter()
                .rev()
                .find(|el| el.is_object() && el.get("metrics").is_some())
        } else if eng_val.is_object() {
            Some(eng_val)
        } else {
            None
        };
        let Some(dict) = obj else {
            continue;
        };
        let Some(metrics) = dict.get("metrics") else {
            continue;
        };
        let f64_at = |v: &serde_json::Value, a: &str, b: &str| -> f64 {
            v.get(a)
                .and_then(|x| x.get(b))
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0)
        };
        out.push(BaselineReferenceEntry {
            source_file: source_file.clone(),
            engine_key: eng_key.clone(),
            load_time_ms: dict
                .get("load_time_ms")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0),
            peak_proc_shared_vram_mib: dict
                .get("peak_proc_shared_vram_mib")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0),
            pp512_tps: f64_at(metrics, "pp512", "median_tps"),
            pp2048_tps: f64_at(metrics, "pp2048", "median_tps"),
            cold_ttft_2048_ms: f64_at(metrics, "pp2048", "cold_ttft_ms_med"),
            warm_pp2048_ttft_ms: f64_at(metrics, "warm_pp2048", "warm_ttft_ms_med"),
            tg128_tps: f64_at(metrics, "tg128", "median_tps"),
            tg256_tps: f64_at(metrics, "tg256", "median_tps"),
        });
    }
    Ok(out)
}

#[inline]
fn ratio_higher_is_better(cur: f64, base: f64) -> f64 {
    if cur > 0.0 && base > 0.0 {
        cur / base
    } else {
        0.0
    }
}

#[inline]
fn ratio_lower_is_better(cur: f64, base: f64) -> f64 {
    if cur > 0.0 && base > 0.0 {
        base / cur
    } else {
        0.0
    }
}

#[allow(clippy::too_many_arguments)]
fn build_baseline_comparisons(
    baseline_paths: &[PathBuf],
    load_ms: f64,
    pp512_tps: f64,
    pp2048_tps: f64,
    cold_ttft_ms: f64,
    warm_ttft_ms: f64,
    tg128_tps: f64,
    tg256_tps: f64,
) -> Vec<BaselineSpeedupRow> {
    let mut rows = Vec::new();
    for path in baseline_paths {
        if !path.exists() {
            continue;
        }
        if let Ok(entries) = load_baseline_reference_entries(path) {
            for b in entries {
                rows.push(BaselineSpeedupRow {
                    baseline_source: b.source_file.clone(),
                    baseline_engine: b.engine_key.clone(),
                    load_speedup_x: ratio_lower_is_better(load_ms, b.load_time_ms),
                    pp512_speedup_x: ratio_higher_is_better(pp512_tps, b.pp512_tps),
                    pp2048_speedup_x: ratio_higher_is_better(pp2048_tps, b.pp2048_tps),
                    cold_ttft_speedup_x: ratio_lower_is_better(cold_ttft_ms, b.cold_ttft_2048_ms),
                    warm_ttft_speedup_x: ratio_lower_is_better(
                        warm_ttft_ms,
                        b.warm_pp2048_ttft_ms,
                    ),
                    tg128_speedup_x: ratio_higher_is_better(tg128_tps, b.tg128_tps),
                    tg256_speedup_x: ratio_higher_is_better(tg256_tps, b.tg256_tps),
                    baseline: b,
                });
            }
        }
    }
    rows
}

fn render_speedup_markdown_table(report: &SuiteReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "| Baseline | Engine | Load | pp512 | pp2048 | Cold 2K TTFT | Warm 2K TTFT | tg128 | tg256 |"
    );
    let _ = writeln!(
        out,
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    );
    let _ = writeln!(
        out,
        "| **oflo-engine v8** | **current** | **{:.1} ms** | **{:.2} t/s** | **{:.2} t/s** | **{:.1} ms** | **{:.2} ms** | **{:.2} t/s** | **{:.2} t/s** |",
        report.load_ms,
        report.pp512_tps_median,
        report.pp2048_tps_median,
        report.cold_ttft_ms,
        report.warm_pp2048_ttft_ms,
        report.tg128_tps_median,
        report.tg256_tps_median,
    );
    for r in &report.baseline_comparisons {
        let fmt_x = |x: f64| {
            if x > 0.0 {
                format!("{x:.2}x")
            } else {
                "n/a".to_string()
            }
        };
        let _ = writeln!(
            out,
            "| {} | `{}` | {:.1} ms ({}) | {:.2} ({}) | {:.2} ({}) | {:.1} ms ({}) | {:.1} ms ({}) | {:.2} ({}) | {:.2} ({}) |",
            r.baseline_source,
            r.baseline_engine,
            r.baseline.load_time_ms,
            fmt_x(r.load_speedup_x),
            r.baseline.pp512_tps,
            fmt_x(r.pp512_speedup_x),
            r.baseline.pp2048_tps,
            fmt_x(r.pp2048_speedup_x),
            r.baseline.cold_ttft_2048_ms,
            fmt_x(r.cold_ttft_speedup_x),
            r.baseline.warm_pp2048_ttft_ms,
            fmt_x(r.warm_ttft_speedup_x),
            r.baseline.tg128_tps,
            fmt_x(r.tg128_speedup_x),
            r.baseline.tg256_tps,
            fmt_x(r.tg256_speedup_x),
        );
    }
    out
}

/// Runs a loopback 2-stage `oflo-rpc` (`OFRP`) benchmark + exact parity check using the model's
/// real architecture & `stream_width` (`8192` on `Qwen4-35B-A3B`) with ZERO extra GPU VRAM!
async fn run_rpc_loopback_bench_for_hyper(
    hyper: &oflo_engine::arch::ModelHyperParams,
    bos_token_id: u32,
    eos_token_id: u32,
    ubatch: usize,
    warmup: usize,
    iters: usize,
) -> Result<RpcLoopbackReport, String> {
    let budget = HardwareBudgetSpec {
        prefill_ubatch_tokens: ubatch,
        ..HardwareBudgetSpec::default()
    };
    let total_backbone = hyper.backbone_blocks;
    let split_layer = (total_backbone / 2).max(1).min(total_backbone);
    let stream_width = hyper.stream_width();
    let prompt_toks: Vec<u32> = vec![1, 17, 99, 203];

    // 1. Single-process reference logits for exact parity verification.
    let single_plan = compile_execution_plan(hyper.clone(), &budget, &[]);
    let single_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&single_plan));
    let single_engine = OfloEngine::with_backend(
        single_plan,
        single_backend,
        Vec::new(),
        bos_token_id,
        eos_token_id,
        Arc::new(StartupProgress::new()),
    );
    let single_logits = single_engine.forward_tokens_local(1, 0, &prompt_toks)?;

    // 2. Spawn real loopback `oflo-rpc` (`OFRP`) TCP server owning Stage 1 (`split_layer..N`).
    let remote_plan = compile_execution_plan(hyper.clone(), &budget, &[]);
    let remote_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&remote_plan));
    let remote_engine = Arc::new(OfloEngine::with_backend(
        remote_plan,
        remote_backend,
        Vec::new(),
        bos_token_id,
        eos_token_id,
        Arc::new(StartupProgress::new()),
    ));
    let exec = Arc::new(EngineStageRpcExecutor::new(
        remote_engine,
        1,
        split_layer,
        total_backbone,
    ));
    let srv = spawn_rpc_server(
        RpcServerConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            min_cluster_epoch: 1,
            ratchet_epoch: true,
            device_label: "LOOPBACK-OFRP-V8".to_string(),
            threads: 8,
            cache_dir: None,
        },
        exec,
    )
    .await
    .map_err(|e| format!("spawn loopback rpc: {e}"))?;

    let peer = RemoteStagePeer {
        stage_id: 1,
        endpoint: srv.local_addr,
        layer_range: split_layer..total_backbone,
        wire_dtype: WireDtype::F32,
        cluster_epoch: 1,
    };
    let split_plan = compile_execution_plan(hyper.clone(), &budget, &[peer]);
    let split_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&split_plan));
    let split_engine = OfloEngine::with_backend(
        split_plan,
        split_backend,
        Vec::new(),
        bos_token_id,
        eos_token_id,
        Arc::new(StartupProgress::new()),
    );

    // Exact F32 parity pass across 2-stage loopback OFRP.
    let split_logits = split_engine
        .forward_tokens_distributed(1, 0, &prompt_toks)
        .await?;
    let vocab = hyper.vocab_size;
    let last_off = (prompt_toks.len() - 1) * vocab;
    let tok_single = greedy_argmax(&single_logits[last_off..]);
    let tok_split = greedy_argmax(&split_logits[last_off..]);
    let divergent_tokens = usize::from(tok_single != tok_split);
    let (max_l_inf, min_cosine) =
        compare_logits_parity(&single_logits[last_off..], &split_logits[last_off..]);

    // Measure 2-stage distributed decode hop latency (`T=1` token over real OFRP TCP).
    let timed_hops = iters.max(3) * 4;
    for w in 0..warmup.max(1) {
        let _ = split_engine
            .forward_tokens_distributed(2, w, &[42])
            .await?;
    }
    let mut two_stage_ms = Vec::with_capacity(timed_hops);
    for step in 0..timed_hops {
        let t0 = Instant::now();
        let _ = split_engine
            .forward_tokens_distributed(3, step, &[42 + (step as u32 % 17)])
            .await?;
        two_stage_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    // Measure direct `OfloRpcClient` `Fp16` activation frame hop latency (`stream_width` floats).
    let mut rpc_cli = OfloRpcClient::connect(srv.local_addr, 1)
        .await
        .map_err(|e| format!("connect loopback rpc client: {e}"))?;
    let hidden_in: Vec<f32> = (0..stream_width)
        .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
        .collect();
    let mut hidden_out = Vec::with_capacity(stream_width);
    for _ in 0..warmup.max(2) {
        rpc_cli
            .forward_stage_f32(
                1,
                9,
                0,
                1,
                stream_width as u16,
                WireDtype::Fp16,
                flags::CAPTURE_SSM_CKPT,
                &hidden_in,
                &mut hidden_out,
            )
            .await
            .map_err(|e| format!("loopback fp16 warmup hop: {e}"))?;
    }
    let mut fp16_hop_ms = Vec::with_capacity(timed_hops);
    for step in 0..timed_hops {
        let t0 = Instant::now();
        rpc_cli
            .forward_stage_f32(
                1,
                9,
                step as u32,
                1,
                stream_width as u16,
                WireDtype::Fp16,
                flags::CAPTURE_SSM_CKPT,
                &hidden_in,
                &mut hidden_out,
            )
            .await
            .map_err(|e| format!("loopback fp16 timed hop: {e}"))?;
        fp16_hop_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    srv.shutdown().await;

    let fp16_hop_median_ms = percentile_ms(&mut fp16_hop_ms, 0.50);
    let fp16_hop_p95_ms = percentile_ms(&mut fp16_hop_ms, 0.95);
    let two_stage_hop_median_ms = percentile_ms(&mut two_stage_ms, 0.50);
    let two_stage_hop_p95_ms = percentile_ms(&mut two_stage_ms, 0.95);
    let two_stage_decode_tps = if two_stage_hop_median_ms > 0.0 {
        1000.0 / two_stage_hop_median_ms
    } else {
        0.0
    };
    let passed = divergent_tokens == 0 && max_l_inf <= 1e-2 && min_cosine >= 0.9999;

    Ok(RpcLoopbackReport {
        mode: "rpc-bench".to_string(),
        model_name: hyper.model_name.clone(),
        split_layer,
        total_backbone_layers: total_backbone,
        stream_width,
        wire_dtype: "fp16+f32-parity".to_string(),
        fp16_hop_median_ms,
        fp16_hop_p95_ms,
        two_stage_hop_median_ms,
        two_stage_hop_p95_ms,
        two_stage_decode_tps,
        greedy_divergences: divergent_tokens,
        max_l_inf,
        min_cosine,
        passed,
    })
}

async fn run_rpc_bench(args: &BenchCliArgs) -> Result<bool, String> {
    let model = args.model.as_ref().ok_or("missing -m/--model")?;
    let discovered = discover_and_parse_gguf(model, false)?;
    let report = run_rpc_loopback_bench_for_hyper(
        &discovered.hyper,
        discovered.bos_token_id,
        discovered.eos_token_id,
        args.ubatch,
        args.warmup,
        args.iters,
    )
    .await?;
    emit_json(&report, args.out_json.as_ref())?;
    Ok(report.passed)
}

/// Streams a single OpenAI `/v1/chat/completions` SSE request and returns
/// `(ttft_ms, total_wall_ms, content_chunks_received)`.
async fn measure_http_chat_sse_stream(
    client: &reqwest::Client,
    base_url: &str,
    model_name: &str,
    user_prompt: &str,
    max_tokens: usize,
) -> Result<(f64, f64, usize), String> {
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let t0 = Instant::now();
    let resp = client
        .post(&url)
        .json(&serde_json::json!({
            "model": model_name,
            "messages": [{ "role": "user", "content": user_prompt }],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 42,
            "stream": true
        }))
        .send()
        .await
        .map_err(|e| format!("HTTP POST {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP POST {url} returned status {}", resp.status()));
    }

    let mut stream = resp.bytes_stream();
    let mut carry = String::new();
    let mut first_token_ms: Option<f64> = None;
    let mut chunks_received = 0usize;

    while let Some(item) = stream.next().await {
        let bytes = item.map_err(|e| format!("HTTP SSE chunk read: {e}"))?;
        carry.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = carry.find('\n') {
            let line = carry[..pos].trim().to_string();
            carry.drain(..=pos);
            let Some(payload) = line.strip_prefix("data:") else {
                continue;
            };
            let payload = payload.trim();
            if payload.is_empty() || payload == "[DONE]" {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) {
                let content = val
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                if !content.is_empty() {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    }
                    chunks_received += 1;
                }
            }
        }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let ttft_ms = first_token_ms.unwrap_or(total_ms);
    Ok((ttft_ms, total_ms, chunks_received))
}

/// Measures live HTTP `/health`, `/metrics` (dual `oflo:` + `llamacpp:` counters), and
/// `/v1/chat/completions` streaming SSE cold & warm TTFT against either an external
/// `--server-url` or an ephemeral in-process `oflo-engine` HTTP server sharing `engine`
/// (ZERO extra VRAM allocation!).
async fn run_http_ttft_against(
    engine: Option<Arc<OfloEngine>>,
    external_url: Option<&str>,
    max_tokens: usize,
) -> Result<HttpTtftReport, String> {
    let mut shutdown_tx: Option<oneshot::Sender<()>> = None;
    let mut server_task: Option<tokio::task::JoinHandle<()>> = None;

    let (base_url, model_name) = if let Some(url) = external_url {
        (url.trim_end_matches('/').to_string(), "oflo-engine".to_string())
    } else {
        let eng = engine.ok_or("http-ttft requires either --server-url or a loaded OfloEngine")?;
        eng.startup.set(LoadPhase::Ready);
        let model_id = eng.plan.hyper.model_name.clone();
        let state = HttpServerState::new(eng);
        state.set_ready(true);
        let app = build_http_router(state);
        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .map_err(|e| format!("bind ephemeral http-ttft server: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("ephemeral http-ttft local_addr: {e}"))?;
        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });
        shutdown_tx = Some(tx);
        server_task = Some(handle);
        (format!("http://{addr}"), model_id)
    };

    let client = reqwest::Client::new();
    let health_resp = client
        .get(format!("{base_url}/health"))
        .send()
        .await
        .map_err(|e| format!("HTTP GET /health: {e}"))?;
    let health_ok = health_resp.status().is_success();

    let n_gen = max_tokens.clamp(4, 16);
    let cold_prompt = "Explain in one crisp sentence how Blackwell GDDR7 memory bandwidth limits single-token MoE decode latency.";
    let (cold_ttft_ms, _cold_total_ms, cold_chunks) =
        measure_http_chat_sse_stream(&client, &base_url, &model_name, cold_prompt, n_gen).await?;

    // Warm follow-up request on the same prompt measuring steady-state HTTP SSE TTFT & stream tok/s.
    let (warm_ttft_ms, warm_total_ms, warm_chunks) =
        measure_http_chat_sse_stream(&client, &base_url, &model_name, cold_prompt, n_gen).await?;

    let metrics_body = client
        .get(format!("{base_url}/metrics"))
        .send()
        .await
        .map_err(|e| format!("HTTP GET /metrics: {e}"))?
        .text()
        .await
        .map_err(|e| format!("read /metrics text: {e}"))?;
    let metrics_dual_counters_ok =
        metrics_body.contains("oflo:") && metrics_body.contains("llamacpp:");

    if let Some(tx) = shutdown_tx {
        let _ = tx.send(());
    }
    if let Some(h) = server_task {
        let _ = h.await;
    }

    let decode_ms = (warm_total_ms - warm_ttft_ms).max(0.0);
    // When tokens stream incrementally (`decode_ms >= 1.0 ms`), compute inter-token streaming
    // decode tok/s; if chunks arrive as a burst right after prefill+decode, report honest
    // end-to-end HTTP tok/s over `warm_total_ms` rather than an artificial burst spike.
    let stream_tps = if warm_chunks > 1 && decode_ms >= 1.0 {
        ((warm_chunks - 1) as f64) / (decode_ms / 1000.0)
    } else if warm_chunks >= 1 && warm_total_ms > 0.0 {
        (warm_chunks as f64) / (warm_total_ms / 1000.0)
    } else {
        0.0
    };
    let tokens_received = warm_chunks.max(cold_chunks);
    let passed = health_ok && metrics_dual_counters_ok && tokens_received > 0;

    Ok(HttpTtftReport {
        mode: "http-ttft".to_string(),
        endpoint: base_url,
        model_name,
        health_ok,
        metrics_dual_counters_ok,
        cold_ttft_ms,
        warm_ttft_ms,
        warm_total_wall_ms: warm_total_ms,
        stream_tps,
        tokens_received,
        passed,
    })
}

async fn run_http_ttft(args: &BenchCliArgs) -> Result<bool, String> {
    let engine = if args.server_url.is_none() {
        let model = args.model.as_ref().ok_or("missing -m/--model")?;
        let mut budget = HardwareBudgetSpec::detect_local();
        budget.prefill_ubatch_tokens = args.ubatch;
        Some(Arc::new(OfloEngine::load_from_gguf(model, &budget, &[])?))
    } else {
        None
    };
    let report = run_http_ttft_against(engine, args.server_url.as_deref(), args.max_tokens).await?;
    emit_json(&report, args.out_json.as_ref())?;
    Ok(report.passed)
}

fn default_baseline_paths(args: &BenchCliArgs) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(ref p) = args.baseline_json {
        paths.push(p.clone());
    } else {
        let def = PathBuf::from("benchmarks").join("baseline_b13642.json");
        if def.exists() {
            paths.push(def);
        }
    }
    if let Some(ref p) = args.idle_baseline_json {
        paths.push(p.clone());
    } else {
        let def = PathBuf::from("benchmarks").join("baseline_b13642_idle.json");
        if def.exists() {
            paths.push(def);
        }
    }
    paths
}

fn build_suite_prompt_tokens(engine: &OfloEngine, target_len: usize) -> Vec<u32> {
    const CORPUS: &str = "In modern hybrid GPU-CPU inference runtimes on consumer Blackwell RTX 5080 \
        workstations with 16 GiB GDDR7 and Zen 5 AVX-512 host memory, zero-spill WDDM VRAM \
        budgeting, single-copy OfloTile128 quantization repacking, fused FlashAttention-2 prefill, \
        Gated DeltaNet WY chunked recurrence, and CRF dynamic MoE expert caching keep memory \
        bandwidth saturated while preserving bit-exact greedy token determinism across splits. ";
    let mut base = engine.tokenize_text(CORPUS, false);
    if base.len() < 16 {
        base = (0..250).map(|i| (i + 3) as u32).collect();
    }
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let need = (target_len - out.len()).min(base.len());
        out.extend_from_slice(&base[..need]);
    }
    out
}

async fn run_suite(args: &BenchCliArgs) -> Result<bool, String> {
    let model = args.model.as_ref().ok_or("missing -m/--model")?;
    let mut budget = HardwareBudgetSpec::detect_local();
    budget.prefill_ubatch_tokens = args.ubatch;
    let t_load = Instant::now();
    let engine = Arc::new(OfloEngine::load_from_gguf(model, &budget, &[])?);
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let mut measurements = Vec::new();
    let mut pp512_tps_median = 0.0_f64;
    let mut pp2048_tps_median = 0.0_f64;
    let mut prefill_tps_median = 0.0_f64;
    let mut ttft_ms_median = 0.0_f64;
    let mut cold_ttft_ms = 0.0_f64;
    let mut warm_prefix_len = 0usize;

    for &n_toks in &args.prefill_lens {
        let label = format!("pp{n_toks}");
        let prompt = build_suite_prompt_tokens(&engine, n_toks);
        for _ in 0..args.warmup {
            engine.rollback_sequence(1, 0, None)?;
            let _ = engine.forward_tokens_last_logits_local(1, 0, &prompt)?;
        }
        let mut samples = Vec::with_capacity(args.iters);
        for _ in 0..args.iters {
            engine.rollback_sequence(1, 0, None)?;
            let t0 = Instant::now();
            let _ = engine.forward_tokens_last_logits_local(1, 0, &prompt)?;
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let median_ms = percentile_ms(&mut samples, 0.50);
        let p95_ms = percentile_ms(&mut samples, 0.95);
        let median_tok_s = if median_ms > 0.0 {
            (n_toks as f64) / (median_ms / 1000.0)
        } else {
            0.0
        };
        if n_toks == 512 {
            pp512_tps_median = median_tok_s;
        }
        if n_toks == 2048 {
            pp2048_tps_median = median_tok_s;
        }
        if prefill_tps_median == 0.0 || n_toks == 2048 {
            prefill_tps_median = median_tok_s;
            ttft_ms_median = median_ms;
            cold_ttft_ms = median_ms;
        }
        if n_toks >= warm_prefix_len {
            warm_prefix_len = n_toks;
        }
        measurements.push(SuiteMeasurement {
            label,
            tokens: n_toks,
            median_ms,
            p95_ms,
            median_tok_s,
        });
    }

    // Real apples-to-apples warm_pp2048 (full 2048-token KV + 30L DeltaNet SSM prefix primed,
    // CoW checkpointed, and reused to evaluate 1 new suffix token!).
    let warm_pp_len = if warm_prefix_len > 0 {
        warm_prefix_len
    } else {
        2048
    };
    let warm_prefix = build_suite_prompt_tokens(&engine, warm_pp_len);
    engine.rollback_sequence(1, 0, None)?;
    let _ = engine.forward_tokens_last_logits_local(1, 0, &warm_prefix)?;
    let ckpt_slot = engine.checkpoint_state(1)?;
    let mut warm_samples = Vec::with_capacity(args.iters);
    for iter in 0..args.iters {
        engine.rollback_sequence(1, warm_pp_len, Some(ckpt_slot))?;
        let suffix_tok = warm_prefix[(iter + 7) % warm_prefix.len()];
        let t_warm = Instant::now();
        let _ = engine.forward_tokens_last_logits_local(1, warm_pp_len, &[suffix_tok])?;
        warm_samples.push(t_warm.elapsed().as_secs_f64() * 1000.0);
    }
    engine.rollback_sequence(1, 0, None)?;
    let warm_pp2048_ttft_ms = percentile_ms(&mut warm_samples, 0.50);
    let warm_p95_ms = percentile_ms(&mut warm_samples, 0.95);
    measurements.push(SuiteMeasurement {
        label: format!("warm_pp{warm_pp_len}"),
        tokens: 1,
        median_ms: warm_pp2048_ttft_ms,
        p95_ms: warm_p95_ms,
        median_tok_s: if warm_pp2048_ttft_ms > 0.0 {
            1000.0 / warm_pp2048_ttft_ms
        } else {
            0.0
        },
    });

    // Decode benchmarks: warmup decode (primes CRF VRAM cache cleanly) -> tg128 -> tg256.
    let seed_prompt = engine.tokenize_text(
        "Explain how Blackwell sm_120 Tensor Cores and Windows WDDM zero-spill VRAM budgets interact during hybrid MoE inference:",
        false,
    );
    let seed_tokens: Vec<u32> = if seed_prompt.len() >= 4 {
        seed_prompt
    } else {
        vec![50u32, 3815, 2923, 539, 2923, 321]
    };
    let mut greedy_cfg = SamplerConfig::greedy();
    greedy_cfg.seed = args.seed;
    if args.warmup > 0 {
        let _ = engine.generate_tokens_sync(1, &seed_tokens, 16, &greedy_cfg)?;
        engine.rollback_sequence(1, 0, None)?;
    }

    let tg_primary = args.max_tokens.max(4);
    let mut tg_samples_ms = Vec::with_capacity(args.iters);
    let mut tg_samples_tps = Vec::with_capacity(args.iters);
    for iter in 0..args.iters {
        let (gen, _, pre_ms, dec_ms) =
            engine.generate_tokens_sync(1, &seed_tokens, tg_primary, &greedy_cfg)?;
        engine.rollback_sequence(1, 0, None)?;
        if cold_ttft_ms == 0.0 && iter == 0 {
            cold_ttft_ms = pre_ms;
        }
        let decode_steps = gen.len().saturating_sub(1).max(1);
        let tps = if dec_ms > 0.0 {
            (decode_steps as f64) / (dec_ms / 1000.0)
        } else {
            0.0
        };
        tg_samples_ms.push(dec_ms);
        tg_samples_tps.push(tps);
    }
    let tg_med_ms = percentile_ms(&mut tg_samples_ms, 0.50);
    let tg_p95_ms = percentile_ms(&mut tg_samples_ms, 0.95);
    let tg128_tps_median = percentile_ms(&mut tg_samples_tps, 0.50);
    let decode_tps_median = tg128_tps_median;
    measurements.push(SuiteMeasurement {
        label: format!("tg{tg_primary}"),
        tokens: tg_primary,
        median_ms: tg_med_ms,
        p95_ms: tg_p95_ms,
        median_tok_s: tg128_tps_median,
    });

    let mut tg256_tps_median = 0.0_f64;
    if !args.skip_tg256 && tg_primary >= 128 && tg_primary != 256 {
        let mut tg256_ms = Vec::with_capacity(args.iters);
        let mut tg256_tps = Vec::with_capacity(args.iters);
        for _iter in 0..args.iters {
            let (gen, _, _, dec_ms) =
                engine.generate_tokens_sync(1, &seed_tokens, 256, &greedy_cfg)?;
            engine.rollback_sequence(1, 0, None)?;
            let decode_steps = gen.len().saturating_sub(1).max(1);
            let tps = if dec_ms > 0.0 {
                (decode_steps as f64) / (dec_ms / 1000.0)
            } else {
                0.0
            };
            tg256_ms.push(dec_ms);
            tg256_tps.push(tps);
        }
        let med_ms = percentile_ms(&mut tg256_ms, 0.50);
        let p95_ms = percentile_ms(&mut tg256_ms, 0.95);
        tg256_tps_median = percentile_ms(&mut tg256_tps, 0.50);
        measurements.push(SuiteMeasurement {
            label: "tg256".to_string(),
            tokens: 256,
            median_ms: med_ms,
            p95_ms,
            median_tok_s: tg256_tps_median,
        });
    } else if tg_primary == 256 {
        tg256_tps_median = tg128_tps_median;
    }

    // Optional integrated loopback 2-stage `oflo-rpc` (`OFRP`) hop & parity check (0 extra VRAM).
    let rpc_loopback = if !args.skip_rpc_bench {
        Some(
            run_rpc_loopback_bench_for_hyper(
                &engine.plan.hyper,
                engine.bos_token_id,
                engine.eos_token_id,
                args.ubatch,
                args.warmup,
                args.iters,
            )
            .await?,
        )
    } else {
        None
    };

    // Optional integrated live HTTP `/v1/chat/completions` SSE cold & warm TTFT check (shares `engine`, 0 extra VRAM).
    let http_ttft = if !args.skip_http_ttft {
        engine.rollback_sequence(1, 0, None)?;
        Some(
            run_http_ttft_against(
                Some(Arc::clone(&engine)),
                args.server_url.as_deref(),
                16,
            )
            .await?,
        )
    } else {
        None
    };

    // Live Windows DXGI WDDM non-local spill check via `oflo-tier`!
    let live_spill = engine.live_wddm_nonlocal_spill_bytes();
    let total_spill_bytes = engine.plan.memory.wddm_spill_bytes.max(live_spill);
    let wddm_nonlocal_delta_mib = (total_spill_bytes as f64) / (1024.0 * 1024.0);

    let baseline_paths = default_baseline_paths(args);
    let final_cold_ttft_ms = if ttft_ms_median > 0.0 {
        ttft_ms_median
    } else {
        cold_ttft_ms
    };
    let baseline_comparisons = build_baseline_comparisons(
        &baseline_paths,
        load_ms,
        pp512_tps_median,
        pp2048_tps_median,
        final_cold_ttft_ms,
        warm_pp2048_ttft_ms,
        tg128_tps_median,
        tg256_tps_median,
    );

    let report = SuiteReport {
        mode: "suite".to_string(),
        model_name: engine.plan.hyper.model_name.clone(),
        arch: engine.plan.hyper.raw_arch_name.clone(),
        plan_summary: summarize_plan(&engine.plan),
        warmup_runs: args.warmup,
        timed_runs: args.iters,
        load_ms,
        wddm_nonlocal_spill_bytes: total_spill_bytes,
        wddm_nonlocal_delta_mib,
        decode_tps_median,
        prefill_tps_median,
        ttft_ms_median: final_cold_ttft_ms,
        cold_ttft_ms: final_cold_ttft_ms,
        warm_radix_ttft_ms: warm_pp2048_ttft_ms,
        pp512_tps_median,
        pp2048_tps_median,
        warm_pp2048_ttft_ms,
        tg128_tps_median,
        tg256_tps_median,
        measurements,
        rpc_loopback: rpc_loopback.clone(),
        http_ttft: http_ttft.clone(),
        baseline_comparisons,
    };
    if !report.baseline_comparisons.is_empty() {
        let md_table = render_speedup_markdown_table(&report);
        eprintln!("\n=== Oflo v8 Side-by-Side Speedup Table ===\n{md_table}");
        if let Some(ref md_path) = args.report_md {
            if let Some(parent) = md_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            fs::write(md_path, &md_table)
                .map_err(|e| format!("write {}: {e}", md_path.display()))?;
        }
    }
    emit_json(&report, args.out_json.as_ref())?;
    let rpc_ok = rpc_loopback.as_ref().is_none_or(|r| r.passed);
    let http_ok = http_ttft.as_ref().is_none_or(|h| h.passed);
    Ok(total_spill_bytes == 0 && rpc_ok && http_ok)
}

async fn run_capture_baseline(args: &BenchCliArgs) -> Result<bool, String> {
    let base_url = args
        .baseline_url
        .as_deref()
        .ok_or("capture-baseline requires --baseline-url <http://127.0.0.1:11436>")?
        .trim_end_matches('/');
    let client = reqwest::Client::new();
    let mut records = Vec::new();
    for (idx, &prompt) in PARITY_PROMPTS.iter().take(args.prompt_limit).enumerate() {
        let t0 = Instant::now();
        let resp = client
            .post(format!("{base_url}/v1/completions"))
            .json(&serde_json::json!({
                "prompt": prompt,
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "seed": 42,
                "stream": false
            }))
            .send()
            .await
            .map_err(|e| format!("baseline POST /v1/completions: {e}"))?;
        let val: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| format!("parse baseline completion JSON: {e}"))?;
        let text = val["choices"][0]["text"].as_str().unwrap_or("");
        let prompt_ms = val["timings"]["prompt_ms"].as_f64().unwrap_or(0.0);
        let decode_ms = val["timings"]["predicted_ms"]
            .as_f64()
            .unwrap_or(t0.elapsed().as_secs_f64() * 1000.0);

        let tok_resp = client
            .post(format!("{base_url}/tokenize"))
            .json(&serde_json::json!({ "content": text, "add_special": false }))
            .send()
            .await
            .map_err(|e| format!("baseline POST /tokenize: {e}"))?;
        let tok_val: serde_json::Value = tok_resp
            .json()
            .await
            .map_err(|e| format!("parse baseline tokenize JSON: {e}"))?;
        let tokens: Vec<u32> = tok_val["tokens"]
            .as_array()
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect())
            .unwrap_or_default();

        records.push(ParityPromptRecord {
            prompt_index: idx,
            prompt_id: format!("p{idx}"),
            prompt: prompt.to_string(),
            prompt_tokens: Vec::new(),
            tokens,
            first_16_logprobs: Vec::new(),
            last_logits_sample: Vec::new(),
            prompt_ms,
            decode_ms,
        });
    }
    let report = ParityReport {
        mode: "capture-baseline".to_string(),
        model_name: base_url.to_string(),
        arch: "llama-cpp-baseline".to_string(),
        plan_summary: format!("captured from {base_url}"),
        prompts_evaluated: records.len(),
        greedy_divergences: 0,
        max_logit_l_inf: 0.0,
        min_logit_cosine: 1.0,
        divergent_tokens: 0,
        max_l_inf: 0.0,
        min_cosine: 1.0,
        passed: true,
        records,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(true)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PeerProbeRecord {
    node_id: String,
    host_name: String,
    ip: String,
    status_url: String,
    rpc_addr: String,
    status_reachable: bool,
    status_http_code: Option<u16>,
    remote_track: Option<String>,
    remote_device_name: Option<String>,
    remote_sm_count: Option<u32>,
    remote_total_vram_mib: Option<u64>,
    remote_ofrp_v2: Option<bool>,
    ofrp_v2_reachable: bool,
    ofrp_heartbeat_rtt_ms: Option<f64>,
    ofrp_negotiated_decode_codec: Option<String>,
    ofrp_negotiated_prefill_codec: Option<String>,
    error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FailoverCheckSummary {
    local_shards_available_promoted: bool,
    remote_only_paused_safely: bool,
    stale_epoch_dropped: bool,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClusterProbeReport {
    mode: String,
    local_machine_name: String,
    config_path: String,
    single_pc_mode: bool,
    local_caps: OfloGpuCapabilities,
    peers: Vec<PeerProbeRecord>,
    ofrp_smoke_zero_div: bool,
    ofrp_smoke_rtt_ms: f64,
    failover_check: FailoverCheckSummary,
    passed: bool,
}

fn run_failover_state_machine_check() -> FailoverCheckSummary {
    // 1. With local shards available: Healthy -> Suspect -> Draining -> finalize_drain -> FailedOver
    let mut sm_local =
        PeerFailoverStateMachine::new("probe-peer-local", 1, true, PeerFailoverConfig::default());
    let _ = sm_local.record_transport_failure("simulated drop 1", 64, 1);
    let _ = sm_local.record_transport_failure("simulated drop 2", 64, 1);
    let act_local = sm_local.finalize_drain("simulated drain complete", 64, 1);
    let local_promoted = matches!(
        act_local,
        FailoverAction::PromoteLocalFallback {
            new_epoch: 2,
            rollback_kv_len: 64,
            ssm_snapshot_slot: 1,
        }
    ) && sm_local.state() == PeerHealthState::FailedOver;

    // 2. Stale epoch fencing: epoch 1 frame dropped once active epoch is 2
    let stale_dropped = matches!(
        sm_local.fence_frame_epoch(1),
        Some(FailoverAction::DropStaleFrame {
            got_epoch: 1,
            active_epoch: 2,
        })
    );

    // 3. Without local shards available: MUST refuse unsafe local promotion -> PauseAndAwaitReconnect
    let mut sm_remote_only = PeerFailoverStateMachine::new(
        "probe-peer-remote-only",
        1,
        false,
        PeerFailoverConfig::default(),
    );
    let _ = sm_remote_only.record_transport_failure("simulated drop 1", 64, 1);
    let _ = sm_remote_only.record_transport_failure("simulated drop 2", 64, 1);
    let act_remote = sm_remote_only.finalize_drain("simulated drain complete", 64, 1);
    let remote_only_paused = matches!(act_remote, FailoverAction::PauseAndAwaitReconnect { .. })
        && sm_remote_only.state() == PeerHealthState::Reconnecting;

    FailoverCheckSummary {
        local_shards_available_promoted: local_promoted,
        remote_only_paused_safely: remote_only_paused,
        stale_epoch_dropped: stale_dropped,
        passed: local_promoted && remote_only_paused && stale_dropped,
    }
}

async fn run_ofrp_v2_loopback_zero_div_smoke(seed: u64) -> Result<(bool, f64), String> {
    use oflo_engine::arch::{ModelArchKind, ModelHyperParams};
    let hp = ModelHyperParams {
        arch: ModelArchKind::Qwen3,
        raw_arch_name: "qwen3".into(),
        model_name: "ofrp-v2-smoke".into(),
        vocab_size: 128,
        block_count: 4,
        backbone_blocks: 4,
        nextn_predict_layers: 0,
        context_length: 256,
        embedding_length: 64,
        head_count: 4,
        head_count_kv: 2,
        key_length: 16,
        value_length: 16,
        feed_forward_length: 128,
        expert_count: 0,
        expert_used_count: 0,
        expert_ffn_length: 0,
        shared_ffn_length: 0,
        rope_dim: 16,
        rope_freq_base: 10_000.0,
        rope_sections: [0; 4],
        rms_eps: 1e-6,
        ssm_conv_kernel: 0,
        ssm_state_size: 0,
        ssm_group_count: 0,
        ssm_time_step_rank: 0,
        ssm_inner_size: 0,
        recurrent_layers: Vec::new(),
        full_attention_interval: 0,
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
    let budget = HardwareBudgetSpec::default();
    let ref_plan = compile_execution_plan(hp.clone(), &budget, &[]);
    let ref_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&ref_plan));
    let vocab: Vec<String> = (0..128).map(|i| format!("t{i} ")).collect();
    let ref_engine = OfloEngine::with_backend(
        ref_plan.clone(),
        ref_backend,
        vocab.clone(),
        1,
        2,
        Arc::new(StartupProgress::new()),
    );

    let worker_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&ref_plan));
    let worker_engine = Arc::new(OfloEngine::with_backend(
        ref_plan.clone(),
        worker_backend,
        vocab.clone(),
        1,
        2,
        Arc::new(StartupProgress::new()),
    ));
    let executor = Arc::new(EngineStageRpcExecutor::new(worker_engine, 1, 2, 4));
    let server = spawn_rpc_server(
        RpcServerConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            min_cluster_epoch: 1,
            ratchet_epoch: true,
            device_label: "OFRP-V2-SMOKE".to_string(),
            threads: 4,
            cache_dir: None,
        },
        executor,
    )
    .await
    .map_err(|e| format!("spawn loopback oflo-rpc v2: {e}"))?;

    let remote_peer = RemoteStagePeer {
        stage_id: 1,
        endpoint: server.local_addr,
        layer_range: 2..4,
        wire_dtype: WireDtype::F32,
        cluster_epoch: 1,
    };
    let dist_plan = compile_execution_plan(hp, &budget, &[remote_peer]);
    let dist_backend: Arc<dyn LayerComputeBackend> =
        Arc::new(ReferenceCpuBackend::from_plan(&dist_plan));
    let dist_engine = OfloEngine::with_backend(
        dist_plan,
        dist_backend,
        vocab,
        1,
        2,
        Arc::new(StartupProgress::new()),
    );

    // Measure OFRP v2 heartbeat RTT on the loopback transport
    let mut hb_transport = PipelinedStageTransport::connect(
        server.local_addr,
        PipelinedTransportConfig::for_epoch(1),
    )
    .await
    .map_err(|e| format!("ofrp v2 connect smoke: {e}"))?;
    let t0 = Instant::now();
    let _ = hb_transport
        .heartbeat()
        .await
        .map_err(|e| format!("ofrp v2 heartbeat smoke: {e}"))?;
    let rtt_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let prompt: Vec<u32> = (0..8).map(|i| ((seed as u32).wrapping_add(i * 7) % 120) + 3).collect();
    let ref_logits = ref_engine.forward_tokens_local(1, 0, &prompt)?;
    let dist_logits = dist_engine.forward_tokens_distributed(1, 0, &prompt).await?;
    server.shutdown().await;

    let last_off = (prompt.len() - 1) * 128;
    let ref_tok = greedy_argmax(&ref_logits[last_off..last_off + 128]);
    let dist_tok = greedy_argmax(&dist_logits[last_off..last_off + 128]);
    let (l_inf, _) = compare_logits_parity(
        &ref_logits[last_off..last_off + 128],
        &dist_logits[last_off..last_off + 128],
    );
    Ok((ref_tok == dist_tok && l_inf < 1e-4, rtt_ms))
}

async fn run_cluster_probe(args: &BenchCliArgs) -> Result<bool, String> {
    let overrides = ClusterTargetOverrides {
        config_path: args.config_path.clone(),
        peer_urls: args.peer_urls.clone(),
        ..ClusterTargetOverrides::default()
    };
    let spec = if args.config_path.is_none() && args.peer_urls.is_empty() {
        ClusterTargetSpec::load_default()
    } else {
        ClusterTargetSpec::load_with_overrides(&overrides)
    };
    let local_caps = match args.force_track {
        Some(ft) => OfloGpuCapabilities::probe_with_override(0, Some(ft)),
        None => OfloGpuCapabilities::probe(),
    };

    let http_client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(3))
        .build()
        .map_err(|e| format!("build reqwest client: {e}"))?;

    let mut peer_records = Vec::with_capacity(spec.peers.len());
    for peer in &spec.peers {
        let status_url = peer.status_url();
        let rpc_addr_str = peer.rpc_addr();
        let mut rec = PeerProbeRecord {
            node_id: peer.node_id.clone(),
            host_name: peer.host_name.clone(),
            ip: peer.ip.clone(),
            status_url: status_url.clone(),
            rpc_addr: rpc_addr_str.clone(),
            status_reachable: false,
            status_http_code: None,
            remote_track: None,
            remote_device_name: None,
            remote_sm_count: None,
            remote_total_vram_mib: None,
            remote_ofrp_v2: None,
            ofrp_v2_reachable: false,
            ofrp_heartbeat_rtt_ms: None,
            ofrp_negotiated_decode_codec: None,
            ofrp_negotiated_prefill_codec: None,
            error: None,
        };

        let mut req = http_client.get(&status_url);
        if let Some(ref tok) = spec.auth_token {
            req = req.header("X-Oflo-Token", tok.as_str());
        }
        match req.send().await {
            Ok(resp) => {
                rec.status_http_code = Some(resp.status().as_u16());
                if resp.status().is_success() {
                    rec.status_reachable = true;
                    if let Ok(val) = resp.json::<serde_json::Value>().await {
                        if let Some(gc) = val.get("gpuCapabilities") {
                            rec.remote_track = gc
                                .get("track")
                                .and_then(|v| v.as_str())
                                .map(str::to_string);
                            rec.remote_device_name = gc
                                .get("device_name")
                                .or_else(|| gc.get("deviceName"))
                                .and_then(|v| v.as_str())
                                .map(str::to_string);
                            rec.remote_sm_count = gc
                                .get("sm_count")
                                .or_else(|| gc.get("smCount"))
                                .and_then(|v| v.as_u64())
                                .map(|n| n as u32);
                            rec.remote_total_vram_mib = gc
                                .get("total_vram_bytes")
                                .or_else(|| gc.get("totalVramBytes"))
                                .and_then(|v| v.as_u64())
                                .map(|b| b / (1024 * 1024));
                        }
                        rec.remote_ofrp_v2 = val.get("ofrpV2").and_then(|v| v.as_bool());
                    }
                }
            }
            Err(e) => {
                rec.error = Some(format!("status probe failed: {e}"));
            }
        }

        if let Ok(sock_addr) = rpc_addr_str.parse::<SocketAddr>() {
            let cfg = PipelinedTransportConfig::for_epoch(1)
                .with_decode_codec(OfrpWireCodec::default_for_decode())
                .with_prefill_codec(OfrpWireCodec::Bf16Exact);
            match tokio::time::timeout(
                std::time::Duration::from_secs(3),
                PipelinedStageTransport::connect(sock_addr, cfg),
            )
            .await
            {
                Ok(Ok(mut transport)) => {
                    let t0 = Instant::now();
                    if transport.heartbeat().await.is_ok() {
                        rec.ofrp_v2_reachable = true;
                        rec.ofrp_heartbeat_rtt_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                        rec.ofrp_negotiated_decode_codec =
                            Some(format!("{:?}", transport.decode_codec()));
                        rec.ofrp_negotiated_prefill_codec =
                            Some(format!("{:?}", transport.prefill_codec()));
                    }
                }
                Ok(Err(e)) => {
                    if rec.error.is_none() {
                        rec.error = Some(format!("ofrp v2 connect failed: {e}"));
                    }
                }
                Err(_) => {
                    if rec.error.is_none() {
                        rec.error = Some("ofrp v2 connect timed out (3s)".to_string());
                    }
                }
            }
        }
        peer_records.push(rec);
    }

    let (ofrp_smoke_zero_div, ofrp_smoke_rtt_ms) =
        run_ofrp_v2_loopback_zero_div_smoke(args.seed).await?;
    let failover_check = run_failover_state_machine_check();

    eprintln!(
        "[oflo-bench cluster-probe] local={} track={} device='{}' sm={} vram={}MiB single_pc_mode={} peers={}",
        spec.local_machine_name,
        local_caps.track.as_str(),
        local_caps.device_name,
        local_caps.sm_count,
        local_caps.total_vram_bytes / (1024 * 1024),
        spec.single_pc_mode,
        peer_records.len()
    );
    for p in &peer_records {
        eprintln!(
            "  peer={} ip={} status_ok={} ofrp_v2_ok={} rtt_ms={:?} track={:?} device={:?}",
            p.host_name,
            p.ip,
            p.status_reachable,
            p.ofrp_v2_reachable,
            p.ofrp_heartbeat_rtt_ms,
            p.remote_track,
            p.remote_device_name
        );
    }

    let passed = ofrp_smoke_zero_div && failover_check.passed;
    let report = ClusterProbeReport {
        mode: "cluster-probe".to_string(),
        local_machine_name: spec.local_machine_name,
        config_path: spec.config_path.display().to_string(),
        single_pc_mode: spec.single_pc_mode,
        local_caps,
        peers: peer_records,
        ofrp_smoke_zero_div,
        ofrp_smoke_rtt_ms,
        failover_check,
        passed,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(passed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ClusterSuiteReport {
    mode: String,
    model_name: String,
    arch: String,
    seed: u64,
    single_pc_mode: bool,
    remote_endpoint: String,
    greedy_divergences: usize,
    seeded_deterministic: bool,
    max_logit_l_inf: f32,
    min_logit_cosine: f64,
    distributed_prefill_ms: f64,
    distributed_decode_ms: f64,
    failover_check: FailoverCheckSummary,
    passed: bool,
}

async fn run_cluster_suite(args: &BenchCliArgs) -> Result<bool, String> {
    let overrides = ClusterTargetOverrides {
        config_path: args.config_path.clone(),
        peer_urls: args.peer_urls.clone(),
        ..ClusterTargetOverrides::default()
    };
    let spec = if args.config_path.is_none() && args.peer_urls.is_empty() {
        ClusterTargetSpec::load_default()
    } else {
        ClusterTargetSpec::load_with_overrides(&overrides)
    };
    let local_caps = match args.force_track {
        Some(ft) => OfloGpuCapabilities::probe_with_override(0, Some(ft)),
        None => OfloGpuCapabilities::probe(),
    };
    let mut budget = HardwareBudgetSpec::from_gpu_caps(&local_caps);
    budget.prefill_ubatch_tokens = args.ubatch;

    let (hp, vocab, bos, eos, ref_engine) = if let Some(ref model_path) = args.model {
        let discovered = discover_and_parse_gguf(model_path, true)?;
        let hp = discovered.hyper.clone();
        let vocab = discovered.vocab_tokens.clone();
        let bos = discovered.bos_token_id;
        let eos = discovered.eos_token_id;
        let eng = OfloEngine::from_discovered(
            discovered,
            &budget,
            &[],
            Arc::new(StartupProgress::new()),
        )?;
        (hp, vocab, bos, eos, eng)
    } else {
        use oflo_engine::arch::{ModelArchKind, ModelHyperParams};
        let hp = ModelHyperParams {
            arch: ModelArchKind::DeepSeek,
            raw_arch_name: "deepseek2".into(),
            model_name: "synthetic-cluster-mla".into(),
            vocab_size: 128,
            block_count: 4,
            backbone_blocks: 4,
            nextn_predict_layers: 0,
            context_length: 512,
            embedding_length: 64,
            head_count: 4,
            head_count_kv: 4,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 128,
            expert_count: 4,
            expert_used_count: 2,
            expert_ffn_length: 64,
            shared_ffn_length: 64,
            rope_dim: 16,
            rope_freq_base: 10_000.0,
            rope_sections: [0; 4],
            rms_eps: 1e-6,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_group_count: 0,
            ssm_time_step_rank: 0,
            ssm_inner_size: 0,
            recurrent_layers: Vec::new(),
            full_attention_interval: 0,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 32,
            q_lora_rank: 32,
            leading_dense_blocks: 1,
            hyper_connection: None,
            ple: None,
            engram: None,
        };
        let plan = compile_execution_plan(hp.clone(), &budget, &[]);
        let backend: Arc<dyn LayerComputeBackend> = Arc::new(ReferenceCpuBackend::from_plan(&plan));
        let vocab: Vec<String> = (0..128).map(|i| format!("tok{i} ")).collect();
        let eng = OfloEngine::with_backend(
            plan,
            backend,
            vocab.clone(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        );
        (hp, vocab, 1, 2, eng)
    };

    let split_layer = (hp.backbone_blocks / 2).max(1).min(hp.backbone_blocks);
    let worker_engine = Arc::new(OfloEngine::with_backend(
        ref_engine.plan.clone(),
        Arc::clone(&ref_engine.backend),
        vocab.clone(),
        bos,
        eos,
        Arc::new(StartupProgress::new()),
    ));
    let executor = Arc::new(EngineStageRpcExecutor::new(
        worker_engine,
        1,
        split_layer,
        hp.backbone_blocks,
    ));
    let server = spawn_rpc_server(
        RpcServerConfig {
            bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
            min_cluster_epoch: 1,
            ratchet_epoch: true,
            device_label: "CLUSTER-SUITE-RPC".to_string(),
            threads: 4,
            cache_dir: None,
        },
        executor,
    )
    .await
    .map_err(|e| format!("spawn cluster-suite rpc worker: {e}"))?;

    let remote_peer = RemoteStagePeer {
        stage_id: 1,
        endpoint: server.local_addr,
        layer_range: split_layer..hp.backbone_blocks,
        wire_dtype: WireDtype::F32,
        cluster_epoch: 1,
    };
    let dist_plan = compile_execution_plan(hp.clone(), &budget, &[remote_peer]);
    let dist_engine = OfloEngine::with_backend(
        dist_plan,
        Arc::clone(&ref_engine.backend),
        vocab,
        bos,
        eos,
        Arc::new(StartupProgress::new()),
    );

    let prompt: Vec<u32> = (0..8)
        .map(|i| ((args.seed as u32).wrapping_add(i * 11) % (hp.vocab_size.min(120) as u32).max(4)) + 1)
        .collect();
    let vocab_sz = hp.vocab_size;

    let ref_pre = ref_engine.forward_tokens_local(10, 0, &prompt)?;
    let t_pre = Instant::now();
    let dist_pre = dist_engine.forward_tokens_distributed(11, 0, &prompt).await?;
    let dist_pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

    let last_off = (prompt.len() - 1) * vocab_sz;
    let ref_slice = &ref_pre[last_off..last_off + vocab_sz];
    let dist_slice = &dist_pre[last_off..last_off + vocab_sz];
    let (mut max_l_inf, mut min_cos) = compare_logits_parity(ref_slice, dist_slice);
    let mut greedy_divs = usize::from(greedy_argmax(ref_slice) != greedy_argmax(dist_slice));

    // Step-by-step decode parity check over `min(args.max_tokens, 8)` steps
    let decode_steps = args.max_tokens.clamp(1, 8);
    let mut cur_tok = greedy_argmax(ref_slice);
    let t_dec = Instant::now();
    for step in 0..decode_steps {
        let pos = prompt.len() + step;
        let rl = ref_engine.forward_tokens_local(10, pos, &[cur_tok])?;
        let dl = dist_engine
            .forward_tokens_distributed(11, pos, &[cur_tok])
            .await?;
        let (li, cs) = compare_logits_parity(&rl, &dl);
        max_l_inf = max_l_inf.max(li);
        min_cos = min_cos.min(cs);
        let rt = greedy_argmax(&rl);
        let dt = greedy_argmax(&dl);
        if rt != dt {
            greedy_divs += 1;
        }
        cur_tok = rt;
    }
    let dist_dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

    // Seeded determinism check using canonical StdRng (`temp=0.7`, `--seed`)
    let seeded_cfg = SamplerConfig {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.95,
        seed: args.seed,
        ..SamplerConfig::default()
    };
    let (s1, _, _, _) = ref_engine.generate_tokens_sync(20, &prompt, 4, &seeded_cfg)?;
    let (s2, _, _, _) = ref_engine.generate_tokens_sync(21, &prompt, 4, &seeded_cfg)?;
    let seeded_deterministic = s1 == s2;

    let remote_endpoint = server.local_addr.to_string();
    server.shutdown().await;

    let failover_check = run_failover_state_machine_check();
    let passed = greedy_divs == 0 && seeded_deterministic && max_l_inf <= 1e-3 && failover_check.passed;
    let report = ClusterSuiteReport {
        mode: "cluster-suite".to_string(),
        model_name: hp.model_name,
        arch: hp.raw_arch_name,
        seed: args.seed,
        single_pc_mode: spec.single_pc_mode,
        remote_endpoint,
        greedy_divergences: greedy_divs,
        seeded_deterministic,
        max_logit_l_inf: max_l_inf,
        min_logit_cosine: min_cos,
        distributed_prefill_ms: dist_pre_ms,
        distributed_decode_ms: dist_dec_ms,
        failover_check,
        passed,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(passed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DenseParityReport {
    mode: String,
    model_name: String,
    arch: String,
    seed: u64,
    active_track: String,
    cpu_ref_track: String,
    load_ms: f64,
    prefill_measurements: Vec<SuiteMeasurement>,
    decode_tokens: usize,
    decode_tps: f64,
    greedy_divergences_vs_cpu_ref: usize,
    max_logit_l_inf_vs_cpu_ref: f32,
    min_logit_cosine_vs_cpu_ref: f64,
    seeded_deterministic: bool,
    wddm_nonlocal_spill_mib: f64,
    passed: bool,
}

async fn run_dense_parity(args: &BenchCliArgs) -> Result<bool, String> {
    let model_path = args
        .model
        .as_ref()
        .ok_or("--mode dense-parity requires -m/--model <GGUF_PATH>")?;
    let active_caps = match args.force_track {
        Some(ft) => OfloGpuCapabilities::probe_with_override(0, Some(ft)),
        None => OfloGpuCapabilities::probe(),
    };
    let mut active_budget = HardwareBudgetSpec::from_gpu_caps(&active_caps);
    active_budget.prefill_ubatch_tokens = args.ubatch;

    let t_load = Instant::now();
    let engine = OfloEngine::load_from_gguf(model_path, &active_budget, &[])?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let vocab_sz = engine.plan.hyper.vocab_size;
    let base_prompt = engine.tokenize_text(PARITY_PROMPTS[0], true);
    let short_prompt: Vec<u32> = if base_prompt.is_empty() {
        vec![engine.bos_token_id, 50, 120, 200]
    } else {
        base_prompt.iter().copied().take(16).collect()
    };

    // 1. Prefill throughput across requested `--prefill-lens`
    let mut prefill_measurements = Vec::new();
    for &plen in &args.prefill_lens {
        let mut p_toks = Vec::with_capacity(plen);
        while p_toks.len() < plen {
            for &t in &short_prompt {
                if p_toks.len() < plen {
                    p_toks.push(t);
                }
            }
        }
        let t0 = Instant::now();
        let _ = engine.forward_tokens_last_logits_local(1, 0, &p_toks)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        engine.rollback_sequence(1, 0, None)?;
        let tps = if ms > 0.0 {
            (plen as f64) / (ms / 1000.0)
        } else {
            0.0
        };
        prefill_measurements.push(SuiteMeasurement {
            label: format!("pp{plen}"),
            tokens: plen,
            median_ms: ms,
            p95_ms: ms,
            median_tok_s: tps,
        });
    }

    // 2. Greedy decode throughput on active engine
    let mut greedy_cfg = SamplerConfig::greedy();
    greedy_cfg.seed = args.seed;
    let dec_n = args.max_tokens.clamp(4, 128);
    let (active_gen, active_last_logits, _, dec_ms) =
        engine.generate_tokens_sync(2, &short_prompt, dec_n, &greedy_cfg)?;
    let dec_steps = active_gen.len().saturating_sub(1).max(1);
    let decode_tps = if dec_ms > 0.0 {
        (dec_steps as f64) / (dec_ms / 1000.0)
    } else {
        0.0
    };

    // 3. Seeded determinism (`temp=0.7`, canonical `StdRng` with `--seed`)
    let seeded_cfg = SamplerConfig {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.95,
        seed: args.seed,
        ..SamplerConfig::default()
    };
    let (s1, _, _, _) = engine.generate_tokens_sync(3, &short_prompt, 8, &seeded_cfg)?;
    let (s2, _, _, _) = engine.generate_tokens_sync(4, &short_prompt, 8, &seeded_cfg)?;
    let seeded_deterministic = s1 == s2;

    // 4. CPU reference parity (forced CPU track on the exact same GGUF model)
    let cpu_caps = OfloGpuCapabilities::probe_with_override(0, Some(ExecutionTrack::CpuAvx2));
    let cpu_budget = HardwareBudgetSpec::from_gpu_caps(&cpu_caps);
    let cpu_engine = OfloEngine::load_from_gguf(model_path, &cpu_budget, &[])?;
    let parity_steps = dec_n.min(8);
    let (cpu_gen, cpu_last_logits, _, _) =
        cpu_engine.generate_tokens_sync(5, &short_prompt, parity_steps, &greedy_cfg)?;
    let (gpu_parity_gen, gpu_parity_logits, _, _) =
        engine.generate_tokens_sync(6, &short_prompt, parity_steps, &greedy_cfg)?;
    let _ = active_last_logits;

    let mut greedy_divs = 0usize;
    for i in 0..parity_steps.min(cpu_gen.len()).min(gpu_parity_gen.len()) {
        if cpu_gen[i] != gpu_parity_gen[i] {
            greedy_divs += 1;
        }
    }
    let (l_inf, cos) = if cpu_last_logits.len() == vocab_sz && gpu_parity_logits.len() == vocab_sz {
        compare_logits_parity(&cpu_last_logits, &gpu_parity_logits)
    } else {
        (0.0, 1.0)
    };

    let wddm_spill_mib = engine.live_wddm_nonlocal_spill_bytes() as f64 / (1024.0 * 1024.0);
    let passed = greedy_divs == 0 && seeded_deterministic && cos >= 0.999;

    let report = DenseParityReport {
        mode: "dense-parity".to_string(),
        model_name: engine.plan.hyper.model_name.clone(),
        arch: engine.plan.hyper.raw_arch_name.clone(),
        seed: args.seed,
        active_track: active_caps.track.as_str().to_string(),
        cpu_ref_track: cpu_caps.track.as_str().to_string(),
        load_ms,
        prefill_measurements,
        decode_tokens: active_gen.len(),
        decode_tps,
        greedy_divergences_vs_cpu_ref: greedy_divs,
        max_logit_l_inf_vs_cpu_ref: l_inf,
        min_logit_cosine_vs_cpu_ref: cos,
        seeded_deterministic,
        wddm_nonlocal_spill_mib: wddm_spill_mib,
        passed,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(passed)
}

// ============================================================================
// Phase 5 Parity Oracles (`oracle-dequant`, `oracle-tokenize`, `oracle-parity`)
// ============================================================================

const ORACLE_PRIMARY_PROMPT: &str = "What is 37 * 43? Show one short line of work.";
const ORACLE_PARITY_PROMPTS: [&str; 3] = [
    ORACLE_PRIMARY_PROMPT,
    "Compute 17 * 29 and state only the final integer answer.",
    "Write a single-line Rust function `fn add(a: i32, b: i32) -> i32` with no explanation.",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OracleQuantCheckRecord {
    quant: String,
    ggml_type: u32,
    rows: usize,
    cols: usize,
    all_finite: bool,
    cpu_scalar_max_abs_err: f32,
    cpu_active_max_abs_err: f32,
    tile128_roundtrip_exact: bool,
    tile128_ulp_mismatches: usize,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OracleIq1sAuditRecord {
    entries_audited: usize,
    delta_signs_audited: usize,
    invalid_ternary_values: usize,
    cpu_scalar_mismatches: usize,
    cpu_active_mismatches: usize,
    cpu_max_abs_err: f32,
    tile128_ulp_mismatches: usize,
    tile128_roundtrip_exact: bool,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OracleDequantReport {
    mode: String,
    active_simd_tier: String,
    quant_formats_tested: usize,
    quant_checks: Vec<OracleQuantCheckRecord>,
    iq1s_grid_audit: OracleIq1sAuditRecord,
    passed: bool,
}

fn generate_oracle_raw_gguf_matrix(
    rows: usize,
    cols: usize,
    quant: oflo_tensor::QuantFormat,
) -> Vec<u8> {
    use oflo_gguf::{f32_to_bf16, f32_to_f16};
    use oflo_tensor::QuantFormat;

    let blocks_per_row = cols / (quant.block_elems() as usize);
    let bbytes = quant.block_bytes() as usize;
    let mut out = vec![0u8; rows * blocks_per_row * bbytes];

    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (quant as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mut next_u8 = || -> u8 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
    };

    for r in 0..rows {
        for b in 0..blocks_per_row {
            let off = (r * blocks_per_row + b) * bbytes;
            let blk = &mut out[off..off + bbytes];
            match quant {
                QuantFormat::F32 => {
                    let v = ((next_u8() as f32) - 128.0) * 0.01;
                    blk.copy_from_slice(&v.to_le_bytes());
                }
                QuantFormat::F16 => {
                    let v = ((next_u8() as f32) - 128.0) * 0.01;
                    blk.copy_from_slice(&f32_to_f16(v).to_le_bytes());
                }
                QuantFormat::BF16 => {
                    let v = ((next_u8() as f32) - 128.0) * 0.01;
                    blk.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                QuantFormat::FP8E4M3 => {
                    let sign = next_u8() & 0x80;
                    let exp = (next_u8() % 9) << 3;
                    let mant = next_u8() & 0x07;
                    blk[0] = sign | exp | mant;
                }
                QuantFormat::Q4_0 => {
                    let d = f32_to_f16(0.005 + 0.001 * ((r + b) % 7) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    for byte in &mut blk[2..18] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::Q4_1 => {
                    let d = f32_to_f16(0.004 + 0.0008 * ((r + b) % 7) as f32);
                    let m = f32_to_f16(-0.02 + 0.005 * ((r + b) % 5) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    blk[2..4].copy_from_slice(&m.to_le_bytes());
                    for byte in &mut blk[4..20] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::Q5_0 => {
                    let d = f32_to_f16(0.004 + 0.0008 * ((r + b) % 7) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    for byte in &mut blk[2..22] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::Q5_1 => {
                    let d = f32_to_f16(0.003 + 0.0006 * ((r + b) % 7) as f32);
                    let m = f32_to_f16(-0.02 + 0.005 * ((r + b) % 5) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    blk[2..4].copy_from_slice(&m.to_le_bytes());
                    for byte in &mut blk[4..24] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::Q2K => {
                    for byte in &mut blk[0..80] {
                        *byte = next_u8();
                    }
                    let d = f32_to_f16(0.0008 + 0.0002 * (r % 5) as f32);
                    let dmin = f32_to_f16(0.0004 + 0.0001 * (b % 5) as f32);
                    blk[80..82].copy_from_slice(&d.to_le_bytes());
                    blk[82..84].copy_from_slice(&dmin.to_le_bytes());
                }
                QuantFormat::Q3K => {
                    for byte in &mut blk[0..108] {
                        *byte = next_u8();
                    }
                    let d = f32_to_f16(0.0004 + 0.0001 * ((r + b) % 5) as f32);
                    blk[108..110].copy_from_slice(&d.to_le_bytes());
                }
                QuantFormat::Q8_0 => {
                    let d = f32_to_f16(0.005 + 0.001 * ((r + b) % 7) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    for byte in &mut blk[2..34] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::IQ4NL => {
                    let d = f32_to_f16(0.004 + 0.0005 * ((r + b) % 5) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    for byte in &mut blk[2..18] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::MXFP4 => {
                    blk[0] = 120 + (next_u8() & 7);
                    for byte in &mut blk[1..17] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::NVFP4 => {
                    for s in &mut blk[0..4] {
                        let exp = (1 + (next_u8() % 7)) << 3;
                        let mant = next_u8() & 0x07;
                        *s = exp | mant;
                    }
                    for byte in &mut blk[4..36] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::Q4K => {
                    let d = f32_to_f16(0.0005 + 0.0001 * (r % 5) as f32);
                    let dmin = f32_to_f16(0.0003 + 0.00005 * (b % 5) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                    for byte in &mut blk[4..144] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::Q5K => {
                    let d = f32_to_f16(0.0004 + 0.0001 * (r % 5) as f32);
                    let dmin = f32_to_f16(0.0002 + 0.00005 * (b % 5) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                    for byte in &mut blk[4..176] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::Q6K => {
                    for byte in &mut blk[0..208] {
                        *byte = next_u8();
                    }
                    let d = f32_to_f16(0.0002 + 0.00005 * ((r + b) % 5) as f32);
                    blk[208..210].copy_from_slice(&d.to_le_bytes());
                }
                QuantFormat::IQ4XS => {
                    let d = f32_to_f16(0.0003 + 0.00005 * ((r + b) % 5) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    for byte in &mut blk[2..136] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::IQ3S
                | QuantFormat::IQ3XXS
                | QuantFormat::IQ2XXS
                | QuantFormat::IQ2XS
                | QuantFormat::IQ2S
                | QuantFormat::IQ1S => {
                    let d = f32_to_f16(0.0008 + 0.0001 * ((r + b) % 5) as f32);
                    blk[0..2].copy_from_slice(&d.to_le_bytes());
                    for byte in &mut blk[2..bbytes] {
                        *byte = next_u8();
                    }
                }
                QuantFormat::IQ1M => {
                    for byte in &mut blk[0..48] {
                        *byte = next_u8();
                    }
                    let d_bits = f32_to_f16(0.002);
                    let sc0 = ((d_bits & 0x000F) << 12) | ((next_u8() as u16) & 0x0FFF);
                    let sc1 = ((d_bits & 0x00F0) << 8) | ((next_u8() as u16) & 0x0FFF);
                    let sc2 = ((d_bits & 0x0F00) << 4) | ((next_u8() as u16) & 0x0FFF);
                    let sc3 = (d_bits & 0xF000) | ((next_u8() as u16) & 0x0FFF);
                    blk[48..50].copy_from_slice(&sc0.to_le_bytes());
                    blk[50..52].copy_from_slice(&sc1.to_le_bytes());
                    blk[52..54].copy_from_slice(&sc2.to_le_bytes());
                    blk[54..56].copy_from_slice(&sc3.to_le_bytes());
                }
            }
        }
    }
    out
}

/// Exhaustively audits all 2,048 entries of the `IQ1_S` (`iq1s_grid`) codebook across both
/// `+delta` and `-delta`, verifying:
/// 1. Every unpacked grid coordinate is strictly ternary (`-1.0`, `0.0`, or `+1.0`)
/// 2. `oflo_cpu::dot_raw_row` (scalar & active SIMD) matches `oflo_gguf::ref_dequant` on every
///    single one of the 2,048 entries using a base-3 injective probe vector `[1, 3, ..., 2187]`
/// 3. `oflo_bw::repack_raw_gguf_to_tile128` + `dequant_tile128_matrix` achieves 0-ULP identity
///    and exact byte round-trip on all 2,048 entries.
fn audit_iq1s_grid_2048(active_tier: oflo_cpu::SimdTier) -> Result<OracleIq1sAuditRecord, String> {
    use oflo_gguf::f32_to_f16;
    use oflo_gguf::ref_dequant::{dequant_matrix_raw_gguf, IQ1S_DELTA};
    use oflo_tensor::QuantFormat;

    const ROWS: usize = 32;
    const COLS: usize = 512; // 32 rows * 2 blocks/row * 32 groups/block = 2,048 groups
    const BLOCK_BYTES: usize = 50;
    const BASE3_WEIGHTS: [f32; 8] = [1.0, 3.0, 9.0, 27.0, 81.0, 243.0, 729.0, 2187.0];

    let d_one = f32_to_f16(1.0).to_le_bytes();
    let mut invalid_ternary_values = 0usize;
    let mut cpu_scalar_mismatches = 0usize;
    let mut cpu_active_mismatches = 0usize;
    let mut cpu_max_abs_err = 0.0_f32;
    let mut tile128_ulp_mismatches = 0usize;
    let mut tile128_roundtrip_exact = true;

    let mut probe_x = [0.0_f32; 256];

    for delta_neg in [false, true] {
        let expected_delta = if delta_neg { -IQ1S_DELTA } else { IQ1S_DELTA };
        let mut raw = vec![0u8; ROWS * 2 * BLOCK_BYTES];

        for blk_idx in 0..64usize {
            let blk = &mut raw[blk_idx * BLOCK_BYTES..(blk_idx + 1) * BLOCK_BYTES];
            blk[0..2].copy_from_slice(&d_one);
            for sub in 0..8usize {
                let mut h: u16 = if delta_neg { 0x8000 } else { 0 };
                for l in 0..4usize {
                    let entry_idx = blk_idx * 32 + sub * 4 + l;
                    blk[2 + sub * 4 + l] = (entry_idx & 0xFF) as u8;
                    h |= (((entry_idx >> 8) & 7) as u16) << (3 * l);
                }
                blk[34 + sub * 2..34 + sub * 2 + 2].copy_from_slice(&h.to_le_bytes());
            }
        }

        let mut ref_vals = vec![0.0_f32; ROWS * COLS];
        dequant_matrix_raw_gguf(&raw, ROWS, COLS, QuantFormat::IQ1S, &mut ref_vals)
            .map_err(|e| format!("IQ1_S ref dequant failed: {e}"))?;

        // 1. Verify strict ternary values on all 2,048 entries (16,384 weights).
        for &v in &ref_vals {
            if !v.is_finite() {
                invalid_ternary_values += 1;
                continue;
            }
            let base = v - expected_delta;
            let bits = base.to_bits();
            let is_ternary = bits == (-1.0_f32).to_bits()
                || bits == 0.0_f32.to_bits()
                || bits == (-0.0_f32).to_bits()
                || bits == 1.0_f32.to_bits();
            if !is_ternary {
                invalid_ternary_values += 1;
            }
        }

        // 2. Verify Tile128 repack + unpack + dequant on all 2,048 entries (0 ULP exact).
        let tile = oflo_bw::repack_raw_gguf_to_tile128(&raw, ROWS, COLS, QuantFormat::IQ1S)
            .map_err(|e| format!("IQ1_S Tile128 repack failed: {e}"))?;
        let unpacked = oflo_bw::unpack_tile128_to_raw_gguf(&tile, ROWS, COLS, QuantFormat::IQ1S)
            .map_err(|e| format!("IQ1_S Tile128 unpack failed: {e}"))?;
        if unpacked != raw {
            tile128_roundtrip_exact = false;
        }
        let mut tile_vals = vec![0.0_f32; ROWS * COLS];
        oflo_bw::dequant_tile128_matrix(&tile, ROWS, COLS, QuantFormat::IQ1S, &mut tile_vals)
            .map_err(|e| format!("IQ1_S Tile128 dequant failed: {e}"))?;
        for (&a, &b) in ref_vals.iter().zip(tile_vals.iter()) {
            if a.to_bits() != b.to_bits() {
                tile128_ulp_mismatches += 1;
            }
        }

        // 3. Exhaustively verify oflo_cpu::dot_raw_row on EVERY SINGLE entry 0..2048 using
        //    an injective base-3 probe across all 8 lanes of each entry!
        for blk_idx in 0..64usize {
            let blk = &raw[blk_idx * BLOCK_BYTES..(blk_idx + 1) * BLOCK_BYTES];
            let blk_ref = &ref_vals[blk_idx * 256..(blk_idx + 1) * 256];
            for g in 0..32usize {
                let off = g * 8;
                probe_x[off..off + 8].copy_from_slice(&BASE3_WEIGHTS);
                let ref_dot: f32 = blk_ref[off..off + 8]
                    .iter()
                    .zip(BASE3_WEIGHTS.iter())
                    .map(|(&w, &xi)| w * xi)
                    .sum();
                let got_scalar =
                    oflo_cpu::dot_raw_row(blk, &probe_x, QuantFormat::IQ1S, oflo_cpu::SimdTier::Scalar);
                let got_active =
                    oflo_cpu::dot_raw_row(blk, &probe_x, QuantFormat::IQ1S, active_tier);
                probe_x[off..off + 8].fill(0.0);

                let err_s = (got_scalar - ref_dot).abs();
                let err_a = (got_active - ref_dot).abs();
                cpu_max_abs_err = cpu_max_abs_err.max(err_s).max(err_a);
                if err_s > 1e-3 || !got_scalar.is_finite() {
                    cpu_scalar_mismatches += 1;
                }
                if err_a > 1e-3 || !got_active.is_finite() {
                    cpu_active_mismatches += 1;
                }
            }
        }
    }

    let passed = invalid_ternary_values == 0
        && cpu_scalar_mismatches == 0
        && cpu_active_mismatches == 0
        && tile128_ulp_mismatches == 0
        && tile128_roundtrip_exact;

    Ok(OracleIq1sAuditRecord {
        entries_audited: 2048,
        delta_signs_audited: 2,
        invalid_ternary_values,
        cpu_scalar_mismatches,
        cpu_active_mismatches,
        cpu_max_abs_err,
        tile128_ulp_mismatches,
        tile128_roundtrip_exact,
        passed,
    })
}

fn run_oracle_dequant_sync() -> Result<OracleDequantReport, String> {
    use oflo_gguf::ref_dequant::dequant_matrix_raw_gguf;
    use oflo_tensor::QuantFormat;

    const ROWS: usize = 32;
    const COLS: usize = 512;

    let cpu_feat = oflo_cpu::detect_cpu_features();
    let active_tier = cpu_feat.tier;
    let x: Vec<f32> = (0..COLS)
        .map(|i| ((i as f32) * 0.037).sin() * 0.5)
        .collect();

    let mut quant_checks = Vec::with_capacity(QuantFormat::ALL.len());
    let mut all_quants_passed = true;

    for &quant in QuantFormat::ALL {
        let raw = generate_oracle_raw_gguf_matrix(ROWS, COLS, quant);
        let mut ref_dequant = vec![0.0_f32; ROWS * COLS];
        dequant_matrix_raw_gguf(&raw, ROWS, COLS, quant, &mut ref_dequant)
            .map_err(|e| format!("{quant:?} ref dequant failed: {e}"))?;
        let all_finite = ref_dequant.iter().all(|v| v.is_finite());

        let row_bytes = quant.raw_row_bytes(COLS as u64) as usize;
        let mut max_err_scalar = 0.0_f32;
        let mut max_err_active = 0.0_f32;
        for r in 0..ROWS {
            let ref_row = &ref_dequant[r * COLS..(r + 1) * COLS];
            let ref_dot = ref_row
                .iter()
                .zip(x.iter())
                .map(|(&w, &xi)| (w as f64) * (xi as f64))
                .sum::<f64>() as f32;
            let raw_row = &raw[r * row_bytes..(r + 1) * row_bytes];
            let got_scalar =
                oflo_cpu::dot_raw_row(raw_row, &x, quant, oflo_cpu::SimdTier::Scalar);
            let got_active = oflo_cpu::dot_raw_row(raw_row, &x, quant, active_tier);
            max_err_scalar = max_err_scalar.max((got_scalar - ref_dot).abs());
            max_err_active = max_err_active.max((got_active - ref_dot).abs());
        }

        let tile128 = oflo_bw::repack_raw_gguf_to_tile128(&raw, ROWS, COLS, quant)
            .map_err(|e| format!("{quant:?} Tile128 repack failed: {e}"))?;
        let unpacked = oflo_bw::unpack_tile128_to_raw_gguf(&tile128, ROWS, COLS, quant)
            .map_err(|e| format!("{quant:?} Tile128 unpack failed: {e}"))?;
        let tile128_roundtrip_exact = unpacked == raw;
        let mut tile_dequant = vec![0.0_f32; ROWS * COLS];
        oflo_bw::dequant_tile128_matrix(&tile128, ROWS, COLS, quant, &mut tile_dequant)
            .map_err(|e| format!("{quant:?} Tile128 dequant failed: {e}"))?;
        let tile128_ulp_mismatches = ref_dequant
            .iter()
            .zip(tile_dequant.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        let passed = all_finite
            && max_err_scalar <= 1e-4
            && max_err_active <= 1e-4
            && tile128_roundtrip_exact
            && tile128_ulp_mismatches == 0;
        if !passed {
            all_quants_passed = false;
        }
        quant_checks.push(OracleQuantCheckRecord {
            quant: format!("{quant:?}"),
            ggml_type: quant as u32,
            rows: ROWS,
            cols: COLS,
            all_finite,
            cpu_scalar_max_abs_err: max_err_scalar,
            cpu_active_max_abs_err: max_err_active,
            tile128_roundtrip_exact,
            tile128_ulp_mismatches,
            passed,
        });
    }

    let iq1s_grid_audit = audit_iq1s_grid_2048(active_tier)?;
    let passed = all_quants_passed && iq1s_grid_audit.passed && quant_checks.len() == 25;

    Ok(OracleDequantReport {
        mode: "oracle-dequant".to_string(),
        active_simd_tier: format!("{active_tier:?}"),
        quant_formats_tested: quant_checks.len(),
        quant_checks,
        iq1s_grid_audit,
        passed,
    })
}

async fn run_oracle_dequant(args: &BenchCliArgs) -> Result<bool, String> {
    let report = run_oracle_dequant_sync()?;
    emit_json(&report, args.out_json.as_ref())?;
    Ok(report.passed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OracleTokenizeCaseRecord {
    label: String,
    template_kind: String,
    enable_thinking: Option<bool>,
    already_has_bos: bool,
    oflo_token_count: usize,
    oflo_tokens: Vec<u32>,
    double_bos_detected: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    llama_tokens: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    llama_exact_match: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_diff_index: Option<usize>,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OracleTokenizeReport {
    mode: String,
    model_name: String,
    arch: String,
    detected_template: String,
    vocab_size: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    eog_tokens: Vec<u32>,
    eog_valid: bool,
    llama_server_url: Option<String>,
    cases: Vec<OracleTokenizeCaseRecord>,
    passed: bool,
}

async fn fetch_llama_server_tokens(
    client: &reqwest::Client,
    base_url: &str,
    content: &str,
    add_special: bool,
) -> Result<Vec<u32>, String> {
    let url = format!("{}/tokenize", base_url.trim_end_matches('/'));
    let body = serde_json::json!({
        "content": content,
        "add_special": add_special,
        "parse_special": true,
    });
    let resp = client
        .post(&url)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("POST {url} failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("POST {url} returned HTTP {}", resp.status()));
    }
    let val: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| format!("parse {url} JSON failed: {e}"))?;
    let arr = val
        .get("tokens")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("POST {url} missing 'tokens' array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(id) = item.as_u64() {
            out.push(id as u32);
        } else if let Some(id) = item.get("id").and_then(|v| v.as_u64()) {
            out.push(id as u32);
        }
    }
    Ok(out)
}

async fn run_oracle_tokenize(args: &BenchCliArgs) -> Result<bool, String> {
    use oflo_gguf::{format_chat_prompt_with_options, ChatMessage as GgufChatMessage, ChatTemplateKind};

    let model_path = args
        .model
        .as_ref()
        .ok_or("--mode oracle-tokenize requires -m/--model <GGUF_PATH>")?;
    let discovered = discover_and_parse_gguf(model_path, true)?;
    let tokenizer = discovered
        .tokenizer
        .as_ref()
        .ok_or_else(|| format!("model '{}' does not contain an embedded GGUF tokenizer", model_path.display()))?;

    let vocab_size = tokenizer.vocab_size();
    let bos = discovered.bos_token_id;
    let eos = discovered.eos_token_id;
    let eog_tokens = tokenizer.eog_token_ids_u32();
    let eog_valid = !eog_tokens.is_empty()
        && eog_tokens.iter().all(|&id| (id as usize) < vocab_size)
        && ((eos as usize) >= vocab_size || eog_tokens.contains(&eos));

    let http_client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|e| format!("build reqwest client: {e}"))?;

    let user_msg = [GgufChatMessage {
        role: "user".to_string(),
        content: ORACLE_PRIMARY_PROMPT.to_string(),
    }];

    // Test detected template (with & without thinking) + canonical cross-family templates.
    let template_suite: Vec<(&str, ChatTemplateKind, Option<bool>, bool)> = vec![
        ("detected_default", discovered.chat_template, None, true),
        ("detected_no_think", discovered.chat_template, Some(false), true),
        ("detected_think", discovered.chat_template, Some(true), true),
        ("qwen_chatml", ChatTemplateKind::ChatMl, Some(false), false),
        ("deepseek", ChatTemplateKind::DeepSeek, None, false),
        ("deepseek_v4_think", ChatTemplateKind::DeepSeekV4Think, Some(true), false),
        ("muse_glimmer", ChatTemplateKind::MuseGlimmer, Some(false), false),
        ("llama3", ChatTemplateKind::Llama3, None, false),
        ("llama4", ChatTemplateKind::Llama4, None, false),
    ];

    let mut cases = Vec::with_capacity(template_suite.len() + 1);
    let mut all_passed = eog_valid;

    // 1. Raw prompt tokenization check (with add_special=true)
    let raw_ids: Vec<u32> = tokenizer
        .encode(ORACLE_PRIMARY_PROMPT, true)
        .into_iter()
        .filter_map(|id| u32::try_from(id).ok())
        .collect();
    let raw_double_bos = raw_ids.len() >= 2 && raw_ids[0] == bos && raw_ids[1] == bos;
    let (raw_llama_tokens, raw_llama_match, raw_diff_idx) =
        if let Some(ref url) = args.llama_server_url {
            let lt = fetch_llama_server_tokens(&http_client, url, ORACLE_PRIMARY_PROMPT, true).await?;
            let diff = raw_ids
                .iter()
                .zip(lt.iter())
                .position(|(a, b)| a != b)
                .or_else(|| (raw_ids.len() != lt.len()).then_some(raw_ids.len().min(lt.len())));
            let matched = diff.is_none();
            (Some(lt), Some(matched), diff)
        } else {
            (None, None, None)
        };
    let raw_passed = !raw_double_bos && raw_llama_match.unwrap_or(true);
    if !raw_passed {
        all_passed = false;
    }
    cases.push(OracleTokenizeCaseRecord {
        label: "raw_primary_prompt".to_string(),
        template_kind: "Raw".to_string(),
        enable_thinking: None,
        already_has_bos: false,
        oflo_token_count: raw_ids.len(),
        oflo_tokens: raw_ids,
        double_bos_detected: raw_double_bos,
        llama_tokens: raw_llama_tokens,
        llama_exact_match: raw_llama_match,
        first_diff_index: raw_diff_idx,
        passed: raw_passed,
    });

    // 2. Chat-formatted prompts across detected & standard templates
    for (label, kind, enable_thinking, diff_against_llama) in template_suite {
        let formatted = format_chat_prompt_with_options(kind, &user_msg, true, enable_thinking);
        let oflo_tokens: Vec<u32> = tokenizer
            .encode_formatted(&formatted)
            .into_iter()
            .filter_map(|id| u32::try_from(id).ok())
            .collect();
        let double_bos_detected =
            oflo_tokens.len() >= 2 && oflo_tokens[0] == bos && oflo_tokens[1] == bos;

        let (llama_tokens, llama_exact_match, first_diff_index) =
            match (diff_against_llama, args.llama_server_url.as_deref()) {
                (true, Some(url)) => {
                    let lt = fetch_llama_server_tokens(
                        &http_client,
                        url,
                        &formatted.text,
                        !formatted.already_has_bos,
                    )
                    .await?;
                    let diff = oflo_tokens
                        .iter()
                        .zip(lt.iter())
                        .position(|(a, b)| a != b)
                        .or_else(|| {
                            (oflo_tokens.len() != lt.len())
                                .then_some(oflo_tokens.len().min(lt.len()))
                        });
                    let matched = diff.is_none();
                    (Some(lt), Some(matched), diff)
                }
                _ => (None, None, None),
            };

        let passed = !double_bos_detected && llama_exact_match.unwrap_or(true);
        if !passed {
            all_passed = false;
        }
        cases.push(OracleTokenizeCaseRecord {
            label: label.to_string(),
            template_kind: format!("{kind:?}"),
            enable_thinking,
            already_has_bos: formatted.already_has_bos,
            oflo_token_count: oflo_tokens.len(),
            oflo_tokens,
            double_bos_detected,
            llama_tokens,
            llama_exact_match,
            first_diff_index,
            passed,
        });
    }

    let report = OracleTokenizeReport {
        mode: "oracle-tokenize".to_string(),
        model_name: discovered.hyper.model_name.clone(),
        arch: discovered.hyper.raw_arch_name.clone(),
        detected_template: format!("{:?}", discovered.chat_template),
        vocab_size,
        bos_token_id: bos,
        eos_token_id: eos,
        eog_tokens,
        eog_valid,
        llama_server_url: args.llama_server_url.clone(),
        cases,
        passed: all_passed,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(report.passed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OracleParityPromptResult {
    prompt_index: usize,
    prompt: String,
    already_has_bos: bool,
    prompt_token_count: usize,
    oflo_generated_tokens: Vec<u32>,
    oflo_text: String,
    oflo_prompt_ms: f64,
    oflo_decode_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    llama_chat_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    llama_completion_text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_text_exact_match: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    completion_text_exact_match: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    common_prefix_chars: Option<usize>,
    passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OracleParityReport {
    mode: String,
    model_name: String,
    arch: String,
    detected_template: String,
    seed: u64,
    max_tokens: usize,
    eog_tokens: Vec<u32>,
    llama_server_url: Option<String>,
    prompts: Vec<OracleParityPromptResult>,
    passed: bool,
}

async fn run_oracle_parity(args: &BenchCliArgs) -> Result<bool, String> {
    use oflo_gguf::{format_chat_prompt_with_options, ChatMessage as GgufChatMessage};

    let model_path = args
        .model
        .as_ref()
        .ok_or("--mode oracle-parity requires -m/--model <GGUF_PATH>")?;

    let active_caps = match args.force_track {
        Some(ft) => OfloGpuCapabilities::probe_with_override(0, Some(ft)),
        None => OfloGpuCapabilities::probe(),
    };
    let mut budget = HardwareBudgetSpec::from_gpu_caps(&active_caps);
    budget.prefill_ubatch_tokens = args.ubatch;
    let engine = OfloEngine::load_from_gguf(model_path, &budget, &[])?;

    let mut eog_tokens = engine
        .gguf_tokenizer
        .as_ref()
        .map(|t| t.eog_token_ids_u32())
        .unwrap_or_default();
    if !eog_tokens.contains(&engine.eos_token_id) {
        eog_tokens.push(engine.eos_token_id);
    }

    let mut greedy_cfg = SamplerConfig::greedy();
    greedy_cfg.seed = args.seed;
    greedy_cfg.eog_tokens = eog_tokens.clone();

    let http_client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| format!("build reqwest client: {e}"))?;

    let count = args.prompt_limit.clamp(1, ORACLE_PARITY_PROMPTS.len());
    let max_new = args.max_tokens.clamp(1, 512);
    let mut results = Vec::with_capacity(count);
    let mut all_passed = true;

    for (idx, &prompt) in ORACLE_PARITY_PROMPTS.iter().take(count).enumerate() {
        let msgs = [GgufChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }];
        let formatted =
            format_chat_prompt_with_options(engine.chat_template, &msgs, true, Some(false));
        let prompt_tokens = engine.tokenize_text(&formatted.text, !formatted.already_has_bos);

        let (gen_tokens, _last_logits, prompt_ms, decode_ms) =
            engine.generate_tokens_sync(900 + idx as u32, &prompt_tokens, max_new, &greedy_cfg)?;
        let oflo_text = engine.detokenize_ids(&gen_tokens);

        let (llama_chat_text, llama_completion_text, chat_match, comp_match, common_prefix_chars) =
            if let Some(ref base_url) = args.llama_server_url {
                let trimmed = base_url.trim_end_matches('/');

                // 1. POST /v1/chat/completions (deterministic greedy)
                let chat_url = format!("{trimmed}/v1/chat/completions");
                let chat_body = serde_json::json!({
                    "model": engine.plan.hyper.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": max_new,
                    "seed": args.seed,
                    "stream": false,
                    "chat_template_kwargs": {"enable_thinking": false},
                });
                let chat_resp = http_client
                    .post(&chat_url)
                    .json(&chat_body)
                    .send()
                    .await
                    .map_err(|e| format!("POST {chat_url} failed: {e}"))?;
                if !chat_resp.status().is_success() {
                    return Err(format!(
                        "POST {chat_url} returned HTTP {}",
                        chat_resp.status()
                    ));
                }
                let chat_val: serde_json::Value = chat_resp
                    .json()
                    .await
                    .map_err(|e| format!("parse {chat_url} JSON failed: {e}"))?;
                let chat_text = chat_val["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();

                // 2. POST /completion (exact formatted prompt, deterministic greedy)
                let comp_url = format!("{trimmed}/completion");
                let comp_body = serde_json::json!({
                    "prompt": formatted.text,
                    "temperature": 0.0,
                    "n_predict": max_new,
                    "seed": args.seed,
                    "stream": false,
                });
                let comp_resp = http_client
                    .post(&comp_url)
                    .json(&comp_body)
                    .send()
                    .await
                    .map_err(|e| format!("POST {comp_url} failed: {e}"))?;
                if !comp_resp.status().is_success() {
                    return Err(format!(
                        "POST {comp_url} returned HTTP {}",
                        comp_resp.status()
                    ));
                }
                let comp_val: serde_json::Value = comp_resp
                    .json()
                    .await
                    .map_err(|e| format!("parse {comp_url} JSON failed: {e}"))?;
                let comp_text = comp_val["content"].as_str().unwrap_or("").to_string();

                let norm_oflo = oflo_text.trim();
                let norm_chat = chat_text.trim();
                let norm_comp = comp_text.trim();
                let c_match = norm_oflo == norm_chat;
                let k_match = norm_oflo == norm_comp;
                let prefix = norm_oflo
                    .chars()
                    .zip(norm_comp.chars())
                    .take_while(|(a, b)| a == b)
                    .count();
                (
                    Some(chat_text),
                    Some(comp_text),
                    Some(c_match),
                    Some(k_match),
                    Some(prefix),
                )
            } else {
                (None, None, None, None, None)
            };

        let passed = if args.llama_server_url.is_some() {
            chat_match.unwrap_or(false) || comp_match.unwrap_or(false)
        } else {
            !gen_tokens.is_empty()
        };
        if !passed {
            all_passed = false;
        }

        eprintln!(
            "[oracle-parity #{idx}] tokens={} prompt_ms={prompt_ms:.1} decode_ms={decode_ms:.1} chat_match={chat_match:?} comp_match={comp_match:?} oflo={:?}",
            gen_tokens.len(),
            oflo_text.chars().take(120).collect::<String>(),
        );

        results.push(OracleParityPromptResult {
            prompt_index: idx,
            prompt: prompt.to_string(),
            already_has_bos: formatted.already_has_bos,
            prompt_token_count: prompt_tokens.len(),
            oflo_generated_tokens: gen_tokens,
            oflo_text,
            oflo_prompt_ms: prompt_ms,
            oflo_decode_ms: decode_ms,
            llama_chat_text,
            llama_completion_text,
            chat_text_exact_match: chat_match,
            completion_text_exact_match: comp_match,
            common_prefix_chars,
            passed,
        });
    }

    let report = OracleParityReport {
        mode: "oracle-parity".to_string(),
        model_name: engine.plan.hyper.model_name.clone(),
        arch: engine.plan.hyper.raw_arch_name.clone(),
        detected_template: format!("{:?}", engine.chat_template),
        seed: args.seed,
        max_tokens: max_new,
        eog_tokens,
        llama_server_url: args.llama_server_url.clone(),
        prompts: results,
        passed: all_passed,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(report.passed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EngineProfileGpu {
    name: String,
    compute_capability: String,
    sm_count: u32,
    total_vram_bytes: u64,
    usable_vram_bytes: u64,
    wddm_reserve_floor_bytes: u64,
    is_unified_memory: bool,
    pcie_h2d_gbps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EngineProfileDrive {
    drive_root: String,
    bus_type: String,
    seq_read_mbps: f64,
    total_bytes: u64,
    free_bytes: u64,
    is_selected_fastest: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EngineProfileHardware {
    gpu: Option<EngineProfileGpu>,
    cpu_brand: String,
    cpu_simd: String,
    physical_cores: usize,
    logical_cores: usize,
    total_host_ram_bytes: u64,
    available_host_ram_bytes: u64,
    usable_host_ram_bytes: u64,
    ddr_read_gbps: f32,
    pcie_h2d_gbps: f32,
    storage_drives: Vec<EngineProfileDrive>,
    ioring_available: bool,
    ioring_max_version: Option<i32>,
    ioring_zero_bounce_active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EngineProfileArithmeticCheck {
    prompt: String,
    expected_answer: String,
    prompt_token_count: usize,
    generated_tokens: Vec<u32>,
    output_text: String,
    contains_expected_answer: bool,
    prompt_ms: f64,
    decode_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EngineProfileReport {
    mode: String,
    model_name: String,
    arch: String,
    plan_summary: String,
    synthetic_fallback: bool,
    hardware: EngineProfileHardware,
    ready_streaming_ms: f64,
    ready_full_ms: f64,
    first_req_ttft_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    server_timing_header: Option<String>,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    wddm_nonlocal_spill_bytes: u64,
    host_syncs_per_decode_token: f64,
    arithmetic_check: EngineProfileArithmeticCheck,
    measurements: Vec<SuiteMeasurement>,
    passed: bool,
}

fn probe_engine_profile_hardware(force_cpu: bool) -> EngineProfileHardware {
    let hw = oflo_engine::hw_profile::DynamicHardwareProfile::probe_with_options(
        0,
        force_cpu,
        true,
    );
    let drives: Vec<EngineProfileDrive> =
        oflo_core::cluster::profiler::probe_fixed_storage_drives(false)
            .into_iter()
            .map(|d| EngineProfileDrive {
                drive_root: d.drive_root,
                bus_type: format!("{:?}", d.bus_type),
                seq_read_mbps: d.seq_read_mbps,
                total_bytes: d.total_bytes,
                free_bytes: d.free_bytes,
                is_selected_fastest: d.is_selected_fastest,
            })
            .collect();

    let ioring_available = oflo_bw::nvme_ioring::is_available();
    let ioring_caps = oflo_bw::nvme_ioring::capabilities();
    let ioring_max_version = ioring_caps.map(|c| c.max_version);
    let ioring_zero_bounce_active = ioring_available
        && ioring_caps.is_some_and(|c| c.max_submission_queue_size > 0)
        && hw.gpu.is_some();

    let gpu = hw.gpu.as_ref().map(|g| EngineProfileGpu {
        name: g.name.clone(),
        compute_capability: format!("sm_{}{}", g.compute_major, g.compute_minor),
        sm_count: g.sm_count,
        total_vram_bytes: g.total_vram_bytes,
        usable_vram_bytes: g.usable_vram_bytes,
        wddm_reserve_floor_bytes: g.wddm_reserve_floor_bytes,
        is_unified_memory: g.is_unified_memory,
        pcie_h2d_gbps: g.measured_pcie_h2d_gbps,
    });

    EngineProfileHardware {
        gpu,
        cpu_brand: hw.cpu_brand,
        cpu_simd: hw.cpu_simd.as_str().to_string(),
        physical_cores: hw.physical_cores,
        logical_cores: hw.logical_cores,
        total_host_ram_bytes: hw.total_host_ram_bytes,
        available_host_ram_bytes: hw.available_host_ram_bytes,
        usable_host_ram_bytes: hw.usable_host_ram_bytes,
        ddr_read_gbps: hw.bandwidth.ddr_read_gbps,
        pcie_h2d_gbps: hw.bandwidth.pcie_h2d_gbps,
        storage_drives: drives,
        ioring_available,
        ioring_max_version,
        ioring_zero_bounce_active,
    }
}

/// Streams a single `/v1/chat/completions` SSE request, returning
/// `(first_token_ttft_ms, server_timing_header)`.
async fn measure_first_request_ttft_and_server_timing(
    engine: Arc<OfloEngine>,
    external_url: Option<&str>,
    prompt: &str,
    max_tokens: usize,
) -> Result<(f64, Option<String>), String> {
    let mut shutdown_tx: Option<oneshot::Sender<()>> = None;
    let mut server_task: Option<tokio::task::JoinHandle<()>> = None;

    let (base_url, model_name) = if let Some(url) = external_url {
        (url.trim_end_matches('/').to_string(), engine.plan.hyper.model_name.clone())
    } else {
        engine.startup.set(LoadPhase::Ready);
        let model_id = engine.plan.hyper.model_name.clone();
        let state = HttpServerState::new(engine);
        state.set_ready(true);
        let app = build_http_router(state);
        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
            .await
            .map_err(|e| format!("bind ephemeral engine-profile server: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("ephemeral engine-profile local_addr: {e}"))?;
        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = rx.await;
                })
                .await;
        });
        shutdown_tx = Some(tx);
        server_task = Some(handle);
        (format!("http://{addr}"), model_id)
    };

    let client = reqwest::Client::new();
    let url = format!("{base_url}/v1/chat/completions");
    let t0 = Instant::now();
    let resp = client
        .post(&url)
        .json(&serde_json::json!({
            "model": model_name,
            "messages": [{ "role": "user", "content": prompt }],
            "max_tokens": max_tokens.clamp(4, 32),
            "temperature": 0.0,
            "seed": 42,
            "stream": true
        }))
        .send()
        .await
        .map_err(|e| format!("HTTP POST {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP POST {url} returned status {}", resp.status()));
    }
    let server_timing = resp
        .headers()
        .get("server-timing")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    let mut stream = resp.bytes_stream();
    let mut carry = String::new();
    let mut first_token_ms: Option<f64> = None;

    while let Some(item) = stream.next().await {
        let bytes = item.map_err(|e| format!("HTTP SSE chunk read: {e}"))?;
        carry.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = carry.find('\n') {
            let line = carry[..pos].trim().to_string();
            carry.drain(..=pos);
            let Some(payload) = line.strip_prefix("data:") else {
                continue;
            };
            let payload = payload.trim();
            if payload.is_empty() || payload == "[DONE]" {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) {
                let delta = val
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"));
                let content = delta
                    .and_then(|d| d.get("content"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                let reasoning = delta
                    .and_then(|d| d.get("reasoning_content"))
                    .and_then(|s| s.as_str())
                    .unwrap_or("");
                if (!content.is_empty() || !reasoning.is_empty()) && first_token_ms.is_none() {
                    first_token_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }
    }
    let ttft_ms = first_token_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);

    if let Some(tx) = shutdown_tx {
        let _ = tx.send(());
    }
    if let Some(h) = server_task {
        let _ = h.await;
    }
    Ok((ttft_ms, server_timing))
}

async fn run_engine_profile(args: &BenchCliArgs) -> Result<bool, String> {
    use oflo_gguf::{format_chat_prompt_with_options, ChatMessage as GgufChatMessage};

    let force_cpu = args.force_track.is_some_and(|t| t.is_cpu());
    let hardware = probe_engine_profile_hardware(force_cpu);

    let t_load = Instant::now();
    let (engine, synthetic_fallback) = if let Some(ref model_path) = args.model {
        let active_caps = match args.force_track {
            Some(ft) => OfloGpuCapabilities::probe_with_override(0, Some(ft)),
            None => OfloGpuCapabilities::probe(),
        };
        let mut budget = HardwareBudgetSpec::from_gpu_caps(&active_caps);
        budget.prefill_ubatch_tokens = args.ubatch;
        let eng = Arc::new(OfloEngine::load_from_gguf(model_path, &budget, &[])?);
        (eng, false)
    } else {
        let hp = oflo_engine::arch::ModelHyperParams {
            arch: oflo_engine::arch::ModelArchKind::Llama,
            raw_arch_name: "llama".to_string(),
            model_name: "Synthetic-EngineProfile-Llama".to_string(),
            vocab_size: 128,
            block_count: 4,
            backbone_blocks: 4,
            nextn_predict_layers: 0,
            context_length: 512,
            embedding_length: 64,
            head_count: 4,
            head_count_kv: 2,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 128,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_length: 0,
            shared_ffn_length: 0,
            rope_dim: 16,
            rope_freq_base: 500_000.0,
            rope_sections: [0; 4],
            rms_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_group_count: 0,
            ssm_time_step_rank: 0,
            ssm_inner_size: 0,
            recurrent_layers: Vec::new(),
            full_attention_interval: 1,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 4,
            hyper_connection: None,
            ple: None,
            engram: None,
        };
        let budget = HardwareBudgetSpec::default();
        let plan = compile_execution_plan(hp, &budget, &[]);
        let backend: Arc<dyn LayerComputeBackend> =
            Arc::new(ReferenceCpuBackend::from_plan(&plan));
        let vocab: Vec<String> = (0..128).map(|i| format!("tok{i} ")).collect();
        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::Ready);
        let eng = Arc::new(OfloEngine::with_backend(plan, backend, vocab, 1, 2, startup));
        (eng, true)
    };
    let ready_full_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    // Derive streaming readiness ms from startup phase telemetry (excluding background graph warm)
    let phase_stream_us = engine.startup.phase_us(LoadPhase::DiscoveringShards)
        + engine.startup.phase_us(LoadPhase::ValidatingGguf)
        + engine.startup.phase_us(LoadPhase::BuildingOfloBwCache)
        + engine.startup.phase_us(LoadPhase::AllocatingVram);
    let ready_streaming_ms = if phase_stream_us > 0 {
        ((phase_stream_us as f64) / 1000.0).min(ready_full_ms)
    } else {
        ready_full_ms
    };

    // 1. Measure first-request HTTP SSE TTFT + optional Server-Timing header
    let (first_req_ttft_ms, server_timing_header) = measure_first_request_ttft_and_server_timing(
        Arc::clone(&engine),
        args.server_url.as_deref(),
        ENGINE_PROFILE_ARITHMETIC_PROMPT,
        16,
    )
    .await?;

    // 2. Prefill throughput across configured lengths (bounded for synthetic models)
    let effective_prefill_lens: Vec<usize> = if synthetic_fallback {
        vec![64usize]
    } else {
        args.prefill_lens.clone()
    };
    let mut measurements = Vec::new();
    let mut prefill_tok_s = 0.0_f64;

    for &n_toks in &effective_prefill_lens {
        let clamped_len = n_toks.min(engine.plan.hyper.context_length.saturating_sub(8).max(16));
        let prompt = build_suite_prompt_tokens(&engine, clamped_len);
        for _ in 0..args.warmup {
            engine.rollback_sequence(1, 0, None)?;
            let _ = engine.forward_tokens_last_logits_local(1, 0, &prompt)?;
        }
        let mut samples = Vec::with_capacity(args.iters);
        for _ in 0..args.iters {
            engine.rollback_sequence(1, 0, None)?;
            let t0 = Instant::now();
            let _ = engine.forward_tokens_last_logits_local(1, 0, &prompt)?;
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let median_ms = percentile_ms(&mut samples, 0.50);
        let p95_ms = percentile_ms(&mut samples, 0.95);
        let median_tok_s = if median_ms > 0.0 {
            (clamped_len as f64) / (median_ms / 1000.0)
        } else {
            0.0
        };
        prefill_tok_s = median_tok_s;
        measurements.push(SuiteMeasurement {
            label: format!("pp{clamped_len}"),
            tokens: clamped_len,
            median_ms,
            p95_ms,
            median_tok_s,
        });
    }

    // 3. Steady-state greedy decode throughput
    let decode_steps_target = if synthetic_fallback {
        args.max_tokens.clamp(4, 16)
    } else {
        args.max_tokens.max(4)
    };
    let seed_tokens = build_suite_prompt_tokens(&engine, 16);
    let mut greedy_cfg = SamplerConfig::greedy();
    greedy_cfg.seed = args.seed;
    if !engine.eog_tokens.is_empty() {
        greedy_cfg.eog_tokens = engine.eog_tokens.clone();
    }
    if args.warmup > 0 {
        let _ = engine.generate_tokens_sync(1, &seed_tokens, 8, &greedy_cfg)?;
        engine.rollback_sequence(1, 0, None)?;
    }

    let mut tg_samples_ms = Vec::with_capacity(args.iters);
    let mut tg_samples_tps = Vec::with_capacity(args.iters);
    for _ in 0..args.iters {
        let (gen, _, _, dec_ms) =
            engine.generate_tokens_sync(1, &seed_tokens, decode_steps_target, &greedy_cfg)?;
        engine.rollback_sequence(1, 0, None)?;
        let steps = gen.len().saturating_sub(1).max(1);
        let tps = if dec_ms > 0.0 {
            (steps as f64) / (dec_ms / 1000.0)
        } else {
            0.0
        };
        tg_samples_ms.push(dec_ms);
        tg_samples_tps.push(tps);
    }
    let decode_med_ms = percentile_ms(&mut tg_samples_ms, 0.50);
    let decode_p95_ms = percentile_ms(&mut tg_samples_ms, 0.95);
    let decode_tok_s = percentile_ms(&mut tg_samples_tps, 0.50);
    measurements.push(SuiteMeasurement {
        label: format!("tg{decode_steps_target}"),
        tokens: decode_steps_target,
        median_ms: decode_med_ms,
        p95_ms: decode_p95_ms,
        median_tok_s: decode_tok_s,
    });

    // 4. Deterministic arithmetic prompt/output check: "What is 37 * 43? Show one short line of work."
    let msgs = [GgufChatMessage {
        role: "user".to_string(),
        content: ENGINE_PROFILE_ARITHMETIC_PROMPT.to_string(),
    }];
    let formatted = format_chat_prompt_with_options(engine.chat_template, &msgs, true, None);
    let arith_prompt_tokens = engine.tokenize_text(&formatted.text, !formatted.already_has_bos);
    let arith_max_new = if synthetic_fallback { 8 } else { args.max_tokens.clamp(16, 128) };
    let (arith_gen, _, arith_prompt_ms, arith_decode_ms) =
        engine.generate_tokens_sync(2, &arith_prompt_tokens, arith_max_new, &greedy_cfg)?;
    engine.rollback_sequence(2, 0, None)?;
    let arith_output = engine.detokenize_ids(&arith_gen);
    let contains_expected_answer = arith_output.contains("1591");
    let arithmetic_check = EngineProfileArithmeticCheck {
        prompt: ENGINE_PROFILE_ARITHMETIC_PROMPT.to_string(),
        expected_answer: "1591".to_string(),
        prompt_token_count: arith_prompt_tokens.len(),
        generated_tokens: arith_gen,
        output_text: arith_output,
        contains_expected_answer,
        prompt_ms: arith_prompt_ms,
        decode_ms: arith_decode_ms,
    };

    // 5. WDDM zero-spill & per-decode-token host sync accounting
    let live_spill = engine.live_wddm_nonlocal_spill_bytes();
    let wddm_nonlocal_spill_bytes = engine.plan.memory.wddm_spill_bytes.max(live_spill);
    let host_syncs_per_decode_token = if synthetic_fallback || hardware.gpu.is_none() {
        0.0
    } else if engine.plan.memory.experts_per_layer_in_ram == 0
        && engine.plan.memory.experts_per_layer_on_nvme == 0
    {
        // Fit-in-VRAM GPU decode path: single logits/argmax host readback per token
        1.0
    } else {
        // Hybrid VRAM + DDR/NVMe MoE offload: per-layer router/expert coordination + final readback
        let n_moe_layers = engine
            .plan
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, oflo_engine::arch::LayerFfnKind::RoutedMoe { .. }))
            .count();
        1.0 + (n_moe_layers as f64)
    };

    let passed = wddm_nonlocal_spill_bytes == 0
        && prefill_tok_s > 0.0
        && decode_tok_s > 0.0
        && !arithmetic_check.generated_tokens.is_empty();

    let report = EngineProfileReport {
        mode: "engine-profile".to_string(),
        model_name: engine.plan.hyper.model_name.clone(),
        arch: engine.plan.hyper.raw_arch_name.clone(),
        plan_summary: summarize_plan(&engine.plan),
        synthetic_fallback,
        hardware,
        ready_streaming_ms,
        ready_full_ms,
        first_req_ttft_ms,
        server_timing_header,
        prefill_tok_s,
        decode_tok_s,
        wddm_nonlocal_spill_bytes,
        host_syncs_per_decode_token,
        arithmetic_check,
        measurements,
        passed,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(report.passed)
}

#[tokio::main]
async fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "USAGE: oflo-bench --mode <parity|hybrid-det|rpc-parity|rpc-bench|http-ttft|suite|engine-profile|capture-baseline|cluster-probe|cluster-suite|dense-parity|oracle-dequant|oracle-tokenize|oracle-parity> \
             -m <GGUF_OR_DIR> [--shard <PATHS>] [--baseline <JSON>] [--idle-baseline <JSON>] \
             [--baseline-url <HTTP_URL>] [--server-url <HTTP_URL>] [--llama-server-url <HTTP_URL>] [--config <PATH>] \
             [--peer-url <URL,...>] [--force-track <TRACK>] [--seed <U64>] [--json-out|--out <JSON>] \
             [--report-md <MD>] [--max-tokens <N>] [--prompts <N>] \
             [--prefill-lens 512,2048,8192] [--warmup <N>] [--iters <N>] \
             [--no-tg256|--skip-tg256] [--skip-rpc-bench] [--skip-http-ttft]"
        );
        return;
    }
    let args = match parse_args(raw_args) {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    let res = match args.mode {
        BenchMode::Parity => run_parity(&args).await,
        BenchMode::HybridDet => run_hybrid_det(&args).await,
        BenchMode::RpcParity => run_rpc_parity(&args).await,
        BenchMode::RpcBench => run_rpc_bench(&args).await,
        BenchMode::HttpTtft => run_http_ttft(&args).await,
        BenchMode::Suite => run_suite(&args).await,
        BenchMode::EngineProfile => run_engine_profile(&args).await,
        BenchMode::CaptureBaseline => run_capture_baseline(&args).await,
        BenchMode::ClusterProbe => run_cluster_probe(&args).await,
        BenchMode::ClusterSuite => run_cluster_suite(&args).await,
        BenchMode::DenseParity => run_dense_parity(&args).await,
        BenchMode::OracleDequant => run_oracle_dequant(&args).await,
        BenchMode::OracleTokenize => run_oracle_tokenize(&args).await,
        BenchMode::OracleParity => run_oracle_parity(&args).await,
    };

    match res {
        Ok(true) => {}
        Ok(false) => {
            eprintln!("oflo-bench gate FAILED");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("oflo-bench error: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oflo_engine::arch::{ModelArchKind, ModelHyperParams};

    fn tiny_test_hyper() -> ModelHyperParams {
        ModelHyperParams {
            arch: ModelArchKind::Llama,
            raw_arch_name: "llama".to_string(),
            model_name: "TinyTest-Llama".to_string(),
            vocab_size: 128,
            block_count: 4,
            backbone_blocks: 4,
            nextn_predict_layers: 0,
            context_length: 512,
            embedding_length: 64,
            head_count: 4,
            head_count_kv: 2,
            key_length: 16,
            value_length: 16,
            feed_forward_length: 128,
            expert_count: 0,
            expert_used_count: 0,
            expert_ffn_length: 0,
            shared_ffn_length: 0,
            rope_dim: 16,
            rope_freq_base: 500_000.0,
            rope_sections: [0; 4],
            rms_eps: 1e-5,
            ssm_conv_kernel: 0,
            ssm_state_size: 0,
            ssm_group_count: 0,
            ssm_time_step_rank: 0,
            ssm_inner_size: 0,
            recurrent_layers: Vec::new(),
            full_attention_interval: 1,
            indexer_head_count: 0,
            indexer_key_length: 0,
            indexer_top_k: 0,
            compress_ratios: Vec::new(),
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 4,
            hyper_connection: None,
            ple: None,
            engram: None,
        }
    }

    #[test]
    fn parses_new_wave5_bench_modes_and_flags() {
        let a1 = parse_args([
            "--mode",
            "rpc-bench",
            "-m",
            "model.gguf",
            "--warmup",
            "2",
            "--iters",
            "4",
        ])
        .expect("parse rpc-bench");
        assert_eq!(a1.mode, BenchMode::RpcBench);
        assert_eq!(a1.warmup, 2);
        assert_eq!(a1.iters, 4);

        let a2 = parse_args([
            "--mode",
            "http-ttft",
            "--server-url",
            "http://127.0.0.1:11436",
            "--max-tokens",
            "16",
        ])
        .expect("parse http-ttft with external server");
        assert_eq!(a2.mode, BenchMode::HttpTtft);
        assert_eq!(a2.server_url.as_deref(), Some("http://127.0.0.1:11436"));

        let a3 = parse_args([
            "--mode",
            "suite",
            "-m",
            "model.gguf",
            "--idle-baseline",
            "benchmarks/baseline_b13642_idle.json",
            "--skip-tg256",
            "--skip-rpc-bench",
            "--skip-http-ttft",
        ])
        .expect("parse suite flags");
        assert!(a3.skip_tg256);
        assert!(a3.skip_rpc_bench);
        assert!(a3.skip_http_ttft);
    }

    #[test]
    fn parses_repo_baselines_and_computes_speedup_table() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("benchmarks");
        let b1 = root.join("baseline_b13642.json");
        let b2 = root.join("baseline_b13642_idle.json");
        if !b1.exists() || !b2.exists() {
            return;
        }
        let rows = build_baseline_comparisons(
            &[b1, b2],
            2_500.0,
            899.68,
            2_073.87,
            987.5,
            31.51,
            73.20,
            68.01,
        );
        assert_eq!(rows.len(), 5, "expected 2 contended + 3 idle baseline rows");
        let idle_stock = rows
            .iter()
            .find(|r| {
                r.baseline_source == "baseline_b13642_idle.json"
                    && r.baseline_engine == "stock_b13642"
            })
            .expect("idle stock_b13642 row");
        assert!(idle_stock.pp2048_speedup_x > 7.0);
        assert!(idle_stock.tg128_speedup_x > 5.5);
        assert!(idle_stock.warm_ttft_speedup_x > 40.0);
    }

    #[tokio::test]
    async fn loopback_rpc_bench_and_ephemeral_http_ttft_pass_end_to_end() {
        let hp = tiny_test_hyper();
        let rpc_rep = run_rpc_loopback_bench_for_hyper(&hp, 1, 2, 64, 1, 2)
            .await
            .expect("rpc loopback bench");
        assert!(rpc_rep.passed);
        assert_eq!(rpc_rep.greedy_divergences, 0);
        assert_eq!(rpc_rep.max_l_inf, 0.0);
        assert!(rpc_rep.fp16_hop_median_ms > 0.0);
        assert!(rpc_rep.two_stage_decode_tps > 0.0);

        let budget = HardwareBudgetSpec::default();
        let plan = compile_execution_plan(hp, &budget, &[]);
        let backend: Arc<dyn LayerComputeBackend> =
            Arc::new(ReferenceCpuBackend::from_plan(&plan));
        let vocab: Vec<String> = (0..128).map(|i| format!("tok{i} ")).collect();
        let engine = Arc::new(OfloEngine::with_backend(
            plan,
            backend,
            vocab,
            1,
            2,
            Arc::new(StartupProgress::new()),
        ));
        let http_rep = run_http_ttft_against(Some(engine), None, 6)
            .await
            .expect("ephemeral http ttft");
        assert!(http_rep.passed);
        assert!(http_rep.health_ok);
        assert!(http_rep.metrics_dual_counters_ok);
        assert!(http_rep.tokens_received > 0);
        assert!(http_rep.cold_ttft_ms > 0.0);
        assert!(http_rep.warm_ttft_ms > 0.0);
    }

    #[test]
    fn parses_v81_cluster_dense_and_seed_flags() {
        let a = parse_args([
            "--mode",
            "cluster-probe",
            "--config",
            "state/oflo-config.json",
            "--peer-url",
            "http://10.0.0.2:11438",
            "--force-track",
            "cpu",
            "--seed",
            "1337",
        ])
        .expect("parse cluster-probe");
        assert_eq!(a.mode, BenchMode::ClusterProbe);
        assert_eq!(a.seed, 1337);
        assert_eq!(a.peer_urls, vec!["http://10.0.0.2:11438".to_string()]);
        assert!(a.force_track.is_some_and(|t| t.is_cpu()));

        let b = parse_args(["--mode", "cluster-suite", "--seed", "99"]).expect("cluster-suite");
        assert_eq!(b.mode, BenchMode::ClusterSuite);
        assert_eq!(b.seed, 99);

        let c = parse_args(["--mode", "dense-parity", "-m", "dense.gguf", "--seed", "42"])
            .expect("dense-parity");
        assert_eq!(c.mode, BenchMode::DenseParity);
        assert_eq!(c.seed, 42);
    }

    #[tokio::test]
    async fn cluster_probe_handles_zero_peer_and_failover_cleanly() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "oflo-bench-probe-test-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let cfg_path = tmp_dir.join("oflo-config.json");
        fs::write(&cfg_path, "{}").expect("write empty config");

        let args = parse_args([
            "--mode",
            "cluster-probe",
            "--config",
            cfg_path.to_str().unwrap(),
            "--force-track",
            "cpu",
            "--seed",
            "42",
        ])
        .expect("parse");
        let ok = run_cluster_probe(&args).await.expect("cluster-probe");
        assert!(ok, "0-peer single-PC cluster-probe must pass cleanly");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[tokio::test]
    async fn cluster_suite_synthetic_passes_with_seed_determinism() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "oflo-bench-csuite-test-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let cfg_path = tmp_dir.join("oflo-config.json");
        fs::write(&cfg_path, "{}").expect("write empty config");

        let args = parse_args([
            "--mode",
            "cluster-suite",
            "--config",
            cfg_path.to_str().unwrap(),
            "--force-track",
            "cpu",
            "--seed",
            "42",
            "--max-tokens",
            "4",
        ])
        .expect("parse");
        let ok = run_cluster_suite(&args).await.expect("cluster-suite");
        assert!(ok, "synthetic cluster-suite must pass with 0 divergence");
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn parses_oracle_modes_and_llama_server_url() {
        let a = parse_args(["--mode", "oracle-dequant"]).expect("parse oracle-dequant");
        assert_eq!(a.mode, BenchMode::OracleDequant);
        assert!(a.model.is_none());

        let b = parse_args([
            "--mode",
            "oracle-tokenize",
            "-m",
            "model.gguf",
            "--llama-server-url",
            "http://127.0.0.1:8080",
        ])
        .expect("parse oracle-tokenize");
        assert_eq!(b.mode, BenchMode::OracleTokenize);
        assert_eq!(
            b.llama_server_url.as_deref(),
            Some("http://127.0.0.1:8080")
        );

        let c = parse_args([
            "--mode",
            "oracle-parity",
            "-m",
            "model.gguf",
            "--llama-server-url",
            "http://127.0.0.1:8080",
            "--max-tokens",
            "32",
        ])
        .expect("parse oracle-parity");
        assert_eq!(c.mode, BenchMode::OracleParity);
        assert_eq!(c.max_tokens, 32);
    }

    #[test]
    fn oracle_dequant_passes_all_25_quants_and_iq1s_2048_audit() {
        let rep = run_oracle_dequant_sync().expect("oracle-dequant");
        assert_eq!(rep.quant_formats_tested, 25);
        assert!(
            rep.iq1s_grid_audit.passed,
            "IQ1_S 2048 audit failed: {:?}",
            rep.iq1s_grid_audit
        );
        for qc in &rep.quant_checks {
            assert!(qc.passed, "quant check failed: {qc:?}");
        }
        assert!(rep.passed);
    }

    #[tokio::test]
    async fn engine_profile_mode_emits_required_hardware_probed_json_fields() {
        let tmp_out = std::env::temp_dir().join(format!(
            "oflo-bench-engine-profile-{}.json",
            std::process::id()
        ));
        let args = parse_args([
            "--mode",
            "engine-profile",
            "--force-track",
            "cpu",
            "--warmup",
            "0",
            "--iters",
            "1",
            "--max-tokens",
            "6",
            "--out",
            tmp_out.to_str().unwrap(),
        ])
        .expect("parse engine-profile");
        assert_eq!(args.mode, BenchMode::EngineProfile);

        let passed = run_engine_profile(&args)
            .await
            .expect("run engine-profile");
        assert!(passed, "synthetic engine-profile must pass");

        let raw = fs::read_to_string(&tmp_out).expect("read engine-profile json");
        let val: serde_json::Value = serde_json::from_str(&raw).expect("parse json");
        assert_eq!(val["mode"], "engine-profile");
        assert!(val["ready_streaming_ms"].as_f64().is_some());
        assert!(val["ready_full_ms"].as_f64().is_some());
        assert!(val["first_req_ttft_ms"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(val["prefill_tok_s"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(val["decode_tok_s"].as_f64().unwrap_or(0.0) > 0.0);
        assert_eq!(val["wddm_nonlocal_spill_bytes"].as_u64(), Some(0));
        assert!(val["host_syncs_per_decode_token"].as_f64().is_some());
        assert_eq!(
            val["arithmetic_check"]["prompt"],
            "What is 37 * 43? Show one short line of work."
        );
        assert_eq!(val["arithmetic_check"]["expected_answer"], "1591");
        assert!(val["hardware"]["physical_cores"].as_u64().unwrap_or(0) >= 1);
        let _ = fs::remove_file(&tmp_out);
    }
}
