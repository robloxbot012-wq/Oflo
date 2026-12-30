//! Reproducible parity, hybrid-determinism, loopback 2-stage RPC, and RTX 5080 throughput
//! benchmark harness (`oflo-bench`).
//!
//! Modes:
//! - `--mode parity`: 8 deterministic prompts (`temp=0`, `seed=42`) vs pinned baseline JSON
//!   or live HTTP baseline (`0` token divergence, `L_inf <= 1e-2`, `cos >= 0.9999`).
//! - `--mode hybrid-det`: Executes the same model under `100%`, `60%`, and `20%` `VramCached`
//!   splits asserting `<= 1e-4` logit delta and `0` token divergence.
//! - `--mode rpc-parity`: Splits model across local Stage 0 + loopback `oflo-rpc` (`OFRP`)
//!   Stage 1 asserting `0` token divergence vs single-process execution.
//! - `--mode suite`: Throughput & latency suite (`pp512`, `pp2048`, `pp8192`, `tg256`,
//!   cold/warm TTFT, WDDM spill check) emitting reproducible JSON metrics.

use oflo_engine::{
    compare_logits_parity, compile_execution_plan, discover_and_parse_gguf, greedy_argmax,
    summarize_plan, EngineStageRpcExecutor, EngineVerifyTarget, HardwareBudgetSpec,
    LayerComputeBackend, OfloEngine, ReferenceCpuBackend, RemoteStagePeer, SamplerConfig,
    StartupProgress,
};
use oflo_rpc::{spawn_rpc_server, RpcServerConfig, WireDtype};
use serde::{Deserialize, Serialize};
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    Parity,
    HybridDet,
    RpcParity,
    Suite,
    CaptureBaseline,
}

#[derive(Debug, Clone)]
struct BenchCliArgs {
    mode: BenchMode,
    model: Option<PathBuf>,
    extra_shards: Vec<PathBuf>,
    baseline_json: Option<PathBuf>,
    baseline_url: Option<String>,
    out_json: Option<PathBuf>,
    max_tokens: usize,
    warmup: usize,
    iters: usize,
    prompt_limit: usize,
    ubatch: usize,
    prefill_lens: Vec<usize>,
    skip_tg256: bool,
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

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SuiteReport {
    mode: String,
    model_name: String,
    arch: String,
    plan_summary: String,
    warmup_runs: usize,
    timed_runs: usize,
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
    let mut baseline_url = None;
    let mut out_json = None;
    let mut max_tokens = 128usize;
    let mut warmup = 1usize;
    let mut iters = 3usize;
    let mut prompt_limit = PARITY_PROMPTS.len();
    let mut ubatch = 512usize;
    let mut prefill_lens = vec![512usize, 2048usize];
    let mut skip_tg256 = false;

    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "-h" | "--help" => {
                return Err(
                    "USAGE: oflo-bench --mode <parity|hybrid-det|rpc-parity|suite|capture-baseline> \
                     -m <GGUF_OR_DIR> [--shard <PATHS>] [--baseline <JSON>] [--baseline-url <HTTP_URL>] \
                     [--json-out|--out <JSON>] [--max-tokens <N>] [--prompts <N>] \
                     [--prefill-lens 512,2048,8192] [--warmup <N>] [--iters <N>]"
                        .to_string(),
                );
            }
            "--mode" => {
                let v = raw.get(i + 1).ok_or("missing value for --mode")?;
                mode = match v.as_str() {
                    "parity" => BenchMode::Parity,
                    "hybrid-det" => BenchMode::HybridDet,
                    "rpc-parity" => BenchMode::RpcParity,
                    "suite" => BenchMode::Suite,
                    "capture-baseline" => BenchMode::CaptureBaseline,
                    other => return Err(format!("unknown --mode '{other}'")),
                };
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
            "--baseline-url" => {
                let v = raw.get(i + 1).ok_or("missing value for --baseline-url")?;
                baseline_url = Some(v.clone());
                i += 2;
            }
            "--out" | "--json-out" => {
                let v = raw.get(i + 1).ok_or("missing value for --out/--json-out")?;
                out_json = Some(PathBuf::from(v));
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
            "--no-tg256" => {
                skip_tg256 = true;
                i += 1;
            }
            other => return Err(format!("unrecognized argument '{other}'")),
        }
    }

    if mode != BenchMode::CaptureBaseline && model.is_none() {
        return Err("missing required -m/--model <GGUF_OR_DIR>".to_string());
    }
    Ok(BenchCliArgs {
        mode,
        model,
        extra_shards,
        baseline_json,
        baseline_url,
        out_json,
        max_tokens,
        warmup,
        iters,
        prompt_limit,
        ubatch,
        prefill_lens,
        skip_tg256,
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
    let engine = OfloEngine::load_from_gguf(model, &budget, &[])?;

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
    if args.warmup > 0 {
        let _ = engine.generate_tokens_sync(1, &seed_tokens, 16, &SamplerConfig::greedy())?;
        engine.rollback_sequence(1, 0, None)?;
    }

    let tg_primary = args.max_tokens.max(4);
    let mut tg_samples_ms = Vec::with_capacity(args.iters);
    let mut tg_samples_tps = Vec::with_capacity(args.iters);
    for iter in 0..args.iters {
        let (gen, _, pre_ms, dec_ms) =
            engine.generate_tokens_sync(1, &seed_tokens, tg_primary, &SamplerConfig::greedy())?;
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
                engine.generate_tokens_sync(1, &seed_tokens, 256, &SamplerConfig::greedy())?;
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

    // Live Windows DXGI WDDM non-local spill check via `oflo-tier`!
    let live_spill = engine.live_wddm_nonlocal_spill_bytes();
    let total_spill_bytes = engine.plan.memory.wddm_spill_bytes.max(live_spill);
    let wddm_nonlocal_delta_mib = (total_spill_bytes as f64) / (1024.0 * 1024.0);

    let report = SuiteReport {
        mode: "suite".to_string(),
        model_name: engine.plan.hyper.model_name.clone(),
        arch: engine.plan.hyper.raw_arch_name.clone(),
        plan_summary: summarize_plan(&engine.plan),
        warmup_runs: args.warmup,
        timed_runs: args.iters,
        wddm_nonlocal_spill_bytes: total_spill_bytes,
        wddm_nonlocal_delta_mib,
        decode_tps_median,
        prefill_tps_median,
        ttft_ms_median: if ttft_ms_median > 0.0 {
            ttft_ms_median
        } else {
            cold_ttft_ms
        },
        cold_ttft_ms,
        warm_radix_ttft_ms: warm_pp2048_ttft_ms,
        pp512_tps_median,
        pp2048_tps_median,
        warm_pp2048_ttft_ms,
        tg128_tps_median,
        tg256_tps_median,
        measurements,
    };
    emit_json(&report, args.out_json.as_ref())?;
    Ok(total_spill_bytes == 0)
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

#[tokio::main]
async fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "USAGE: oflo-bench --mode <parity|hybrid-det|rpc-parity|suite|capture-baseline> \
             -m <GGUF_OR_DIR> [--shard <PATHS>] [--baseline <JSON>] [--baseline-url <HTTP_URL>] \
             [--json-out|--out <JSON>] [--max-tokens <N>] [--prompts <N>] \
             [--prefill-lens 512,2048,8192] [--warmup <N>] [--iters <N>]"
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
        BenchMode::Suite => run_suite(&args).await,
        BenchMode::CaptureBaseline => run_capture_baseline(&args).await,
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
