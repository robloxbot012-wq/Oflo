//! Unified Oflo v8 static-graph forward execution runtime (`forward`).
//!
//! Coordinates:
//! - 1-sweep layer-pipelined chunked prefill (`ubatch 2048..4096`) + pre-Layer-0 async PLE/Engram
//!   batch prefetch + Radix Prefix Tree KV/SSM reuse.
//! - Canonical ascending `expert_id` FP32 hybrid GPU+CPU MoE reduction guaranteeing `<= 1e-4`
//!   logit determinism across `100% / 60% / 20%` VRAM cache splits.
//! - `O(1)` KV + CoW Gated DeltaNet SSM rollback for lossless speculative decoding (`spec_mtp`,
//!   `spec_ngram`, and in-process `VerifyBackend`).
//! - 2-stage local + loopback/LAN `oflo-rpc` (`OFRP`) execution implementing `oflo_rpc::StageExecutor`
//!   so `oflo-bench --mode rpc-parity` proves `0` token divergence across network hops.

use crate::arch::{
    apply_rope_neox_f32, deepseek, qwen4exp, rms_norm_f32, sigmoid_f32, silu_f32,
    softmax_inplace_f32, softplus_f32, topk_router_canonical_f32, CompiledLayerSpec, LayerFfnKind,
    LayerMixerKind,
};
use crate::graph_compile::{
    compile_execution_plan, CompiledExecutionPlan, HardwareBudgetSpec, RemoteStagePeer,
    StagePlacement,
};
use crate::http_server::{
    ChatMessage, EngineTelemetry, GenerationEvent, GenerationRequest, HttpEngineBackend,
};
use crate::sampler::{
    greedy_argmax, sample_token_with_scratch, ActiveSamplerState, SamplerConfig, SamplerScratch,
};
use crate::spec_mtp::{AdaptiveMtpController, MtpConfig};
use crate::spec_ngram::{NgramConfig, NgramDrafter};
use crate::startup::{
    discover_and_parse_gguf, DiscoveredGgufModel, GgufTensorMeta, LoadPhase, StartupProgress,
};
use crate::verify_adapter::{
    compute_tokenizer_sha256, EngineVerifyTarget, VerifyTokenizerFingerprint,
};
use oflo_bw::{LookupTableSpec, NvmeDirectReader, PleEngramPrefetcher};
use oflo_cpu::{
    bf16_to_f32, dequant_iq4nl_row, detect_cpu_features, e8m0_to_f32_half, f16_to_f32,
    fp8_e4m3_to_f32, gemv_matrix, repack_raw_gguf_to_tile128, CpuExpertTask, ExpertWeightsView,
    HybridMoeExecutor, QuantFormat, SpinPool, WeightLayout, IQ4NL_KVALUES, MXFP4_KVALUES,
};
use oflo_cuda::{
    abi::OFLO_CACHE_MISS_SENTINEL, mailbox::MailboxRequestInline, CudaContext, CudaDeviceBuffer,
    CudaDevicePtr, CudaEvent, CudaMailbox, KernelDispatcher, KernelLibrary, OfloActivationDtype,
    OfloFlashAttnDesc, OfloGemmDesc, OfloGemvDesc, OfloKvDtype, OfloMoeExpertDesc,
    OfloQuantFormat, OfloRoPeMode, OfloWeightLayout, PinnedHostBuffer, StreamSet,
};
use oflo_gguf::{
    format_chat_prompt, ChatMessage as GgufChatMessage, ChatTemplateKind, GgufTokenizer,
    StreamingUtf8Detokenizer,
};
use oflo_kv::{
    DevicePtr, HostMemoryBackend, KvDeviceBackend, KvDtype, KvError, MlaCache, MlaConfig, MlaDtype,
    PagedKvConfig, PagedKvPool, RadixPrefixTree, SeqId, SsmLayerSpec, SsmSnapshotRing,
    SsmStateDtype, StreamHandle,
};
use oflo_rpc::{
    decode_activations, encode_activations, flags, CheckpointSsmPayload, KvRollbackPayload,
    LoadPlanRequest, LoadPlanResponse, OfloRpcClient, OpKind, RpcErrorCode, RpcStageFrameHeader,
    StageExecutor,
};
use oflo_tensor::{
    decay_crf_score, should_admit_vram_promotion, ExpertKey, QuantFormat as TensorQuantFormat,
    TensorFileSpan, VramAllocationKind, WddmVramBudget,
};
use oflo_tier::{
    build_union_batch_plan, MoeCacheConfig, MoeExpertCache, OnlineSplitController, WddmBudgetGuard,
    MIB,
};
use rand::SeedableRng;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

struct StageProfile {
    enabled: bool,
    ple_ns: AtomicU64,
    hc_ns: AtomicU64,
    mixer_ns: AtomicU64,
    router_ns: AtomicU64,
    moe_admit_ns: AtomicU64,
    moe_cpu_load_ns: AtomicU64,
    moe_gpu_ns: AtomicU64,
    moe_cpu_ns: AtomicU64,
    shexp_ns: AtomicU64,
    lm_head_ns: AtomicU64,
    gpu_exp_calls: AtomicU64,
    cpu_exp_calls: AtomicU64,
}

static STAGE_PROF: OnceLock<StageProfile> = OnceLock::new();

#[inline]
fn prof() -> &'static StageProfile {
    STAGE_PROF.get_or_init(|| StageProfile {
        enabled: std::env::var("OFLO_PROFILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false),
        ple_ns: AtomicU64::new(0),
        hc_ns: AtomicU64::new(0),
        mixer_ns: AtomicU64::new(0),
        router_ns: AtomicU64::new(0),
        moe_admit_ns: AtomicU64::new(0),
        moe_cpu_load_ns: AtomicU64::new(0),
        moe_gpu_ns: AtomicU64::new(0),
        moe_cpu_ns: AtomicU64::new(0),
        shexp_ns: AtomicU64::new(0),
        lm_head_ns: AtomicU64::new(0),
        gpu_exp_calls: AtomicU64::new(0),
        cpu_exp_calls: AtomicU64::new(0),
    })
}

fn dump_and_reset_prof(tag: &str, tokens: usize, store: Option<&GgufWeightStore>) {
    let p = prof();
    if !p.enabled {
        return;
    }
    let ms = |a: &AtomicU64| (a.swap(0, Ordering::Relaxed) as f64) / 1e6;
    let ple = ms(&p.ple_ns);
    let hc = ms(&p.hc_ns);
    let mix = ms(&p.mixer_ns);
    let rtr = ms(&p.router_ns);
    let adm = ms(&p.moe_admit_ns);
    let cload = ms(&p.moe_cpu_load_ns);
    let mgpu = ms(&p.moe_gpu_ns);
    let mcpu = ms(&p.moe_cpu_ns);
    let shexp = ms(&p.shexp_ns);
    let lm = ms(&p.lm_head_ns);
    let g_e = p.gpu_exp_calls.swap(0, Ordering::Relaxed);
    let c_e = p.cpu_exp_calls.swap(0, Ordering::Relaxed);
    let (ch, cm, cb) = store
        .map(|s| {
            (
                s.expert_cache_hits.swap(0, Ordering::Relaxed),
                s.expert_cache_misses.swap(0, Ordering::Relaxed),
                s.expert_cache_bytes.load(Ordering::Relaxed) / (1024 * 1024),
            )
        })
        .unwrap_or((0, 0, 0));
    eprintln!(
        "[OFLO_PROFILE {tag} T={tokens}] ple={ple:.1}ms hc={hc:.1}ms mix={mix:.1}ms rtr={rtr:.1}ms adm={adm:.1}ms cload={cload:.1}ms mgpu={mgpu:.1}ms mcpu={mcpu:.1}ms shexp={shexp:.1}ms lm={lm:.1}ms | gpu_e={g_e} cpu_e={c_e} ddr_hit={ch} ddr_miss={cm} ddr_mib={cb}"
    );
}
use std::time::Instant;
use tokio::sync::mpsc;

/// Pluggable compute execution backend wired to `oflo-cuda` (`sm_120`/`sm_100`/`sm_8x`),
/// `oflo-cpu` (Zen 5 AVX-512), `oflo-bw` (`OfloTile128` + `IoRing`), and `oflo-tier` (WDDM guard).
pub trait LayerComputeBackend: Send + Sync {
    fn backend_label(&self) -> String;

    /// Embedding table lookup `[tokens.len(), stream_width]`.
    fn embed_tokens(&self, tokens: &[u32], stream_width: usize) -> Result<Vec<f32>, String>;

    /// Executes one transformer layer (`layer_spec`) across `batch_tokens` hidden states
    /// (`hidden.len() == batch_tokens * stream_width`) starting at `start_pos` for `seq_id`.
    ///
    /// Implementations MUST preserve canonical ascending `expert_id` FP32 accumulation across
    /// GPU hot/shared and CPU warm/cold experts regardless of `vram_cache_fraction`.
    #[allow(clippy::too_many_arguments)]
    fn forward_layer(
        &self,
        seq_id: u32,
        layer_spec: &CompiledLayerSpec,
        start_pos: usize,
        batch_tokens: usize,
        hidden: &mut [f32],
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        telemetry: &EngineTelemetry,
    ) -> Result<(), String>;

    /// Final normalization + LM head projection producing `[batch_tokens, vocab_size]` FP32 logits.
    fn lm_head_logits(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        stream_width: usize,
        vocab_size: usize,
    ) -> Result<Vec<f32>, String>;

    /// Captures an `O(1)` CoW snapshot of KV + DeltaNet SSM state for `seq_id`.
    fn checkpoint_seq(&self, seq_id: u32) -> Result<u16, String>;

    /// Restores KV + DeltaNet SSM state for `seq_id` to `new_kv_len` in `O(1)`.
    fn rollback_seq(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String>;

    /// Queries live Windows DXGI WDDM non-local (Shared GPU Memory) spill delta in bytes.
    fn live_wddm_nonlocal_spill_bytes(&self) -> u64 {
        0
    }
}

type RefKvMap = HashMap<(u32, usize), Vec<(Vec<f32>, Vec<f32>)>>;
type RefSsmSnapMap = HashMap<(u32, u16), HashMap<usize, Vec<f32>>>;

/// Deterministic canonical FP32 reference layer backend used for:
/// 1. End-to-end architectural self-tests (hybrid split determinism, CoW SSM rollback, loopback
///    2-stage `oflo-rpc` parity) before GPU weights are loaded.
/// 2. CPU-only verification environments where no CUDA GPU is attached.
pub struct ReferenceCpuBackend {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    /// Per-(seq, layer) KV cache storing `(k_vec, v_vec)` per token position.
    kv_cache: Mutex<RefKvMap>,
    /// Per-(seq, layer) recurrent DeltaNet state vector (`[hidden_dim]`) for exact CoW rollback.
    ssm_states: Mutex<HashMap<(u32, usize), Vec<f32>>>,
    /// CoW snapshot ring keyed by `(seq_id, slot_id) -> HashMap<layer_idx, Vec<f32>>`.
    ssm_snapshots: Mutex<RefSsmSnapMap>,
    next_slot: Mutex<u16>,
}

impl ReferenceCpuBackend {
    pub fn from_plan(plan: &CompiledExecutionPlan) -> Self {
        let hp = &plan.hyper;
        Self {
            vocab_size: hp.vocab_size,
            hidden_dim: hp.embedding_length,
            num_heads: hp.head_count.max(1),
            head_dim: hp.key_length.max(1),
            rope_dim: hp.rope_dim.min(hp.key_length),
            rope_freq_base: hp.rope_freq_base,
            rms_eps: hp.rms_eps,
            kv_cache: Mutex::new(HashMap::new()),
            ssm_states: Mutex::new(HashMap::new()),
            ssm_snapshots: Mutex::new(HashMap::new()),
            next_slot: Mutex::new(1),
        }
    }

    #[inline]
    fn det_weight(seed: u64, row: usize, col: usize) -> f32 {
        let x = seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((row as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            .wrapping_add((col as u64).wrapping_mul(0x94d0_49bb_1331_11eb));
        let z = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let bits = ((z ^ (z >> 27)) & 0xffff) as f32;
        (bits / 32768.0 - 1.0) * 0.05
    }
}

impl LayerComputeBackend for ReferenceCpuBackend {
    fn backend_label(&self) -> String {
        "reference-fp32-cpu".to_string()
    }

    fn embed_tokens(&self, tokens: &[u32], stream_width: usize) -> Result<Vec<f32>, String> {
        let mut out = vec![0.0_f32; tokens.len() * stream_width];
        for (t_idx, &tok) in tokens.iter().enumerate() {
            let row = &mut out[t_idx * stream_width..(t_idx + 1) * stream_width];
            for (c, slot) in row.iter_mut().enumerate() {
                *slot = Self::det_weight(0xE1B0, tok as usize, c);
            }
        }
        Ok(out)
    }

    fn forward_layer(
        &self,
        seq_id: u32,
        layer_spec: &CompiledLayerSpec,
        start_pos: usize,
        batch_tokens: usize,
        hidden: &mut [f32],
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        telemetry: &EngineTelemetry,
    ) -> Result<(), String> {
        let d = hidden.len() / batch_tokens.max(1);
        let norm_w = vec![1.0_f32; d];
        let mut normed = vec![0.0_f32; d];

        for tok_i in 0..batch_tokens {
            let pos = start_pos + tok_i;
            let h = &mut hidden[tok_i * d..(tok_i + 1) * d];
            rms_norm_f32(h, &norm_w, self.rms_eps, &mut normed);

            // Optional PLE injection on blk.1
            if layer_spec.has_ple_inject {
                if let Some(rows_per_tok) = ple_rows {
                    if let Some(rows) = rows_per_tok.get(tok_i) {
                        for (head_i, &row_id) in rows.iter().enumerate() {
                            let idx = (head_i * 17 + (row_id as usize)) % d;
                            normed[idx] += 0.01 * Self::det_weight(0x51E0, head_i, (row_id & 0xff) as usize);
                        }
                    }
                }
            }

            // Mixer step: Gated DeltaNet SSM vs GQA/MLA Attention.
            match &layer_spec.mixer {
                LayerMixerKind::GatedDeltaNetSsm { .. } => {
                    let mut ssm_map = self.ssm_states.lock().unwrap_or_else(|e| e.into_inner());
                    let state = ssm_map
                        .entry((seq_id, layer_spec.layer_idx))
                        .or_insert_with(|| vec![0.0_f32; d]);
                    let decay = 0.92_f32;
                    let beta = 0.15_f32;
                    for i in 0..d {
                        state[i] = state[i] * decay + beta * normed[i];
                        h[i] += silu_f32(state[i]) * 0.1;
                    }
                }
                LayerMixerKind::GqaAttention { .. } | LayerMixerKind::MlaAttention { .. } => {
                    let mut q = normed.clone();
                    let mut k = normed.clone();
                    let v = normed.clone();
                    let rope_d = self.rope_dim.min(d);
                    apply_rope_neox_f32(&mut q, 1, d, rope_d, pos, self.rope_freq_base);
                    apply_rope_neox_f32(&mut k, 1, d, rope_d, pos, self.rope_freq_base);

                    let mut kv_map = self.kv_cache.lock().unwrap_or_else(|e| e.into_inner());
                    let seq_kv = kv_map.entry((seq_id, layer_spec.layer_idx)).or_default();
                    if seq_kv.len() > pos {
                        seq_kv.truncate(pos);
                    }
                    seq_kv.push((k, v));

                    let scale = 1.0_f32 / (d as f32).sqrt();
                    let mut scores = Vec::with_capacity(seq_kv.len());
                    for (pk, _) in seq_kv.iter() {
                        let dot: f64 = q
                            .iter()
                            .zip(pk.iter())
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum();
                        scores.push((dot as f32) * scale);
                    }
                    softmax_inplace_f32(&mut scores);
                    for (i, h_val) in h.iter_mut().enumerate().take(d) {
                        let mut acc = 0.0_f64;
                        for (t, &w) in scores.iter().enumerate() {
                            acc += (w as f64) * (seq_kv[t].1[i] as f64);
                        }
                        *h_val += (acc as f32) * 0.1;
                    }
                }
            }

            // FFN / MoE step with canonical ascending expert_id FP32 accumulation.
            rms_norm_f32(h, &norm_w, self.rms_eps, &mut normed);
            match &layer_spec.ffn {
                LayerFfnKind::DenseSwiGlu { .. } => {
                    for i in 0..d {
                        let g = silu_f32(normed[i]);
                        let u = normed[(i + 1) % d];
                        h[i] += g * u * 0.05;
                    }
                }
                LayerFfnKind::RoutedMoe {
                    n_experts,
                    top_k,
                    norm_topk_prob,
                    ..
                } => {
                    let n_exp = (*n_experts).max(1);
                    let mut router_logits = vec![0.0_f32; n_exp];
                    for (e, slot) in router_logits.iter_mut().enumerate() {
                        let idx = (e + layer_spec.layer_idx * 7) % d;
                        *slot = normed[idx] + Self::det_weight(layer_spec.layer_idx as u64 + 1, e, 0);
                    }
                    // Strictly sorted by ascending expert_id!
                    let chosen = topk_router_canonical_f32(&router_logits, *top_k, *norm_topk_prob);
                    let vram_cutoff = ((n_exp as f32) * vram_cache_fraction.clamp(0.0, 1.0)).round() as usize;

                    // Compute each expert in canonical ascending expert_id order regardless of
                    // whether it was placed in VRAM cache (< vram_cutoff) or CPU RAM (>= vram_cutoff).
                    let mut expert_acc = vec![0.0_f64; d];
                    for (expert_id, weight) in chosen {
                        if expert_id < vram_cutoff {
                            telemetry.moe_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                        } else {
                            telemetry.moe_cache_misses_total.fetch_add(1, Ordering::Relaxed);
                        }
                        let w64 = weight as f64;
                        let shift = (expert_id * 13 + layer_spec.layer_idx) % d;
                        for i in 0..d {
                            let val = silu_f32(normed[(i + shift) % d]) as f64;
                            expert_acc[i] += w64 * val * 0.05;
                        }
                    }
                    // Shared expert + canonical FP32 merge
                    for i in 0..d {
                        let shared = (silu_f32(normed[i]) as f64) * 0.02;
                        h[i] += (expert_acc[i] + shared) as f32;
                    }
                }
            }
        }
        Ok(())
    }

    fn lm_head_logits(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        stream_width: usize,
        vocab_size: usize,
    ) -> Result<Vec<f32>, String> {
        let mut logits = vec![0.0_f32; batch_tokens * vocab_size];
        let proj_dims = stream_width.min(16);
        for t in 0..batch_tokens {
            let h = &hidden[t * stream_width..(t + 1) * stream_width];
            let out = &mut logits[t * vocab_size..(t + 1) * vocab_size];
            for (v, slot) in out.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for (c, &hv) in h.iter().take(proj_dims).enumerate() {
                    acc += (hv as f64) * (Self::det_weight(0x1111, v, c) as f64);
                }
                *slot = acc as f32;
            }
        }
        Ok(logits)
    }

    fn checkpoint_seq(&self, seq_id: u32) -> Result<u16, String> {
        let slot = {
            let mut next = self.next_slot.lock().unwrap_or_else(|e| e.into_inner());
            let s = *next;
            *next = next.wrapping_add(1).max(1);
            s
        };
        let ssm = self.ssm_states.lock().unwrap_or_else(|e| e.into_inner());
        let mut snap = HashMap::new();
        for (&(sid, layer), st) in ssm.iter() {
            if sid == seq_id {
                snap.insert(layer, st.clone());
            }
        }
        self.ssm_snapshots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((seq_id, slot), snap);
        Ok(slot)
    }

    fn rollback_seq(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String> {
        {
            let mut kv_map = self.kv_cache.lock().unwrap_or_else(|e| e.into_inner());
            for (&(sid, _), entries) in kv_map.iter_mut() {
                if sid == seq_id {
                    entries.truncate(new_kv_len);
                }
            }
        }
        if new_kv_len == 0 {
            let mut ssm = self.ssm_states.lock().unwrap_or_else(|e| e.into_inner());
            ssm.retain(|&(sid, _), _| sid != seq_id);
        } else if let Some(slot) = checkpoint_slot {
            let snaps = self.ssm_snapshots.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(snap) = snaps.get(&(seq_id, slot)) {
                let mut ssm = self.ssm_states.lock().unwrap_or_else(|e| e.into_inner());
                for (&layer, saved) in snap {
                    ssm.insert((seq_id, layer), saved.clone());
                }
            }
        }
        Ok(())
    }
}

// ============================================================================
// Real GGUF Weight Store & Zen 5 AVX-512 / Paged-KV / CoW-SSM Hybrid Backend
// ============================================================================

/// Maps a GGUF `ggml_type` discriminant to [`oflo_cpu::QuantFormat`].
pub fn ggml_type_to_quant(ggml_type: u32) -> Result<QuantFormat, String> {
    match ggml_type {
        0 => Ok(QuantFormat::F32),
        1 => Ok(QuantFormat::F16),
        8 => Ok(QuantFormat::Q8_0),
        12 => Ok(QuantFormat::Q4K),
        13 => Ok(QuantFormat::Q5K),
        14 => Ok(QuantFormat::Q6K),
        16 => Ok(QuantFormat::IQ2XXS),
        17 => Ok(QuantFormat::IQ2XS),
        18 => Ok(QuantFormat::IQ3XXS),
        19 => Ok(QuantFormat::IQ1S),
        20 => Ok(QuantFormat::IQ4NL),
        21 => Ok(QuantFormat::IQ3S),
        22 => Ok(QuantFormat::IQ2S),
        23 => Ok(QuantFormat::IQ4XS),
        29 => Ok(QuantFormat::IQ1M),
        30 => Ok(QuantFormat::BF16),
        39 => Ok(QuantFormat::MXFP4),
        40 => Ok(QuantFormat::FP8E4M3),
        other => Err(format!("unsupported GGUF ggml_type {other}")),
    }
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Bit-exact GGUF single-row dequantizer (`raw` bytes -> `dst` FP32 slice of length `cols`).
/// Used for `token_embd.weight` lookup, 1D norm/bias vectors, and Shard-1 `IQ4_NL` PLE rows.
pub fn dequant_row_f32(raw: &[u8], cols: usize, quant: QuantFormat, dst: &mut [f32]) -> Result<(), String> {
    if dst.len() < cols {
        return Err(format!("dequant_row_f32 dst len {} < cols {cols}", dst.len()));
    }
    let blocks = cols / quant.block_elems();
    let bbytes = quant.raw_block_bytes();
    let need_bytes = blocks * bbytes;
    if raw.len() < need_bytes {
        return Err(format!(
            "dequant_row_f32 raw len {} < required {need_bytes} for {quant:?} cols={cols}",
            raw.len()
        ));
    }
    match quant {
        QuantFormat::F32 => {
            for (i, ch) in raw[..cols * 4].as_chunks::<4>().0.iter().enumerate() {
                dst[i] = f32::from_le_bytes(*ch);
            }
        }
        QuantFormat::F16 => {
            for (i, ch) in raw[..cols * 2].as_chunks::<2>().0.iter().enumerate() {
                dst[i] = f16_to_f32(u16::from_le_bytes(*ch));
            }
        }
        QuantFormat::BF16 => {
            for (i, ch) in raw[..cols * 2].as_chunks::<2>().0.iter().enumerate() {
                dst[i] = bf16_to_f32(u16::from_le_bytes(*ch));
            }
        }
        QuantFormat::FP8E4M3 => {
            for (i, &b) in raw[..cols].iter().enumerate() {
                dst[i] = fp8_e4m3_to_f32(b);
            }
        }
        QuantFormat::Q8_0 => {
            for b in 0..blocks {
                let blk = &raw[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    dst[b * 32 + i] = d * ((blk[2 + i] as i8) as f32);
                }
            }
        }
        QuantFormat::IQ4NL => {
            dequant_iq4nl_row(&raw[..need_bytes], &mut dst[..cols]);
        }
        QuantFormat::MXFP4 => {
            for b in 0..blocks {
                let blk = &raw[b * 17..(b + 1) * 17];
                let d = e8m0_to_f32_half(blk[0]);
                for j in 0..16 {
                    let byte = blk[1 + j];
                    dst[b * 32 + j] = d * (MXFP4_KVALUES[(byte & 0x0F) as usize] as f32);
                    dst[b * 32 + 16 + j] = d * (MXFP4_KVALUES[(byte >> 4) as usize] as f32);
                }
            }
        }
        QuantFormat::Q4K => {
            for b in 0..blocks {
                let blk = &raw[b * 144..(b + 1) * 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q_slice = &qs[j * 32..(j + 1) * 32];
                    let base = b * 256 + j * 64;
                    for l in 0..32 {
                        dst[base + l] = d1 * ((q_slice[l] & 0x0F) as f32) - min1;
                        dst[base + 32 + l] = d2 * ((q_slice[l] >> 4) as f32) - min2;
                    }
                    is += 2;
                }
            }
        }
        QuantFormat::Q5K => {
            for b in 0..blocks {
                let blk = &raw[b * 176..(b + 1) * 176];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q_slice = &qs[j * 32..(j + 1) * 32];
                    let base = b * 256 + j * 64;
                    for l in 0..32 {
                        let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        dst[base + l] = d1 * (((q_slice[l] & 0x0F) + hi1) as f32) - min1;
                        dst[base + 32 + l] = d2 * (((q_slice[l] >> 4) + hi2) as f32) - min2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        QuantFormat::Q6K => {
            for b in 0..blocks {
                let blk = &raw[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for half in 0..2 {
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &sc[half * 8..(half + 1) * 8];
                    let base = b * 256 + half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                        let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                        let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                        let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
                        dst[base + l] = d * ((sc_h[is] as i8) as f32) * (q1 as f32);
                        dst[base + l + 32] = d * ((sc_h[is + 2] as i8) as f32) * (q2 as f32);
                        dst[base + l + 64] = d * ((sc_h[is + 4] as i8) as f32) * (q3 as f32);
                        dst[base + l + 96] = d * ((sc_h[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        QuantFormat::IQ4XS => {
            for b in 0..blocks {
                let blk = &raw[b * 136..(b + 1) * 136];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
                        | ((((scales_h >> (2 * ib)) & 0x03) as u8) << 4)) as i32;
                    let dl = d * ((ls - 32) as f32);
                    let q = &qs[ib * 16..(ib + 1) * 16];
                    let base = b * 256 + ib * 32;
                    for j in 0..16 {
                        dst[base + j] = dl * (IQ4NL_KVALUES[(q[j] & 0x0F) as usize] as f32);
                        dst[base + 16 + j] = dl * (IQ4NL_KVALUES[(q[j] >> 4) as usize] as f32);
                    }
                }
            }
        }
        other => {
            return Err(format!(
                "dequant_row_f32 not implemented for rare embedding quant {other:?}"
            ));
        }
    }
    Ok(())
}

/// Positioned read helper (`FileExt::seek_read` on Windows, `FileExt::read_at` on Unix)
/// enabling lock-free concurrent reads of individual embeddings, PLE rows, and expert slices.
fn read_exact_at(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<(), String> {
    while !dst.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, dst, offset)
            .map_err(|e| format!("seek_read@{offset}: {e}"))?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, dst, offset)
            .map_err(|e| format!("read_at@{offset}: {e}"))?;
        if n == 0 {
            return Err(format!("unexpected EOF reading GGUF tensor at offset {offset}"));
        }
        offset += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

/// Queries live host available physical RAM (Windows `GlobalMemoryStatusEx`) so host DDR5
/// expert caching NEVER pushes Windows into `pagefile.sys` hard-fault thrashing!
fn query_host_available_ram_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 && st.ull_avail_phys > 0 {
            return st.ull_avail_phys;
        }
    }
    16 * 1024 * 1024 * 1024
}

struct OpenShard {
    file: File,
    data_offset: u64,
}

type ExpertSliceCache = RwLock<HashMap<(String, usize), (Arc<Vec<u8>>, WeightLayout)>>;
type StaticMatrixCache = RwLock<HashMap<String, (Arc<Vec<u8>>, WeightLayout)>>;

/// Multi-shard GGUF weight store with lock-free positioned reads for massive MoE/PLE tables
/// and bounded in-RAM caching (with O(1) ring eviction) for hot static backbone tensors and MoE experts.
pub struct GgufWeightStore {
    shards: Vec<OpenShard>,
    tensors: HashMap<String, GgufTensorMeta>,
    static_cache: StaticMatrixCache,
    f32_vec_cache: RwLock<HashMap<String, Arc<Vec<f32>>>>,
    /// Bounded host DDR5 cache strictly for Tier-2 (CPU) MoE expert slices `(tensor_name, expert_id)`.
    expert_cache: ExpertSliceCache,
    expert_cache_order: Mutex<VecDeque<(String, usize)>>,
    expert_cache_bytes: AtomicUsize,
    expert_cache_cap_bytes: usize,
    expert_cache_hits: AtomicUsize,
    expert_cache_misses: AtomicUsize,
}

/// Cached 2D GGUF weight matrix payload `(bytes, rows, cols, quant, layout)`.
pub type MatrixBytesEntry = (Arc<Vec<u8>>, usize, usize, QuantFormat, WeightLayout);

impl GgufWeightStore {
    pub fn open(discovered: &DiscoveredGgufModel) -> Result<Self, String> {
        let mut shards = Vec::with_capacity(discovered.shards.len());
        for s in &discovered.shards {
            let file = File::open(&s.path)
                .map_err(|e| format!("open GGUF shard {}: {e}", s.path.display()))?;
            shards.push(OpenShard {
                file,
                data_offset: s.data_offset,
            });
        }
        // Cap host DDR5 expert cache dynamically to <= 68% of live available physical RAM
        // (clamped to [2 GiB, 11 GiB]) — strictly disjoint from GDDR7 VRAM experts so Windows
        // NEVER spills into pagefile.sys while keeping all Tier-2 CPU experts DDR5-hot!
        let avail_ram = query_host_available_ram_bytes();
        let cap_bytes = ((avail_ram.saturating_mul(68)) / 100)
            .clamp(2 * 1024 * 1024 * 1024, 11 * 1024 * 1024 * 1024) as usize;
        Ok(Self {
            shards,
            tensors: discovered.tensor_index.clone(),
            static_cache: RwLock::new(HashMap::new()),
            f32_vec_cache: RwLock::new(HashMap::new()),
            expert_cache: RwLock::new(HashMap::new()),
            expert_cache_order: Mutex::new(VecDeque::with_capacity(16384)),
            expert_cache_bytes: AtomicUsize::new(0),
            expert_cache_cap_bytes: cap_bytes,
            expert_cache_hits: AtomicUsize::new(0),
            expert_cache_misses: AtomicUsize::new(0),
        })
    }

    /// Evicts a static 2D tensor's host DDR5 copy after it is resident in GDDR7 VRAM
    /// (reclaims ~2.5 GiB of duplicate host RAM on 32 GiB workstations!).
    pub fn evict_static_host_copy(&self, name: &str) {
        self.static_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name);
    }

    /// Evicts a single MoE expert's `(gate, up, down)` host DDR5 slices once admitted into GDDR7
    /// VRAM so VRAM and DDR5 caches stay strictly disjoint (zero duplicate RAM waste!).
    pub fn evict_expert_host_copy(&self, g_exps: &str, u_exps: &str, d_exps: &str, eid: usize) {
        let mut guard = self.expert_cache.write().unwrap_or_else(|e| e.into_inner());
        let mut freed = 0usize;
        for name in [g_exps, u_exps, d_exps] {
            if let Some((evicted, _)) = guard.remove(&(name.to_string(), eid)) {
                freed += evicted.len();
            }
        }
        if freed > 0 {
            let cur = self.expert_cache_bytes.load(Ordering::Relaxed);
            self.expert_cache_bytes
                .store(cur.saturating_sub(freed), Ordering::Relaxed);
        }
    }

    pub fn meta(&self, name: &str) -> Option<&GgufTensorMeta> {
        self.tensors.get(name)
    }

    /// Reads an exact byte slice `[rel_byte_off .. rel_byte_off + len]` inside tensor `name`.
    pub fn read_slice_into(
        &self,
        name: &str,
        rel_byte_off: u64,
        dst: &mut [u8],
    ) -> Result<QuantFormat, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let shard = self
            .shards
            .get(meta.shard_idx)
            .ok_or_else(|| format!("invalid shard_idx {} for '{name}'", meta.shard_idx))?;
        let abs_off = shard.data_offset + meta.rel_offset + rel_byte_off;
        read_exact_at(&shard.file, abs_off, dst)?;
        Ok(quant)
    }

    /// Loads & caches a 1D tensor (norm/bias) as FP32 `Arc<Vec<f32>>`.
    pub fn get_f32_vec(&self, name: &str) -> Result<Arc<Vec<f32>>, String> {
        if let Some(hit) = self
            .f32_vec_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
        {
            return Ok(Arc::clone(hit));
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF 1D tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let n_elems: usize = meta.dims.iter().product::<u64>() as usize;
        let n_bytes = (n_elems / quant.block_elems()) * quant.raw_block_bytes();
        let mut raw = vec![0u8; n_bytes];
        self.read_slice_into(name, 0, &mut raw)?;
        let mut vals = vec![0.0_f32; n_elems];
        dequant_row_f32(&raw, n_elems, quant, &mut vals)?;
        let arc = Arc::new(vals);
        self.f32_vec_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.to_string(), Arc::clone(&arc));
        Ok(arc)
    }

    /// Loads & caches a 2D static weight tensor (`[rows = dims[1], cols = dims[0]]`),
    /// repacking quantized matrices once on load into single-copy `OfloTile128` (`0 ULP`)
    /// for coalesced Blackwell `LDG.E.128` & Zen 5 AVX-512 execution.
    pub fn get_matrix_bytes(&self, name: &str) -> Result<MatrixBytesEntry, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF 2D tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let cols = meta.dims.first().copied().unwrap_or(0) as usize;
        let rows = meta.dims.get(1).copied().unwrap_or(1) as usize;
        if let Some((hit, layout)) = self
            .static_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
        {
            return Ok((Arc::clone(hit), rows, cols, quant, *layout));
        }
        let row_bytes = (cols / quant.block_elems()) * quant.raw_block_bytes();
        let total = rows * row_bytes;
        let mut raw = vec![0u8; total];
        self.read_slice_into(name, 0, &mut raw)?;
        let (final_buf, layout) =
            if !quant.is_dense() && quant.tile128_k() > 0 && cols.is_multiple_of(quant.tile128_k()) {
                (
                    repack_raw_gguf_to_tile128(&raw, rows, cols, quant),
                    WeightLayout::Tile128SoA,
                )
            } else {
                (raw, WeightLayout::RawGguf)
            };
        let total_final = final_buf.len();
        let arc = Arc::new(final_buf);
        // Cache hot static tensors (up to 512 MiB so output.weight stays RAM-hot between tokens).
        if total_final <= 512 * 1024 * 1024 {
            self.static_cache
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(name.to_string(), (Arc::clone(&arc), layout));
        }
        Ok((arc, rows, cols, quant, layout))
    }

    /// Reads a single 2D expert slice without inserting it into host DDR5 `expert_cache`
    /// (used when admitting an expert directly into GDDR7 VRAM so VRAM and DDR5 never duplicate!).
    pub fn read_expert_slice_uncached(
        &self,
        name: &str,
        expert_id: usize,
    ) -> Result<MatrixBytesEntry, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing MoE tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let cols = meta.dims.first().copied().unwrap_or(0) as usize;
        let rows = meta.dims.get(1).copied().unwrap_or(1) as usize;
        let key = (name.to_string(), expert_id);
        if let Some((hit, layout)) = self
            .expert_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok((Arc::clone(hit), rows, cols, quant, *layout));
        }
        let row_bytes = (cols / quant.block_elems()) * quant.raw_block_bytes();
        let slice_bytes = rows * row_bytes;
        let mut buf = vec![0u8; slice_bytes];
        self.read_slice_into(name, (expert_id * slice_bytes) as u64, &mut buf)?;
        let (final_buf, layout) =
            if !quant.is_dense() && quant.tile128_k() > 0 && cols.is_multiple_of(quant.tile128_k()) {
                (
                    repack_raw_gguf_to_tile128(&buf, rows, cols, quant),
                    WeightLayout::Tile128SoA,
                )
            } else {
                (buf, WeightLayout::RawGguf)
            };
        Ok((Arc::new(final_buf), rows, cols, quant, layout))
    }

    /// Reads a single 2D expert slice `[rows = dims[1], cols = dims[0]]` from a 3D MoE tensor
    /// `(cols, rows, n_experts)` using bounded DDR5 caching + positioned I/O, repacking
    /// quantized slices once on load into single-copy `OfloTile128` (`0 ULP` vs raw GGUF)
    /// for Zen 5 AVX-512 & Blackwell CUDA execution.
    pub fn read_expert_slice(
        &self,
        name: &str,
        expert_id: usize,
    ) -> Result<MatrixBytesEntry, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing MoE tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let cols = meta.dims.first().copied().unwrap_or(0) as usize;
        let rows = meta.dims.get(1).copied().unwrap_or(1) as usize;
        let key = (name.to_string(), expert_id);
        if let Some((hit, layout)) = self
            .expert_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            self.expert_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok((Arc::clone(hit), rows, cols, quant, *layout));
        }
        self.expert_cache_misses.fetch_add(1, Ordering::Relaxed);
        let row_bytes = (cols / quant.block_elems()) * quant.raw_block_bytes();
        let slice_bytes = rows * row_bytes;
        let mut buf = vec![0u8; slice_bytes];
        self.read_slice_into(name, (expert_id * slice_bytes) as u64, &mut buf)?;
        let (final_buf, layout) =
            if !quant.is_dense() && quant.tile128_k() > 0 && cols.is_multiple_of(quant.tile128_k()) {
                (
                    repack_raw_gguf_to_tile128(&buf, rows, cols, quant),
                    WeightLayout::Tile128SoA,
                )
            } else {
                (buf, WeightLayout::RawGguf)
            };
        let cached_len = final_buf.len();
        let arc = Arc::new(final_buf);
        if cached_len <= self.expert_cache_cap_bytes {
            let mut order = self
                .expert_cache_order
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut guard = self.expert_cache.write().unwrap_or_else(|e| e.into_inner());
            let mut cur_bytes = self.expert_cache_bytes.load(Ordering::Relaxed);
            // O(1) ring eviction (ZERO O(N) linear scan!) when host RAM cap is reached!
            while cur_bytes.saturating_add(cached_len) > self.expert_cache_cap_bytes {
                let Some(victim_key) = order.pop_front() else {
                    break;
                };
                if let Some((evicted, _)) = guard.remove(&victim_key) {
                    cur_bytes = cur_bytes.saturating_sub(evicted.len());
                }
            }
            if let std::collections::hash_map::Entry::Vacant(e) = guard.entry(key.clone()) {
                e.insert((Arc::clone(&arc), layout));
                order.push_back(key);
                cur_bytes = cur_bytes.saturating_add(cached_len);
            }
            self.expert_cache_bytes.store(cur_bytes, Ordering::Relaxed);
        }
        Ok((arc, rows, cols, quant, layout))
    }
}

/// Real CUDA Driver API (`nvcuda.dll`) implementation of [`oflo_kv::KvDeviceBackend`].
///
/// Allocates paged KV slabs and 30-layer CoW Gated DeltaNet SSM snapshot rings directly in
/// GDDR7/HBM3e VRAM with zero `cudart`/`cublas` dependencies.
pub struct CudaKvDeviceBackend {
    ctx: Arc<CudaContext>,
}

impl CudaKvDeviceBackend {
    pub fn new(ctx: Arc<CudaContext>) -> Self {
        Self { ctx }
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }
}

impl KvDeviceBackend for CudaKvDeviceBackend {
    fn alloc(&self, bytes: usize) -> Result<DevicePtr, KvError> {
        if bytes == 0 {
            return Ok(DevicePtr::NULL);
        }
        self.ctx
            .make_current()
            .map_err(|e| KvError::BackendError(e.to_string()))?;
        let mut raw_ptr: u64 = 0;
        self.ctx
            .driver()
            .check("cuMemAlloc_v2", unsafe {
                (self.ctx.driver().cu_mem_alloc_v2)(&mut raw_ptr, bytes)
            })
            .map_err(|e| KvError::BackendError(e.to_string()))?;
        Ok(DevicePtr(raw_ptr))
    }

    fn free(&self, ptr: DevicePtr) -> Result<(), KvError> {
        if ptr.is_null() {
            return Ok(());
        }
        self.ctx
            .make_current()
            .map_err(|e| KvError::BackendError(e.to_string()))?;
        self.ctx
            .driver()
            .check("cuMemFree_v2", unsafe {
                (self.ctx.driver().cu_mem_free_v2)(ptr.as_u64())
            })
            .map_err(|e| KvError::BackendError(e.to_string()))
    }

    fn copy_d2d_async(
        &self,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        if bytes == 0 {
            return Ok(());
        }
        self.ctx
            .make_current()
            .map_err(|e| KvError::BackendError(e.to_string()))?;
        self.ctx
            .driver()
            .check("cuMemcpyDtoDAsync_v2", unsafe {
                (self.ctx.driver().cu_memcpy_dtod_async_v2)(
                    dst.as_u64(),
                    src.as_u64(),
                    bytes,
                    stream.raw() as *mut std::ffi::c_void,
                )
            })
            .map_err(|e| KvError::BackendError(e.to_string()))
    }

    fn copy_h2d_async(
        &self,
        dst: DevicePtr,
        src: &[u8],
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        if src.is_empty() {
            return Ok(());
        }
        self.ctx
            .make_current()
            .map_err(|e| KvError::BackendError(e.to_string()))?;
        self.ctx
            .driver()
            .check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.ctx.driver().cu_memcpy_htod_async_v2)(
                    dst.as_u64(),
                    src.as_ptr().cast(),
                    src.len(),
                    stream.raw() as *mut std::ffi::c_void,
                )
            })
            .map_err(|e| KvError::BackendError(e.to_string()))
    }

    fn copy_d2h_sync(&self, dst: &mut [u8], src: DevicePtr) -> Result<(), KvError> {
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx
            .make_current()
            .map_err(|e| KvError::BackendError(e.to_string()))?;
        self.ctx
            .driver()
            .check("cuMemcpyDtoH_v2", unsafe {
                (self.ctx.driver().cu_memcpy_dtoh_v2)(
                    dst.as_mut_ptr().cast(),
                    src.as_u64(),
                    dst.len(),
                )
            })
            .map_err(|e| KvError::BackendError(e.to_string()))
    }

    fn memset_zero_async(
        &self,
        dst: DevicePtr,
        bytes: usize,
        stream: StreamHandle,
    ) -> Result<(), KvError> {
        if bytes == 0 {
            return Ok(());
        }
        self.ctx
            .make_current()
            .map_err(|e| KvError::BackendError(e.to_string()))?;
        self.ctx
            .driver()
            .check("cuMemsetD8Async", unsafe {
                (self.ctx.driver().cu_memset_d8_async)(
                    dst.as_u64(),
                    0,
                    bytes,
                    stream.raw() as *mut std::ffi::c_void,
                )
            })
            .map_err(|e| KvError::BackendError(e.to_string()))
    }
}

struct GpuScratchBuffers {
    x_dev: Option<CudaDeviceBuffer>,
    y_dev: Option<CudaDeviceBuffer>,
    y2_dev: Option<CudaDeviceBuffer>,
    y3_dev: Option<CudaDeviceBuffer>,
    mid_dev: Option<CudaDeviceBuffer>,
    mid2_dev: Option<CudaDeviceBuffer>,
    ones_dev: Option<CudaDeviceBuffer>,
}

/// Fast vectorized `sigmoid(x) = 1 / (1 + exp(-x))` with `< 5e-7` error (`~1-2 ULP`) using
/// Cody-Waite `ln(2)` range reduction + degree-6 minimax polynomial on Zen 5 AVX-512.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn sigmoid_ps_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
    let z = _mm512_min_ps(
        _mm512_max_ps(neg_x, _mm512_set1_ps(-87.0)),
        _mm512_set1_ps(87.0),
    );
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    let n = _mm512_roundscale_ps(_mm512_mul_ps(z, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite split of ln(2): 0.693145751953125 + 1.428606765330187e-6
    let ln2_hi = _mm512_set1_ps(0.693_145_75_f32);
    let ln2_lo = _mm512_set1_ps(1.428_606_8e-6_f32);
    let f = _mm512_fnmadd_ps(n, ln2_lo, _mm512_fnmadd_ps(n, ln2_hi, z));

    // Degree-6 Horner for exp(f) on [-0.3466, +0.3466] (truncation error < 1.2e-7 < 1 ULP)
    let c6 = _mm512_set1_ps(1.0 / 720.0);
    let c5 = _mm512_set1_ps(1.0 / 120.0);
    let c4 = _mm512_set1_ps(1.0 / 24.0);
    let c3 = _mm512_set1_ps(1.0 / 6.0);
    let c2 = _mm512_set1_ps(0.5);
    let one = _mm512_set1_ps(1.0);

    let mut p = _mm512_fmadd_ps(c6, f, c5);
    p = _mm512_fmadd_ps(p, f, c4);
    p = _mm512_fmadd_ps(p, f, c3);
    p = _mm512_fmadd_ps(p, f, c2);
    p = _mm512_fmadd_ps(p, f, one);
    p = _mm512_fmadd_ps(p, f, one);

    let ni = _mm512_cvtps_epi32(n);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23));
    let exp_neg = _mm512_mul_ps(p, pow2n);
    _mm512_div_ps(one, _mm512_add_ps(one, exp_neg))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn mul_sigmoid_inplace_avx512(dst: &mut [f32], gate: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(gate.len());
    let mut i = 0usize;
    while i + 16 <= n {
        let g = _mm512_loadu_ps(gate.as_ptr().add(i));
        let d = _mm512_loadu_ps(dst.as_ptr().add(i));
        let s = sigmoid_ps_avx512(g);
        _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_mul_ps(d, s));
        i += 16;
    }
    while i < n {
        dst[i] *= sigmoid_f32(gate[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn hc_read_mix_row_avx512(
    tr: &[f32],
    up: &[f32],
    dst: &mut [f32],
    cnt: usize,
    d_emb: usize,
    inv_cnt: f32,
) {
    use std::arch::x86_64::*;
    let v_inv = _mm512_set1_ps(inv_cnt);
    let mut d = 0usize;
    while d + 16 <= d_emb {
        let mut acc = _mm512_setzero_ps();
        for s in 0..cnt {
            let off = s * d_emb + d;
            let u_v = _mm512_loadu_ps(up.as_ptr().add(off));
            let t_v = _mm512_loadu_ps(tr.as_ptr().add(off));
            acc = _mm512_fmadd_ps(sigmoid_ps_avx512(u_v), t_v, acc);
        }
        _mm512_storeu_ps(dst.as_mut_ptr().add(d), _mm512_mul_ps(acc, v_inv));
        d += 16;
    }
    while d < d_emb {
        let mut acc = 0.0_f32;
        for s in 0..cnt {
            let off = s * d_emb + d;
            acc += sigmoid_f32(up[off]) * tr[off];
        }
        dst[d] = acc * inv_cnt;
        d += 1;
    }
}

#[inline]
fn mul_sigmoid_inplace_fast(dst: &mut [f32], gate: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if detect_cpu_features().has_avx512_tile128() {
            unsafe { mul_sigmoid_inplace_avx512(dst, gate) };
            return;
        }
    }
    for (v, &g) in dst.iter_mut().zip(gate.iter()) {
        *v *= sigmoid_f32(g);
    }
}

#[inline]
fn hc_read_mix_row_fast(tr: &[f32], up: &[f32], dst: &mut [f32], cnt: usize, d_emb: usize, inv_cnt: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if detect_cpu_features().has_avx512_tile128() {
            unsafe { hc_read_mix_row_avx512(tr, up, dst, cnt, d_emb, inv_cnt) };
            return;
        }
    }
    dst.fill(0.0);
    for s in 0..cnt {
        let base = s * d_emb;
        for d in 0..d_emb {
            dst[d] += sigmoid_f32(up[base + d]) * tr[base + d];
        }
    }
    for v in dst.iter_mut() {
        *v *= inv_cnt;
    }
}

struct GpuSsmStatePool {
    num_layers: usize,
    num_heads: usize,
    state_dim: usize,
    conv_channels: usize,
    conv_km1: usize,
    seq_states: HashMap<u32, (Vec<CudaDeviceBuffer>, Vec<CudaDeviceBuffer>)>,
    snapshots: HashMap<(u32, u16), Vec<(CudaDeviceBuffer, CudaDeviceBuffer)>>,
    next_snap_slot: u16,
    conv_weights: HashMap<usize, CudaDeviceBuffer>,
    norm_weights: HashMap<usize, CudaDeviceBuffer>,
    qkv_t1_dev: Option<CudaDeviceBuffer>,
    conv_t1_dev: Option<CudaDeviceBuffer>,
    ba_t1_dev: Option<CudaDeviceBuffer>,
    normed_t1_dev: Option<CudaDeviceBuffer>,
    q_in_dev: Option<CudaDeviceBuffer>,
    k_in_dev: Option<CudaDeviceBuffer>,
    v_in_dev: Option<CudaDeviceBuffer>,
    q_dev: Option<CudaDeviceBuffer>,
    k_dev: Option<CudaDeviceBuffer>,
    v_dev: Option<CudaDeviceBuffer>,
    beta_dev: Option<CudaDeviceBuffer>,
    decay_dev: Option<CudaDeviceBuffer>,
    out_dev: Option<CudaDeviceBuffer>,
}

struct GpuPagedKvPool {
    num_layers: usize,
    n_kv: usize,
    head_dim: usize,
    max_pages: usize,
    page_tokens: usize,
    page_table_dev: CudaDeviceBuffer,
    seq_kv: HashMap<u32, Vec<(CudaDeviceBuffer, CudaDeviceBuffer)>>,
    norm_weights: HashMap<String, CudaDeviceBuffer>,
    q_dev: Option<CudaDeviceBuffer>,
    k_dev: Option<CudaDeviceBuffer>,
    v_dev: Option<CudaDeviceBuffer>,
    pos_dev: Option<CudaDeviceBuffer>,
    out_dev: Option<CudaDeviceBuffer>,
    part_o_dev: Option<CudaDeviceBuffer>,
    part_lse_dev: Option<CudaDeviceBuffer>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GpuMoeSlotInfo {
    slot: u32,
    up_off: usize,
    down_off: usize,
    gate_up_quant: QuantFormat,
    down_quant: QuantFormat,
    layout: WeightLayout,
}

#[derive(Debug, Clone, Copy)]
struct LayerMoeLayout {
    up_off: usize,
    down_off: usize,
    gate_up_quant: QuantFormat,
    down_quant: QuantFormat,
    layout: WeightLayout,
}

#[derive(Debug, Clone, Copy)]
struct CrfSlotMeta {
    eid: usize,
    crf_score: f32,
    last_step: u64,
}

pub(crate) type MoePrefillPartition = (Vec<(usize, GpuMoeSlotInfo)>, Vec<usize>);
pub(crate) type CpuMoeOverflowEntry = (usize, u64, [f32; 8]);
type ResidentWeightEntry = (Arc<CudaDeviceBuffer>, usize, usize, QuantFormat, WeightLayout);
type PleConvHistoryMap = HashMap<u32, (usize, VecDeque<Vec<f32>>)>;

struct GpuMoeSlabPool {
    slab_buf: CudaDeviceBuffer,
    slot_stride: usize,
    num_slots: usize,
    max_slots_per_layer: usize,
    n_experts_per_layer: usize,
    step_counter: u64,
    layer_slot_counts: HashMap<usize, usize>,
    layer_slots: HashMap<usize, Vec<u32>>,
    slot_meta: Vec<Option<CrfSlotMeta>>,
    miss_crf: HashMap<(usize, usize), (f32, u64)>,
    slot_map: HashMap<(usize, usize), GpuMoeSlotInfo>,
    layer_layout: HashMap<usize, LayerMoeLayout>,
    cache_dir_dev: HashMap<usize, CudaDeviceBuffer>,
    cache_dir_host: HashMap<usize, Vec<u32>>,
    next_cursor: usize,
    x_dev: CudaDeviceBuffer,
    out_dev: CudaDeviceBuffer,
    mid_dev: CudaDeviceBuffer,
    hit_ids_dev: CudaDeviceBuffer,
    hit_slots_dev: CudaDeviceBuffer,
    hit_masks_dev: CudaDeviceBuffer,
    hit_weights_dev: CudaDeviceBuffer,
    hit_count_dev: CudaDeviceBuffer,
    pinned_routed: Option<PinnedHostBuffer>,
    pinned_sh: Option<PinnedHostBuffer>,
    pinned_hits: Option<PinnedHostBuffer>,
    done_event: CudaEvent,
    pre_x_dev: Option<CudaDeviceBuffer>,
    pre_gate_dev: Option<CudaDeviceBuffer>,
    pre_up_dev: Option<CudaDeviceBuffer>,
    pre_out_dev: Option<CudaDeviceBuffer>,
    pre_x_host: Vec<f32>,
    pre_y_host: Vec<f32>,
    host_slab_stage: Vec<u8>,
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn ensure_dev_buf(
    ctx: &Arc<CudaContext>,
    slot: &mut Option<CudaDeviceBuffer>,
    need_bytes: usize,
    min_bytes: usize,
) -> Result<CudaDevicePtr, String> {
    if slot.as_ref().is_none_or(|b| b.len() < need_bytes) {
        *slot = Some(
            CudaDeviceBuffer::alloc(Arc::clone(ctx), need_bytes.max(min_bytes))
                .map_err(|e| format!("GPU scratch alloc ({need_bytes} B): {e}"))?,
        );
    }
    Ok(slot.as_ref().unwrap().dev_ptr())
}

#[inline]
fn weight_layout_to_cuda(layout: WeightLayout) -> OfloWeightLayout {
    match layout {
        WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
        WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa,
    }
}

/// Optional live Blackwell/Ampere GPU runtime attached to [`GgufCpuHybridBackend`].
///
/// Always initializes `CudaContext` + `StreamSet` + cached `CudaMailbox` when a local NVIDIA
/// GPU is present (`nvcuda.dll`), and attaches [`KernelDispatcher`] + WDDM-bounded static VRAM
/// weight cache + GPU-resident 30L DeltaNet SSM + 10L Paged FlashAttention-2 + single-launch
/// grouped `VramCached` MoE slab pool automatically once AOT `.fatbin` kernels are loaded.
pub struct CudaGpuRuntime {
    pub ctx: Arc<CudaContext>,
    pub streams: StreamSet,
    pub mailbox: CudaMailbox,
    pub dispatcher: Option<KernelDispatcher>,
    vram_weight_cache: RwLock<HashMap<String, Arc<CudaDeviceBuffer>>>,
    vram_weight_meta: RwLock<HashMap<String, ResidentWeightEntry>>,
    vram_budget: Mutex<WddmVramBudget>,
    dxgi_guard: Option<Mutex<WddmBudgetGuard>>,
    pinned_io: Option<Mutex<(PinnedHostBuffer, usize)>>,
    pinned_bulk: Option<Mutex<PinnedHostBuffer>>,
    scratch: Mutex<GpuScratchBuffers>,
    gpu_ssm: Mutex<Option<GpuSsmStatePool>>,
    gpu_kv: Mutex<Option<GpuPagedKvPool>>,
    gpu_moe: Mutex<Option<GpuMoeSlabPool>>,
}

impl CudaGpuRuntime {
    pub fn try_init(device_index: i32, hidden_dim: usize, usable_vram_cap: u64) -> Option<Self> {
        let ctx = CudaContext::new(device_index).ok()?;
        let streams = StreamSet::new(Arc::clone(&ctx)).ok()?;
        let mailbox = CudaMailbox::new(Arc::clone(&ctx), 8, hidden_dim.max(256)).ok()?;
        let dispatcher = KernelLibrary::load_default(Arc::clone(&ctx))
            .ok()
            .map(|lib| KernelDispatcher::new(Arc::clone(&ctx), lib));
        let total_vram = ctx.props().total_vram_bytes;

        // Allocate fixed host-mapped pinned staging buffers BEFORE taking the DXGI WDDM
        // non-local baseline snapshot so steady-state WDDM non-local spill delta stays 0.0 MiB!
        let pinned_io = PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), 512 * 1024)
            .ok()
            .map(|b| Mutex::new((b, 0usize)));
        let pinned_bulk =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), 32 * 1024 * 1024)
                .ok()
                .map(Mutex::new);

        // Live Windows DXGI zero-spill guard + cuMemGetInfo_v2 free VRAM check!
        // Passes the true WDDM safety margin (`768 MiB`) as `wddm_headroom_bytes` and caps
        // `live_dxgi_budget_bytes` to `min(live_free, dxgi_local_budget, usable_vram_cap + margin)`
        // so external VRAM holders (e.g. live cluster `rpc-server.exe`) are NEVER double-subtracted.
        let margin_bytes = 768 * MIB;
        let dxgi_guard =
            WddmBudgetGuard::from_live_dxgi(device_index.max(0) as u8, margin_bytes).ok();
        let live_free = ctx
            .mem_info()
            .map(|(free, _)| free)
            .unwrap_or(total_vram.saturating_sub(1403 * MIB));
        let mut effective_budget = live_free.min(total_vram);
        if let Some(ref g) = dxgi_guard {
            if let Some(sample) = g.last_sample() {
                effective_budget = effective_budget.min(sample.local_budget_bytes);
            }
        }
        if usable_vram_cap > 0 {
            effective_budget = effective_budget.min(usable_vram_cap.saturating_add(margin_bytes));
        }
        let mut budget = WddmVramBudget::new(device_index.max(0) as u8, total_vram, margin_bytes);
        budget.update_live_dxgi_budget(effective_budget);
        Some(Self {
            ctx,
            streams,
            mailbox,
            dispatcher,
            vram_weight_cache: RwLock::new(HashMap::new()),
            vram_weight_meta: RwLock::new(HashMap::new()),
            vram_budget: Mutex::new(budget),
            dxgi_guard: dxgi_guard.map(Mutex::new),
            pinned_io,
            pinned_bulk,
            scratch: Mutex::new(GpuScratchBuffers {
                x_dev: None,
                y_dev: None,
                y2_dev: None,
                y3_dev: None,
                mid_dev: None,
                mid2_dev: None,
                ones_dev: None,
            }),
            gpu_ssm: Mutex::new(None),
            gpu_kv: Mutex::new(None),
            gpu_moe: Mutex::new(None),
        })
    }

    pub fn has_loaded_kernels(&self) -> bool {
        self.dispatcher.is_some()
    }

    pub fn remaining_vram_bytes(&self) -> u64 {
        self.vram_budget
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remaining_bytes()
    }

    /// Queries live Windows DXGI `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` usage delta since startup.
    pub fn live_wddm_nonlocal_spill_bytes(&self) -> u64 {
        if let Some(ref g) = self.dxgi_guard {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            let _ = guard.refresh_from_dxgi();
            return guard.non_local_spill_delta_bytes();
        }
        0
    }

    /// Initializes the GPU-resident 30-layer Gated DeltaNet SSM state & conv1d pool.
    pub fn init_gpu_ssm(
        &self,
        num_layers: usize,
        num_heads: usize,
        state_dim: usize,
        conv_channels: usize,
        conv_kernel: usize,
    ) {
        if self.dispatcher.is_none() || num_layers == 0 {
            return;
        }
        let mut guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(GpuSsmStatePool {
            num_layers,
            num_heads,
            state_dim,
            conv_channels,
            conv_km1: conv_kernel.saturating_sub(1).max(1),
            seq_states: HashMap::new(),
            snapshots: HashMap::new(),
            next_snap_slot: 1,
            conv_weights: HashMap::new(),
            norm_weights: HashMap::new(),
            qkv_t1_dev: None,
            conv_t1_dev: None,
            ba_t1_dev: None,
            normed_t1_dev: None,
            q_in_dev: None,
            k_in_dev: None,
            v_in_dev: None,
            q_dev: None,
            k_dev: None,
            v_dev: None,
            beta_dev: None,
            decay_dev: None,
            out_dev: None,
        });
    }

    /// Initializes the GPU-resident Paged FP16 KV pool for FlashAttention-2 prefill & Split-KV decode.
    pub fn init_gpu_kv(
        &self,
        num_layers: usize,
        n_kv: usize,
        head_dim: usize,
        max_pages: usize,
    ) {
        if self.dispatcher.is_none() || num_layers == 0 || head_dim > 256 {
            return;
        }
        let page_ids: Vec<u32> = (0..max_pages as u32).collect();
        let Ok(page_table_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), page_ids.len() * 4)
        else {
            return;
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(page_ids.as_ptr().cast::<u8>(), page_ids.len() * 4)
        };
        if page_table_dev
            .copy_from_host_async(bytes, &self.streams.compute)
            .is_err()
            || self.streams.compute.synchronize().is_err()
        {
            return;
        }
        let mut guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(GpuPagedKvPool {
            num_layers,
            n_kv,
            head_dim,
            max_pages,
            page_tokens: 16,
            page_table_dev,
            seq_kv: HashMap::new(),
            norm_weights: HashMap::new(),
            q_dev: None,
            k_dev: None,
            v_dev: None,
            pos_dev: None,
            out_dev: None,
            part_o_dev: None,
            part_lse_dev: None,
        });
    }

    /// Reserves explicit `VramAllocationKind::GraphWorkspace` upfront inside `WddmVramBudget`
    /// BEFORE `init_moe_slab_pool` so scratch buffers (`x_dev`, `y_dev`, `pre_x_dev`, `q/k/v`)
    /// NEVER eat into the 768 MiB WDDM safety floor or trigger dedicated-VRAM paging!
    pub fn reserve_graph_workspace(&self, bytes: u64) -> bool {
        let mut budget = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
        budget
            .try_reserve(VramAllocationKind::GraphWorkspace, bytes)
            .is_ok()
    }

    /// Allocates ONE contiguous WDDM-guarded GDDR7 VRAM slab pool for `VramCached` MoE experts
    /// with dynamic LFU-CRF promotion/eviction and GPU-resident `cache_dir_dev` routing tables.
    pub fn init_moe_slab_pool(
        &self,
        max_slab_bytes: usize,
        num_moe_layers: usize,
        n_experts_per_layer: usize,
        total_model_experts: usize,
        hidden_dim: usize,
        ffn_dim: usize,
    ) -> usize {
        if self.dispatcher.is_none() || max_slab_bytes == 0 || total_model_experts == 0 {
            return 0;
        }
        let slot_stride = align_up(max_slab_bytes, 4096);
        let remaining = self.remaining_vram_bytes();
        // Keep >= 512 MiB for KV + 30L SSM pools (on top of already-reserved GraphWorkspace +
        // 768 MiB WDDM DXGI margin) and commit 95% of the rest to dynamic CRF MoE slots!
        let kv_ssm_reserve = (512 * MIB).min(remaining / 3);
        let cap_bytes = (remaining.saturating_sub(kv_ssm_reserve).saturating_mul(95)) / 100;
        let num_slots = ((cap_bytes / (slot_stride as u64)) as usize).min(total_model_experts);
        if num_slots == 0 {
            return 0;
        }
        let pool_bytes = num_slots * slot_stride;
        let reserved = {
            let mut budget = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
            budget
                .try_reserve(VramAllocationKind::MoeExpertCache, pool_bytes as u64)
                .is_ok()
        };
        if !reserved {
            return 0;
        }
        let Ok(slab_buf) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), pool_bytes) else {
            return 0;
        };
        let Ok(x_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), 8 * hidden_dim * 4) else {
            return 0;
        };
        let Ok(out_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), 8 * hidden_dim * 4) else {
            return 0;
        };
        let Ok(mid_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), 64 * 8 * ffn_dim * 4)
        else {
            return 0;
        };
        let Ok(hit_ids_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), 64 * 4) else {
            return 0;
        };
        let Ok(hit_slots_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), 64 * 4) else {
            return 0;
        };
        let Ok(hit_masks_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), 64 * 4) else {
            return 0;
        };
        let Ok(hit_weights_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), 64 * 8 * 4) else {
            return 0;
        };
        let Ok(hit_count_dev) = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), 16) else {
            return 0;
        };
        let Ok(done_event) = CudaEvent::new(Arc::clone(&self.ctx), false) else {
            return 0;
        };

        self.mailbox.reset();
        let max_slots_per_layer = (num_slots / num_moe_layers.max(1)).max(1);
        if prof().enabled {
            eprintln!(
                "[OFLO_PROFILE INIT] remaining_vram={}MiB moe_pool={}MiB slots={} max_per_layer={} stride={}KiB",
                remaining / (1024 * 1024),
                pool_bytes / (1024 * 1024),
                num_slots,
                max_slots_per_layer,
                slot_stride / 1024
            );
        }
        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(GpuMoeSlabPool {
            slab_buf,
            slot_stride,
            num_slots,
            max_slots_per_layer,
            n_experts_per_layer: n_experts_per_layer.max(1),
            step_counter: 0,
            layer_slot_counts: HashMap::with_capacity(num_moe_layers),
            layer_slots: HashMap::with_capacity(num_moe_layers),
            slot_meta: vec![None; num_slots],
            miss_crf: HashMap::new(),
            slot_map: HashMap::with_capacity(num_slots),
            layer_layout: HashMap::with_capacity(num_moe_layers),
            cache_dir_dev: HashMap::with_capacity(num_moe_layers),
            cache_dir_host: HashMap::with_capacity(num_moe_layers),
            next_cursor: 0,
            x_dev,
            out_dev,
            mid_dev,
            hit_ids_dev,
            hit_slots_dev,
            hit_masks_dev,
            hit_weights_dev,
            hit_count_dev,
            pinned_routed: PinnedHostBuffer::alloc_cached_devicemap(
                Arc::clone(&self.ctx),
                8 * hidden_dim * 4,
            )
            .ok(),
            pinned_sh: PinnedHostBuffer::alloc_cached_devicemap(
                Arc::clone(&self.ctx),
                8 * hidden_dim * 4,
            )
            .ok(),
            pinned_hits: PinnedHostBuffer::alloc_cached_devicemap(
                Arc::clone(&self.ctx),
                (1 + 64) * 4,
            )
            .ok(),
            done_event,
            pre_x_dev: None,
            pre_gate_dev: None,
            pre_up_dev: None,
            pre_out_dev: None,
            pre_x_host: Vec::new(),
            pre_y_host: Vec::new(),
            host_slab_stage: vec![0u8; slot_stride],
        });
        num_slots
    }

    pub fn preload_weight(&self, tensor_name: &str, weights: &[u8]) -> Result<bool, String> {
        Ok(self.get_or_upload_weight(tensor_name, weights)?.is_some())
    }

    /// Uploads a static 2D weight matrix to GDDR7 VRAM and caches its `(buf, rows, cols, quant, layout)`
    /// metadata so the host DDR5 copy can be evicted immediately (reclaiming ~2.5 GiB host RAM!).
    pub fn preload_weight_with_meta(
        &self,
        tensor_name: &str,
        weights: &[u8],
        rows: usize,
        cols: usize,
        quant: QuantFormat,
        layout: WeightLayout,
    ) -> Result<bool, String> {
        let Some(buf) = self.get_or_upload_weight(tensor_name, weights)? else {
            return Ok(false);
        };
        self.vram_weight_meta
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tensor_name.to_string(), (buf, rows, cols, quant, layout));
        Ok(true)
    }

    /// Returns VRAM-resident weight handle + metadata with ZERO host RAM access.
    pub(crate) fn get_resident_weight(&self, tensor_name: &str) -> Option<ResidentWeightEntry> {
        self.vram_weight_meta
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(tensor_name)
            .cloned()
    }

    /// Fast rotating pinned-staging H2D helper for small `T=1..8` activations (`<= 128 KiB`).
    /// Advances an aligned 256-byte ring cursor inside the 512 KiB buffer so multiple back-to-back
    /// async H2D calls before a single stream sync never alias or overwrite in-flight DMA data!
    fn h2d_f32_fast(
        &self,
        dst_dev: u64,
        src: &[f32],
        stream: oflo_cuda::CudaStreamHandle,
    ) -> Result<(), String> {
        let n_bytes = std::mem::size_of_val(src);
        let drv = self.ctx.driver();
        if let Some(ref pm) = self.pinned_io {
            let mut g = pm.lock().unwrap_or_else(|e| e.into_inner());
            let (ref buf, ref mut cursor) = *g;
            if n_bytes <= buf.len() / 2 {
                let mut off = align_up(*cursor, 256);
                if off + n_bytes > buf.len() {
                    off = 0;
                }
                *cursor = off + n_bytes;
                unsafe {
                    let dst_h = buf.host_ptr().add(off);
                    std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst_h, n_bytes);
                    drv.check("cuMemcpyHtoDAsync_v2(pinned)", {
                        (drv.cu_memcpy_htod_async_v2)(
                            dst_dev,
                            dst_h.cast(),
                            n_bytes,
                            stream.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU pinned H2D: {e}"))?;
                }
                return Ok(());
            }
        }
        if let Some(ref pb) = self.pinned_bulk {
            let buf = pb.lock().unwrap_or_else(|e| e.into_inner());
            if n_bytes <= buf.len() {
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), buf.host_ptr(), n_bytes);
                    drv.check("cuMemcpyHtoDAsync_v2(pinned_bulk)", {
                        (drv.cu_memcpy_htod_async_v2)(
                            dst_dev,
                            buf.host_ptr().cast(),
                            n_bytes,
                            stream.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU pinned_bulk H2D: {e}"))?;
                }
                return Ok(());
            }
        }
        drv.check("cuMemcpyHtoDAsync_v2", unsafe {
            (drv.cu_memcpy_htod_async_v2)(dst_dev, src.as_ptr().cast(), n_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D: {e}"))
    }

    /// Fast bulk pinned D2H helper (`<= 32 MiB`) avoiding slow Windows pageable D2H bounce staging.
    fn d2h_f32_fast(&self, dst: &mut [f32], src_dev: u64) -> Result<(), String> {
        let n_bytes = std::mem::size_of_val(dst);
        let drv = self.ctx.driver();
        if n_bytes >= 64 * 1024 {
            if let Some(ref pb) = self.pinned_bulk {
                let buf = pb.lock().unwrap_or_else(|e| e.into_inner());
                if n_bytes <= buf.len() {
                    drv.check("cuMemcpyDtoH_v2(pinned_bulk)", unsafe {
                        (drv.cu_memcpy_dtoh_v2)(buf.host_ptr().cast(), src_dev, n_bytes)
                    })
                    .map_err(|e| format!("GPU pinned_bulk D2H: {e}"))?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            buf.host_ptr(),
                            dst.as_mut_ptr().cast::<u8>(),
                            n_bytes,
                        );
                    }
                    return Ok(());
                }
            }
        }
        drv.check("cuMemcpyDtoH_v2", unsafe {
            (drv.cu_memcpy_dtoh_v2)(dst.as_mut_ptr().cast(), src_dev, n_bytes)
        })
        .map_err(|e| format!("GPU D2H: {e}"))
    }

    /// Executes a VRAM-resident linear op (`M == 1` GEMV or `M > 1` GEMM) directly from
    /// `vram_weight_meta` without touching host DDR5 `static_cache`!
    pub fn try_gpu_linear_resident(
        &self,
        tensor_name: &str,
        a: &[f32],
        c: &mut [f32],
        m: usize,
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let Some((w_buf, rows, cols, quant, layout)) = self.get_resident_weight(tensor_name) else {
            return Ok(false);
        };
        let Some(oflo_q) = quant_to_cuda_format(quant) else {
            return Ok(false);
        };
        if cols * m != a.len() || rows * m != c.len() {
            return Err(format!(
                "resident GPU shape mismatch for '{tensor_name}': [{rows},{cols}] vs m={m}"
            ));
        }
        let a_bytes = std::mem::size_of_val(a);
        let c_bytes = std::mem::size_of_val(c);
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let a_ptr = ensure_dev_buf(&self.ctx, &mut sc.x_dev, a_bytes, 64 * 1024)?;
        let c_ptr = ensure_dev_buf(&self.ctx, &mut sc.y_dev, c_bytes, 64 * 1024)?;
        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        self.h2d_f32_fast(a_ptr.as_raw(), a, stream)?;
        Self::enqueue_linear(
            disp, stream, w_buf.dev_ptr().as_raw(), a_ptr.as_raw(), c_ptr.as_raw(),
            m, rows, cols, quant, oflo_q, layout, 1.0,
        )?;
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync resident linear: {e}"))?;
        self.d2h_f32_fast(c, c_ptr.as_raw())?;
        Ok(true)
    }

    fn get_or_upload_weight(
        &self,
        tensor_name: &str,
        raw_weights: &[u8],
    ) -> Result<Option<Arc<CudaDeviceBuffer>>, String> {
        if let Some(hit) = self
            .vram_weight_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(tensor_name)
            .cloned()
        {
            return Ok(Some(hit));
        }
        let reserved = {
            let mut budget = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
            budget
                .try_reserve(VramAllocationKind::StaticWeights, raw_weights.len() as u64)
                .is_ok()
        };
        if !reserved {
            return Ok(None);
        }
        let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), raw_weights.len())
            .map_err(|e| format!("GPU alloc '{tensor_name}': {e}"))?;
        buf.copy_from_host_async(raw_weights, &self.streams.compute)
            .map_err(|e| format!("GPU H2D '{tensor_name}': {e}"))?;
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync upload '{tensor_name}': {e}"))?;
        let buf = Arc::new(buf);
        self.vram_weight_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tensor_name.to_string(), Arc::clone(&buf));
        Ok(Some(buf))
    }

    /// Uploads (once, WDDM-budget guarded via `oflo_tensor::WddmVramBudget`) and runs quantized
    /// GEMV directly on the RTX 5080 (`sm_120`/`sm_100`/`sm_8x`) using reusable device scratch
    /// buffers (zero `cuMemAlloc` in steady state).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_gemv(
        &self,
        tensor_name: &str,
        raw_weights: &[u8],
        x: &[f32],
        y: &mut [f32],
        rows: usize,
        cols: usize,
        quant: QuantFormat,
        layout: WeightLayout,
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let Some(oflo_q) = quant_to_cuda_format(quant) else {
            return Ok(false);
        };
        let Some(w_buf) = self.get_or_upload_weight(tensor_name, raw_weights)? else {
            return Ok(false);
        };

        let x_bytes_len = std::mem::size_of_val(x);
        let y_bytes_len = std::mem::size_of_val(y);
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if sc.x_dev.as_ref().is_none_or(|b| b.len() < x_bytes_len) {
            sc.x_dev = Some(
                CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), x_bytes_len.max(64 * 1024))
                    .map_err(|e| format!("GPU alloc x scratch: {e}"))?,
            );
        }
        if sc.y_dev.as_ref().is_none_or(|b| b.len() < y_bytes_len) {
            sc.y_dev = Some(
                CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), y_bytes_len.max(64 * 1024))
                    .map_err(|e| format!("GPU alloc y scratch: {e}"))?,
            );
        }

        let x_ptr = sc.x_dev.as_ref().unwrap().dev_ptr();
        let y_ptr = sc.y_dev.as_ref().unwrap().dev_ptr();
        let x_raw_bytes =
            unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x_bytes_len) };
        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        self.ctx
            .driver()
            .check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.ctx.driver().cu_memcpy_htod_async_v2)(
                    x_ptr.as_raw(),
                    x_raw_bytes.as_ptr().cast(),
                    x_bytes_len,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU H2D x: {e}"))?;

        let desc = OfloGemvDesc {
            weight_ptr: w_buf.dev_ptr().as_raw(),
            x_ptr: x_ptr.as_raw(),
            y_ptr: y_ptr.as_raw(),
            rows: rows as u32,
            cols: cols as u32,
            quant_format: oflo_q as u16,
            weight_layout: weight_layout_to_cuda(layout) as u8,
            x_dtype: OfloActivationDtype::F32 as u8,
            y_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            scale: 1.0,
            _pad2: 0,
        };

        let is_iq = matches!(
            quant,
            QuantFormat::IQ4XS
                | QuantFormat::IQ4NL
                | QuantFormat::IQ3S
                | QuantFormat::IQ3XXS
                | QuantFormat::IQ2XXS
                | QuantFormat::IQ2XS
                | QuantFormat::IQ2S
                | QuantFormat::IQ1S
                | QuantFormat::IQ1M
        );
        let launch_res = unsafe {
            if is_iq {
                disp.gemv_iq(stream, desc)
            } else {
                disp.gemv(stream, desc)
            }
        };
        if launch_res.is_err() {
            return Ok(false);
        }
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync compute stream: {e}"))?;

        self.ctx
            .driver()
            .check("cuMemcpyDtoH_v2", unsafe {
                (self.ctx.driver().cu_memcpy_dtoh_v2)(
                    y.as_mut_ptr().cast(),
                    y_ptr.as_raw(),
                    y_bytes_len,
                )
            })
            .map_err(|e| format!("GPU D2H y: {e}"))?;
        Ok(true)
    }

    /// Batched fused-dequant GPU GEMM (`[M, K] x [N, K]^T -> [M, N]`):
    /// - `M >= 64`: Blackwell `sm_120a` Tensor Core `gemm_bf16_mma` for peak prefill throughput.
    /// - `M < 64`: Exact FP32-accumulated `gemv_batch` (strict parity for prompts & decode).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_gemm_batch(
        &self,
        tensor_name: &str,
        raw_weights: &[u8],
        a: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        quant: QuantFormat,
        layout: WeightLayout,
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let Some(oflo_q) = quant_to_cuda_format(quant) else {
            return Ok(false);
        };
        let Some(w_buf) = self.get_or_upload_weight(tensor_name, raw_weights)? else {
            return Ok(false);
        };

        let a_bytes_len = std::mem::size_of_val(a);
        let c_bytes_len = std::mem::size_of_val(c);
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if sc.x_dev.as_ref().is_none_or(|b| b.len() < a_bytes_len) {
            sc.x_dev = Some(
                CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), a_bytes_len.max(256 * 1024))
                    .map_err(|e| format!("GPU alloc a scratch: {e}"))?,
            );
        }
        if sc.y_dev.as_ref().is_none_or(|b| b.len() < c_bytes_len) {
            sc.y_dev = Some(
                CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), c_bytes_len.max(256 * 1024))
                    .map_err(|e| format!("GPU alloc c scratch: {e}"))?,
            );
        }
        let a_ptr = sc.x_dev.as_ref().unwrap().dev_ptr();
        let c_ptr = sc.y_dev.as_ref().unwrap().dev_ptr();
        let a_raw = unsafe { std::slice::from_raw_parts(a.as_ptr().cast::<u8>(), a_bytes_len) };
        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        self.ctx
            .driver()
            .check("cuMemcpyHtoDAsync_v2", unsafe {
                (self.ctx.driver().cu_memcpy_htod_async_v2)(
                    a_ptr.as_raw(),
                    a_raw.as_ptr().cast(),
                    a_bytes_len,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU H2D a: {e}"))?;

        let cuda_layout = weight_layout_to_cuda(layout) as u8;
        if m >= 64 {
            let desc = OfloGemmDesc {
                weight_ptr: w_buf.dev_ptr().as_raw(),
                a_ptr: a_ptr.as_raw(),
                c_ptr: c_ptr.as_raw(),
                m: m as u32,
                n: n as u32,
                k: k as u32,
                quant_format: oflo_q as u16,
                weight_layout: cuda_layout,
                a_dtype: OfloActivationDtype::F32 as u8,
                c_dtype: OfloActivationDtype::F32 as u8,
                accumulate: 0,
                _pad: 0,
                alpha: 1.0,
                beta: 0.0,
            };
            if unsafe { disp.gemm_bf16_mma(stream, desc) }.is_err() {
                return Ok(false);
            }
        } else {
            let mut row_off = 0usize;
            while row_off < m {
                let chunk_m = (m - row_off).min(8);
                let desc = OfloGemmDesc {
                    weight_ptr: w_buf.dev_ptr().as_raw(),
                    a_ptr: a_ptr.as_raw() + (row_off * k * 4) as u64,
                    c_ptr: c_ptr.as_raw() + (row_off * n * 4) as u64,
                    m: chunk_m as u32,
                    n: n as u32,
                    k: k as u32,
                    quant_format: oflo_q as u16,
                    weight_layout: cuda_layout,
                    a_dtype: OfloActivationDtype::F32 as u8,
                    c_dtype: OfloActivationDtype::F32 as u8,
                    accumulate: 0,
                    _pad: 0,
                    alpha: 1.0,
                    beta: 0.0,
                };
                if unsafe { disp.gemv_batch(stream, desc) }.is_err() {
                    return Ok(false);
                }
                row_off += chunk_m;
            }
        }
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync gemm stream: {e}"))?;

        self.ctx
            .driver()
            .check("cuMemcpyDtoH_v2", unsafe {
                (self.ctx.driver().cu_memcpy_dtoh_v2)(
                    c.as_mut_ptr().cast(),
                    c_ptr.as_raw(),
                    c_bytes_len,
                )
            })
            .map_err(|e| format!("GPU D2H c: {e}"))?;
        Ok(true)
    }

    /// Helper to enqueue one GPU GEMV (`M == 1`) or GEMM (`M > 1`) onto `compute` stream without syncing.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_linear(
        disp: &KernelDispatcher,
        stream: oflo_cuda::CudaStreamHandle,
        w_ptr: u64,
        a_ptr: u64,
        c_ptr: u64,
        m: usize,
        n: usize,
        k: usize,
        quant: QuantFormat,
        oflo_q: OfloQuantFormat,
        layout: WeightLayout,
        alpha: f32,
    ) -> Result<(), String> {
        let cuda_layout = weight_layout_to_cuda(layout) as u8;
        if m == 1 {
            let desc = OfloGemvDesc {
                weight_ptr: w_ptr,
                x_ptr: a_ptr,
                y_ptr: c_ptr,
                rows: n as u32,
                cols: k as u32,
                quant_format: oflo_q as u16,
                weight_layout: cuda_layout,
                x_dtype: OfloActivationDtype::F32 as u8,
                y_dtype: OfloActivationDtype::F32 as u8,
                accumulate: 0,
                _pad: 0,
                scale: alpha,
                _pad2: 0,
            };
            let is_iq = matches!(
                quant,
                QuantFormat::IQ4XS
                    | QuantFormat::IQ4NL
                    | QuantFormat::IQ3S
                    | QuantFormat::IQ3XXS
                    | QuantFormat::IQ2XXS
                    | QuantFormat::IQ2XS
                    | QuantFormat::IQ2S
                    | QuantFormat::IQ1S
                    | QuantFormat::IQ1M
            );
            unsafe {
                if is_iq {
                    disp.gemv_iq(stream, desc)
                } else {
                    disp.gemv(stream, desc)
                }
            }
            .map_err(|e| format!("GPU enqueue gemv: {e}"))
        } else if m >= 64 {
            let desc = OfloGemmDesc {
                weight_ptr: w_ptr,
                a_ptr,
                c_ptr,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                quant_format: oflo_q as u16,
                weight_layout: cuda_layout,
                a_dtype: OfloActivationDtype::F32 as u8,
                c_dtype: OfloActivationDtype::F32 as u8,
                accumulate: 0,
                _pad: 0,
                alpha,
                beta: 0.0,
            };
            unsafe { disp.gemm_bf16_mma(stream, desc) }
                .map_err(|e| format!("GPU enqueue gemm_bf16_mma: {e}"))
        } else {
            let mut row_off = 0usize;
            while row_off < m {
                let cm = (m - row_off).min(8);
                let desc = OfloGemmDesc {
                    weight_ptr: w_ptr,
                    a_ptr: a_ptr + (row_off * k * 4) as u64,
                    c_ptr: c_ptr + (row_off * n * 4) as u64,
                    m: cm as u32,
                    n: n as u32,
                    k: k as u32,
                    quant_format: oflo_q as u16,
                    weight_layout: cuda_layout,
                    a_dtype: OfloActivationDtype::F32 as u8,
                    c_dtype: OfloActivationDtype::F32 as u8,
                    accumulate: 0,
                    _pad: 0,
                    alpha,
                    beta: 0.0,
                };
                unsafe { disp.gemv_batch(stream, desc) }
                    .map_err(|e| format!("GPU enqueue gemv_batch: {e}"))?;
                row_off += cm;
            }
            Ok(())
        }
    }

    /// Resolves a 2D static weight from `vram_weight_meta` in O(1) with ZERO host RAM access;
    /// on first miss, loads/repacks from `store`, uploads to GDDR7 VRAM, caches metadata, and
    /// evicts the duplicate host DDR5 copy immediately!
    fn resolve_weight(
        &self,
        store: &GgufWeightStore,
        tensor_name: &str,
    ) -> Result<Option<ResidentWeightEntry>, String> {
        if let Some(hit) = self.get_resident_weight(tensor_name) {
            return Ok(Some(hit));
        }
        let (bytes, rows, cols, quant, layout) = store.get_matrix_bytes(tensor_name)?;
        let Some(buf) = self.get_or_upload_weight(tensor_name, &bytes)? else {
            return Ok(None);
        };
        let entry = (buf, rows, cols, quant, layout);
        self.vram_weight_meta
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(tensor_name.to_string(), entry.clone());
        store.evict_static_host_copy(tensor_name);
        Ok(Some(entry))
    }

    /// Fused `T = 1` Hyper-Connection projection (`hc_down_inject * inv_cnt -> SiLU -> hc_up`)
    /// in **1 single WDDM stream sync** using VRAM-resident weights + pinned H2D staging!
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_hc_t1(
        &self,
        store: &GgufWeightStore,
        down_name: &str,
        up_name: &str,
        tilde_r: &[f32],
        lr: usize,
        cnt: usize,
        inv_cnt: f32,
        di_tail_out: &mut [f32],
        up_out: &mut [f32],
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let (Some((dw_buf, _, _, down_q, down_layout)), Some((uw_buf, _, _, up_q, up_layout))) = (
            self.resolve_weight(store, down_name)?,
            self.resolve_weight(store, up_name)?,
        ) else {
            return Ok(false);
        };
        let (Some(dq), Some(uq)) = (quant_to_cuda_format(down_q), quant_to_cuda_format(up_q)) else {
            return Ok(false);
        };
        let stream_w = tilde_r.len();
        let di_dim = lr + cnt;
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let x_ptr = ensure_dev_buf(&self.ctx, &mut sc.x_dev, stream_w * 4, 64 * 1024)?;
        let di_ptr = ensure_dev_buf(&self.ctx, &mut sc.mid_dev, di_dim * 4, 16 * 1024)?;
        let silu_ptr = ensure_dev_buf(&self.ctx, &mut sc.mid2_dev, lr * 4, 16 * 1024)?;
        let up_ptr = ensure_dev_buf(&self.ctx, &mut sc.y_dev, stream_w * 4, 64 * 1024)?;
        if sc.ones_dev.as_ref().is_none_or(|b| b.len() < lr * 4) {
            let ones = vec![1.0_f32; lr.max(512)];
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), ones.len() * 4)
                .map_err(|e| format!("GPU alloc ones: {e}"))?;
            let raw = unsafe {
                std::slice::from_raw_parts(ones.as_ptr().cast::<u8>(), ones.len() * 4)
            };
            buf.copy_from_host_async(raw, &self.streams.compute)
                .map_err(|e| format!("GPU H2D ones: {e}"))?;
            sc.ones_dev = Some(buf);
        }
        let ones_ptr = sc.ones_dev.as_ref().unwrap().dev_ptr();

        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();
        self.h2d_f32_fast(x_ptr.as_raw(), tilde_r, stream)?;

        Self::enqueue_linear(
            disp, stream, dw_buf.dev_ptr().as_raw(), x_ptr.as_raw(), di_ptr.as_raw(),
            1, di_dim, stream_w, down_q, dq, down_layout, inv_cnt,
        )?;
        unsafe { disp.swiglu_f32(stream, di_ptr, ones_ptr, silu_ptr, lr as u32) }
            .map_err(|e| format!("GPU hc swiglu: {e}"))?;
        Self::enqueue_linear(
            disp, stream, uw_buf.dev_ptr().as_raw(), silu_ptr.as_raw(), up_ptr.as_raw(),
            1, stream_w, lr, up_q, uq, up_layout, 1.0,
        )?;

        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync hc_t1: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(hc_up)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(up_out.as_mut_ptr().cast(), up_ptr.as_raw(), stream_w * 4)
        })
        .map_err(|e| format!("GPU D2H hc_up: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(hc_inj)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(
                di_tail_out.as_mut_ptr().cast(),
                di_ptr.as_raw() + (lr * 4) as u64,
                cnt * 4,
            )
        })
        .map_err(|e| format!("GPU D2H hc_inj: {e}"))?;
        Ok(true)
    }

    /// Fused shared-input 2-output linear projection (`attn_qkv_gate` + `ssm_beta_alpha`)
    /// in **1 H2D + 1 WDDM sync** directly from VRAM-resident weights!
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_dual_gemm_batch(
        &self,
        store: &GgufWeightStore,
        name1: &str,
        name2: &str,
        x: &[f32],
        m: usize,
        y1: &mut [f32],
        y2: &mut [f32],
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let (Some((wb1, n1, k, q1, l1)), Some((wb2, n2, _, q2, l2))) = (
            self.resolve_weight(store, name1)?,
            self.resolve_weight(store, name2)?,
        ) else {
            return Ok(false);
        };
        let (Some(oq1), Some(oq2)) = (quant_to_cuda_format(q1), quant_to_cuda_format(q2)) else {
            return Ok(false);
        };
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let x_bytes = std::mem::size_of_val(x);
        let y1_bytes = std::mem::size_of_val(y1);
        let y2_bytes = std::mem::size_of_val(y2);
        let x_ptr = ensure_dev_buf(&self.ctx, &mut sc.x_dev, x_bytes, 64 * 1024)?;
        let y1_ptr = ensure_dev_buf(&self.ctx, &mut sc.y_dev, y1_bytes, 64 * 1024)?;
        let y2_ptr = ensure_dev_buf(&self.ctx, &mut sc.y2_dev, y2_bytes, 16 * 1024)?;

        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();
        self.h2d_f32_fast(x_ptr.as_raw(), x, stream)?;

        Self::enqueue_linear(disp, stream, wb1.dev_ptr().as_raw(), x_ptr.as_raw(), y1_ptr.as_raw(), m, n1, k, q1, oq1, l1, 1.0)?;
        Self::enqueue_linear(disp, stream, wb2.dev_ptr().as_raw(), x_ptr.as_raw(), y2_ptr.as_raw(), m, n2, k, q2, oq2, l2, 1.0)?;

        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync dual_gemm: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(dual_y1)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(y1.as_mut_ptr().cast(), y1_ptr.as_raw(), y1_bytes)
        })
        .map_err(|e| format!("GPU D2H dual_y1: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(dual_y2)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(y2.as_mut_ptr().cast(), y2_ptr.as_raw(), y2_bytes)
        })
        .map_err(|e| format!("GPU D2H dual_y2: {e}"))?;
        Ok(true)
    }

    /// Fused shared-input 3-output linear projection (`attn_q` + `attn_k` + `attn_v`)
    /// in **1 H2D + 1 WDDM sync** directly from VRAM-resident weights!
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_triple_gemm_batch(
        &self,
        store: &GgufWeightStore,
        name1: &str,
        name2: &str,
        name3: &str,
        x: &[f32],
        m: usize,
        y1: &mut [f32],
        y2: &mut [f32],
        y3: &mut [f32],
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let (Some((wb1, n1, k, q1, l1)), Some((wb2, n2, _, q2, l2)), Some((wb3, n3, _, q3, l3))) = (
            self.resolve_weight(store, name1)?,
            self.resolve_weight(store, name2)?,
            self.resolve_weight(store, name3)?,
        ) else {
            return Ok(false);
        };
        let (Some(oq1), Some(oq2), Some(oq3)) = (
            quant_to_cuda_format(q1),
            quant_to_cuda_format(q2),
            quant_to_cuda_format(q3),
        ) else {
            return Ok(false);
        };
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let x_bytes = std::mem::size_of_val(x);
        let y1_bytes = std::mem::size_of_val(y1);
        let y2_bytes = std::mem::size_of_val(y2);
        let y3_bytes = std::mem::size_of_val(y3);
        let x_ptr = ensure_dev_buf(&self.ctx, &mut sc.x_dev, x_bytes, 64 * 1024)?;
        let y1_ptr = ensure_dev_buf(&self.ctx, &mut sc.y_dev, y1_bytes, 64 * 1024)?;
        let y2_ptr = ensure_dev_buf(&self.ctx, &mut sc.y2_dev, y2_bytes, 16 * 1024)?;
        let y3_ptr = ensure_dev_buf(&self.ctx, &mut sc.y3_dev, y3_bytes, 16 * 1024)?;

        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();
        self.h2d_f32_fast(x_ptr.as_raw(), x, stream)?;

        Self::enqueue_linear(disp, stream, wb1.dev_ptr().as_raw(), x_ptr.as_raw(), y1_ptr.as_raw(), m, n1, k, q1, oq1, l1, 1.0)?;
        Self::enqueue_linear(disp, stream, wb2.dev_ptr().as_raw(), x_ptr.as_raw(), y2_ptr.as_raw(), m, n2, k, q2, oq2, l2, 1.0)?;
        Self::enqueue_linear(disp, stream, wb3.dev_ptr().as_raw(), x_ptr.as_raw(), y3_ptr.as_raw(), m, n3, k, q3, oq3, l3, 1.0)?;

        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync tri_gemm: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(tri_y1)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(y1.as_mut_ptr().cast(), y1_ptr.as_raw(), y1_bytes)
        })
        .map_err(|e| format!("GPU D2H tri_y1: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(tri_y2)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(y2.as_mut_ptr().cast(), y2_ptr.as_raw(), y2_bytes)
        })
        .map_err(|e| format!("GPU D2H tri_y2: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(tri_y3)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(y3.as_mut_ptr().cast(), y3_ptr.as_raw(), y3_bytes)
        })
        .map_err(|e| format!("GPU D2H tri_y3: {e}"))?;
        Ok(true)
    }

    /// Fused MoE Router + Shared Expert (`router`, `shexp_gate`, `shexp_up`, `swiglu_f32`,
    /// `shexp_down`) in **1 H2D + 5 back-to-back GPU kernels + 1 WDDM sync** directly from VRAM!
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_router_and_shexp(
        &self,
        store: &GgufWeightStore,
        rtr_name: &str,
        n_experts: usize,
        gs_name: &str,
        us_name: &str,
        ds_name: &str,
        shared_dim: usize,
        normed: &[f32],
        m: usize,
        d_emb: usize,
        r_logits_out: &mut [f32],
        sh_out: &mut [f32],
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let (
            Some((rw_b, _, _, rtr_q, rtr_l)),
            Some((gw_b, _, _, gs_q, gs_l)),
            Some((uw_b, _, _, us_q, us_l)),
            Some((dw_b, _, _, ds_q, ds_l)),
        ) = (
            self.resolve_weight(store, rtr_name)?,
            self.resolve_weight(store, gs_name)?,
            self.resolve_weight(store, us_name)?,
            self.resolve_weight(store, ds_name)?,
        )
        else {
            return Ok(false);
        };
        let (Some(orq), Some(ogq), Some(ouq), Some(odq)) = (
            quant_to_cuda_format(rtr_q),
            quant_to_cuda_format(gs_q),
            quant_to_cuda_format(us_q),
            quant_to_cuda_format(ds_q),
        ) else {
            return Ok(false);
        };
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let x_bytes = std::mem::size_of_val(normed);
        let r_bytes = std::mem::size_of_val(r_logits_out);
        let sh_bytes = std::mem::size_of_val(sh_out);
        let mid_bytes = m * shared_dim * 4;

        let x_ptr = ensure_dev_buf(&self.ctx, &mut sc.x_dev, x_bytes, 64 * 1024)?;
        let r_ptr = ensure_dev_buf(&self.ctx, &mut sc.y2_dev, r_bytes, 16 * 1024)?;
        let sg_ptr = ensure_dev_buf(&self.ctx, &mut sc.mid_dev, mid_bytes, 64 * 1024)?;
        let su_ptr = ensure_dev_buf(&self.ctx, &mut sc.mid2_dev, mid_bytes, 64 * 1024)?;
        let sh_ptr = ensure_dev_buf(&self.ctx, &mut sc.y_dev, sh_bytes, 64 * 1024)?;

        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();
        drv.check("cuMemcpyHtoDAsync_v2(rtr_sh_x)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(x_ptr.as_raw(), normed.as_ptr().cast(), x_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D rtr_sh_x: {e}"))?;

        Self::enqueue_linear(disp, stream, rw_b.dev_ptr().as_raw(), x_ptr.as_raw(), r_ptr.as_raw(), m, n_experts, d_emb, rtr_q, orq, rtr_l, 1.0)?;
        Self::enqueue_linear(disp, stream, gw_b.dev_ptr().as_raw(), x_ptr.as_raw(), sg_ptr.as_raw(), m, shared_dim, d_emb, gs_q, ogq, gs_l, 1.0)?;
        Self::enqueue_linear(disp, stream, uw_b.dev_ptr().as_raw(), x_ptr.as_raw(), su_ptr.as_raw(), m, shared_dim, d_emb, us_q, ouq, us_l, 1.0)?;
        unsafe { disp.swiglu_f32(stream, sg_ptr, su_ptr, sg_ptr, (m * shared_dim) as u32) }
            .map_err(|e| format!("GPU shexp swiglu: {e}"))?;
        Self::enqueue_linear(disp, stream, dw_b.dev_ptr().as_raw(), sg_ptr.as_raw(), sh_ptr.as_raw(), m, d_emb, shared_dim, ds_q, odq, ds_l, 1.0)?;

        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync rtr_shexp: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(rtr_out)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(r_logits_out.as_mut_ptr().cast(), r_ptr.as_raw(), r_bytes)
        })
        .map_err(|e| format!("GPU D2H rtr_out: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(sh_out)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(sh_out.as_mut_ptr().cast(), sh_ptr.as_raw(), sh_bytes)
        })
        .map_err(|e| format!("GPU D2H sh_out: {e}"))?;
        Ok(true)
    }

    /// Executes 1 Gated DeltaNet SSM layer entirely in GDDR7 VRAM with **ZERO intermediate
    /// `conv_out` D2H/H2D roundtrip**:
    /// - `T == 1`: single-launch `conv1d_silu` + `deltanet_recurrent_decode` directly on `qkv`.
    /// - `T > 1`: pre-split contiguous `q_in`, `k_in`, `v_in` -> 3 channel-sliced bit-exact
    ///   `deltanet_conv1d_silu` calls -> immediate `deltanet_wy_prefill` in **1 single sync**!
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_deltanet(
        &self,
        seq_id: u32,
        ssm_idx: usize,
        batch_tokens: usize,
        q_in: &[f32],
        k_in: &[f32],
        v_in: &[f32],
        beta_batch: &[f32],
        decay_batch: &[f32],
        conv_w: Option<&[f32]>,
        conv_kernel: usize,
        n_qk_groups: usize,
        n_v_heads: usize,
        state_size: usize,
        eps: f32,
        out_y: &mut [f32],
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let mut guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(false);
        };
        if ssm_idx >= pool.num_layers || state_size > 128 {
            return Ok(false);
        }
        let q_len = n_qk_groups * state_size;
        let v_len = n_v_heads * state_size;
        let qkv_dim = 2 * q_len + v_len;
        if qkv_dim != pool.conv_channels {
            return Ok(false);
        }

        // Ensure per-sequence VRAM SSM & conv1d state buffers exist (allocated once per seq_id).
        if !pool.seq_states.contains_key(&seq_id) {
            let st_bytes = pool.num_heads * pool.state_dim * pool.state_dim * 4;
            let cv_bytes = pool.conv_channels * pool.conv_km1 * 4;
            let total_bytes = (pool.num_layers * (st_bytes + cv_bytes)) as u64;
            let ok = {
                let mut b = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
                b.try_reserve(VramAllocationKind::KvAndSsmState, total_bytes)
                    .is_ok()
            };
            if !ok {
                return Ok(false);
            }
            let mut sts = Vec::with_capacity(pool.num_layers);
            let mut cvs = Vec::with_capacity(pool.num_layers);
            for _ in 0..pool.num_layers {
                let s = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), st_bytes)
                    .map_err(|e| format!("GPU alloc SSM state: {e}"))?;
                s.zero_async(&self.streams.compute)
                    .map_err(|e| format!("GPU zero SSM state: {e}"))?;
                let c = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), cv_bytes)
                    .map_err(|e| format!("GPU alloc SSM conv: {e}"))?;
                c.zero_async(&self.streams.compute)
                    .map_err(|e| format!("GPU zero SSM conv: {e}"))?;
                sts.push(s);
                cvs.push(c);
            }
            pool.seq_states.insert(seq_id, (sts, cvs));
        }

        // Upload layer conv1d weights once into VRAM.
        if let Some(cw) = conv_w {
            if let std::collections::hash_map::Entry::Vacant(e) = pool.conv_weights.entry(ssm_idx) {
                let cw_bytes = std::mem::size_of_val(cw);
                let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), cw_bytes)
                    .map_err(|e| format!("GPU alloc conv_w: {e}"))?;
                let raw = unsafe { std::slice::from_raw_parts(cw.as_ptr().cast::<u8>(), cw_bytes) };
                buf.copy_from_host_async(raw, &self.streams.compute)
                    .map_err(|e| format!("GPU H2D conv_w: {e}"))?;
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync conv_w: {e}"))?;
                e.insert(buf);
            }
        }

        let stream = self.streams.compute.raw();
        let q_bytes = batch_tokens * q_len * 4;
        let v_bytes = batch_tokens * v_len * 4;
        let beta_bytes = batch_tokens * n_v_heads * 4;
        let out_bytes = batch_tokens * v_len * 4;

        let q_in_ptr = ensure_dev_buf(&self.ctx, &mut pool.q_in_dev, q_bytes, 64 * 1024)?;
        let k_in_ptr = ensure_dev_buf(&self.ctx, &mut pool.k_in_dev, q_bytes, 64 * 1024)?;
        let v_in_ptr = ensure_dev_buf(&self.ctx, &mut pool.v_in_dev, v_bytes, 64 * 1024)?;
        let q_out_ptr = ensure_dev_buf(&self.ctx, &mut pool.q_dev, q_bytes, 64 * 1024)?;
        let k_out_ptr = ensure_dev_buf(&self.ctx, &mut pool.k_dev, q_bytes, 64 * 1024)?;
        let v_out_ptr = ensure_dev_buf(&self.ctx, &mut pool.v_dev, v_bytes, 64 * 1024)?;
        let beta_ptr = ensure_dev_buf(&self.ctx, &mut pool.beta_dev, beta_bytes, 4096)?;
        let decay_ptr = ensure_dev_buf(&self.ctx, &mut pool.decay_dev, beta_bytes, 4096)?;
        let out_ptr = ensure_dev_buf(&self.ctx, &mut pool.out_dev, out_bytes, 64 * 1024)?;

        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();
        drv.check("cuMemcpyHtoDAsync_v2(ssm_q)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(q_in_ptr.as_raw(), q_in.as_ptr().cast(), q_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D ssm_q: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(ssm_k)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(k_in_ptr.as_raw(), k_in.as_ptr().cast(), q_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D ssm_k: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(ssm_v)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(v_in_ptr.as_raw(), v_in.as_ptr().cast(), v_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D ssm_v: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(beta)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(beta_ptr.as_raw(), beta_batch.as_ptr().cast(), beta_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D beta: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(decay)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(decay_ptr.as_raw(), decay_batch.as_ptr().cast(), beta_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D decay: {e}"))?;

        let (state_ptr, conv_state_ptr) = {
            let (sts, cvs) = pool.seq_states.get(&seq_id).unwrap();
            (sts[ssm_idx].dev_ptr(), cvs[ssm_idx].dev_ptr())
        };

        // Channel-sliced causal depthwise conv1d + SiLU (0 ULP identical to full [q|k|v],
        // ZERO intermediate sync, ZERO D2H/H2D de-interleave!).
        let (act_q, act_k, act_v) = if let Some(cw_buf) = pool.conv_weights.get(&ssm_idx) {
            let km1 = pool.conv_km1;
            let cs_q = conv_state_ptr;
            let cs_k = conv_state_ptr.offset((q_len * km1 * 4) as u64);
            let cs_v = conv_state_ptr.offset((2 * q_len * km1 * 4) as u64);
            let cw_q = cw_buf.dev_ptr();
            let cw_k = cw_q.offset((q_len * conv_kernel * 4) as u64);
            let cw_v = cw_q.offset((2 * q_len * conv_kernel * 4) as u64);
            unsafe {
                disp.deltanet_conv1d_silu(
                    stream, q_in_ptr, cs_q, cw_q, CudaDevicePtr::null(), q_out_ptr,
                    batch_tokens as u32, q_len as u32, conv_kernel as u32, 1,
                )
                .map_err(|e| format!("GPU deltanet_conv1d_silu(q): {e}"))?;
                disp.deltanet_conv1d_silu(
                    stream, k_in_ptr, cs_k, cw_k, CudaDevicePtr::null(), k_out_ptr,
                    batch_tokens as u32, q_len as u32, conv_kernel as u32, 1,
                )
                .map_err(|e| format!("GPU deltanet_conv1d_silu(k): {e}"))?;
                disp.deltanet_conv1d_silu(
                    stream, v_in_ptr, cs_v, cw_v, CudaDevicePtr::null(), v_out_ptr,
                    batch_tokens as u32, v_len as u32, conv_kernel as u32, 1,
                )
                .map_err(|e| format!("GPU deltanet_conv1d_silu(v): {e}"))?;
            }
            (q_out_ptr, k_out_ptr, v_out_ptr)
        } else {
            (q_in_ptr, k_in_ptr, v_in_ptr)
        };

        let l2_flags: u32 = ((n_qk_groups as u32) << 16) | 3u32;
        if batch_tokens == 1 {
            unsafe {
                disp.deltanet_recurrent_decode(
                    stream,
                    act_q,
                    act_k,
                    act_v,
                    beta_ptr,
                    decay_ptr,
                    state_ptr,
                    out_ptr,
                    1,
                    n_v_heads as u32,
                    state_size as u32,
                    state_size as u32,
                    l2_flags,
                    eps,
                )
            }
            .map_err(|e| format!("GPU deltanet_recurrent_decode: {e}"))?;
        } else {
            unsafe {
                disp.deltanet_wy_prefill(
                    stream,
                    act_q,
                    act_k,
                    act_v,
                    beta_ptr,
                    decay_ptr,
                    state_ptr,
                    out_ptr,
                    batch_tokens as u32,
                    n_v_heads as u32,
                    state_size as u32,
                    state_size as u32,
                    l2_flags,
                    eps,
                )
            }
            .map_err(|e| format!("GPU deltanet_wy_prefill: {e}"))?;
        }

        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync deltanet: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(ssm_y)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(out_y.as_mut_ptr().cast(), out_ptr.as_raw(), out_bytes)
        })
        .map_err(|e| format!("GPU D2H ssm_y: {e}"))?;
        Ok(true)
    }

    pub fn ssm_checkpoint(&self, seq_id: u32) -> Result<Option<u16>, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(None);
        };
        let mut guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(None);
        };
        let Some((sts, cvs)) = pool.seq_states.get(&seq_id) else {
            return Ok(None);
        };
        let slot = pool.next_snap_slot;
        pool.next_snap_slot = slot.wrapping_add(1).max(1);
        let mut snap = Vec::with_capacity(sts.len());
        let stream = self.streams.compute.raw();
        for (s, c) in sts.iter().zip(cvs.iter()) {
            let s_copy = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), s.len())
                .map_err(|e| format!("GPU alloc SSM snap: {e}"))?;
            let c_copy = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), c.len())
                .map_err(|e| format!("GPU alloc conv snap: {e}"))?;
            unsafe {
                disp.d2d_copy_u128(stream, s.dev_ptr(), s_copy.dev_ptr(), s.len() as u64)
                    .map_err(|e| format!("GPU snap D2D s: {e}"))?;
                disp.d2d_copy_u128(stream, c.dev_ptr(), c_copy.dev_ptr(), c.len() as u64)
                    .map_err(|e| format!("GPU snap D2D c: {e}"))?;
            }
            snap.push((s_copy, c_copy));
        }
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU snap sync: {e}"))?;
        pool.snapshots.insert((seq_id, slot), snap);
        Ok(Some(slot))
    }

    pub fn ssm_rollback(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String> {
        let mut guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(());
        };
        if new_kv_len == 0 {
            // Free transient sequences when > 1 sequence exists so VRAM never leaks across seq_ids!
            if pool.seq_states.len() > 1 {
                if pool.seq_states.remove(&seq_id).is_some() {
                    let st_bytes = pool.num_heads * pool.state_dim * pool.state_dim * 4;
                    let cv_bytes = pool.conv_channels * pool.conv_km1 * 4;
                    let total_bytes = (pool.num_layers * (st_bytes + cv_bytes)) as u64;
                    let mut b = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
                    b.release(VramAllocationKind::KvAndSsmState, total_bytes);
                }
            } else if let Some((sts, cvs)) = pool.seq_states.get(&seq_id) {
                for (s, c) in sts.iter().zip(cvs.iter()) {
                    s.zero_async(&self.streams.compute)
                        .map_err(|e| format!("GPU zero SSM state: {e}"))?;
                    c.zero_async(&self.streams.compute)
                        .map_err(|e| format!("GPU zero SSM conv: {e}"))?;
                }
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU rollback sync: {e}"))?;
            }
            pool.snapshots.retain(|&(sid, _), _| sid != seq_id);
        } else if let (Some(slot), Some(ref disp)) = (checkpoint_slot, &self.dispatcher) {
            if let (Some(snap), Some((sts, cvs))) = (
                pool.snapshots.get(&(seq_id, slot)),
                pool.seq_states.get(&seq_id),
            ) {
                let stream = self.streams.compute.raw();
                for ((sc, cc), (s, c)) in snap.iter().zip(sts.iter().zip(cvs.iter())) {
                    unsafe {
                        disp.d2d_copy_u128(stream, sc.dev_ptr(), s.dev_ptr(), s.len() as u64)
                            .map_err(|e| format!("GPU restore D2D s: {e}"))?;
                        disp.d2d_copy_u128(stream, cc.dev_ptr(), c.dev_ptr(), c.len() as u64)
                            .map_err(|e| format!("GPU restore D2D c: {e}"))?;
                    }
                }
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU restore sync: {e}"))?;
            }
        }
        Ok(())
    }

    /// Releases transient sequence FP16 KV pools from GDDR7 VRAM when `new_kv_len == 0` and
    /// more than 1 sequence is resident (prevents 160 MiB/seq leaks across benchmark/server seqs!).
    pub fn kv_rollback(&self, seq_id: u32, new_kv_len: usize) {
        if new_kv_len != 0 {
            return;
        }
        let mut guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return;
        };
        if pool.seq_kv.len() > 1 && pool.seq_kv.remove(&seq_id).is_some() {
            let layer_kv_bytes = pool.max_pages * pool.page_tokens * pool.n_kv * pool.head_dim * 2;
            let total_bytes = (pool.num_layers * 2 * layer_kv_bytes) as u64;
            let mut b = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
            b.release(VramAllocationKind::KvAndSsmState, total_bytes);
        }
    }

    /// Fused `T == 1` GPU-resident Gated DeltaNet SSM decode (ZERO Q/K/V D2H or H2D!!):
    /// 1. `attn_qkv_gate` + `ssm_beta_alpha` + `deltanet_conv1d_silu(qkv[0..8192])` -> 1 sync -> D2H ONLY `ba` (256B) + `gate` (16KB).
    /// 2. H2D `beta, decay` (256B) -> `deltanet_recurrent_decode` + `rmsnorm_f32(32x128)` -> 1 sync -> D2H `ssm_normed` (16KB).
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_deltanet_t1_fused(
        &self,
        store: &GgufWeightStore,
        seq_id: u32,
        ssm_idx: usize,
        qkv_gate_name: &str,
        ba_name: &str,
        normed: &[f32],
        ssm_a: &[f32],
        dt_bias: &[f32],
        ssm_norm: &[f32],
        conv_w: Option<&[f32]>,
        conv_kernel: usize,
        n_qk_groups: usize,
        n_v_heads: usize,
        state_size: usize,
        eps: f32,
        out_ssm_normed: &mut [f32],
        out_gate: &mut [f32],
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let (Some((qw_buf, q_rows, q_cols, qq, ql)), Some((bw_buf, b_rows, b_cols, bq, bl))) = (
            self.resolve_weight(store, qkv_gate_name)?,
            self.resolve_weight(store, ba_name)?,
        ) else {
            return Ok(false);
        };
        let (Some(oqq), Some(obq)) = (quant_to_cuda_format(qq), quant_to_cuda_format(bq)) else {
            return Ok(false);
        };
        let mut guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(false);
        };
        let q_len = n_qk_groups * state_size;
        let v_len = n_v_heads * state_size;
        let qkv_dim = 2 * q_len + v_len;
        if ssm_idx >= pool.num_layers
            || state_size > 128
            || qkv_dim != pool.conv_channels
            || q_rows != qkv_dim + v_len
            || q_cols != normed.len()
            || b_cols != normed.len()
        {
            return Ok(false);
        }

        if !pool.seq_states.contains_key(&seq_id) {
            let st_bytes = pool.num_heads * pool.state_dim * pool.state_dim * 4;
            let cv_bytes = pool.conv_channels * pool.conv_km1 * 4;
            let total_bytes = (pool.num_layers * (st_bytes + cv_bytes)) as u64;
            let ok = {
                let mut b = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
                b.try_reserve(VramAllocationKind::KvAndSsmState, total_bytes)
                    .is_ok()
            };
            if !ok {
                return Ok(false);
            }
            let mut sts = Vec::with_capacity(pool.num_layers);
            let mut cvs = Vec::with_capacity(pool.num_layers);
            for _ in 0..pool.num_layers {
                let s = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), st_bytes)
                    .map_err(|e| format!("GPU alloc SSM state: {e}"))?;
                s.zero_async(&self.streams.compute)
                    .map_err(|e| format!("GPU zero SSM state: {e}"))?;
                let c = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), cv_bytes)
                    .map_err(|e| format!("GPU alloc SSM conv: {e}"))?;
                c.zero_async(&self.streams.compute)
                    .map_err(|e| format!("GPU zero SSM conv: {e}"))?;
                sts.push(s);
                cvs.push(c);
            }
            pool.seq_states.insert(seq_id, (sts, cvs));
        }
        if let Some(cw) = conv_w {
            if let std::collections::hash_map::Entry::Vacant(e) = pool.conv_weights.entry(ssm_idx) {
                let cw_bytes = std::mem::size_of_val(cw);
                let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), cw_bytes)
                    .map_err(|e| format!("GPU alloc conv_w: {e}"))?;
                let raw = unsafe { std::slice::from_raw_parts(cw.as_ptr().cast::<u8>(), cw_bytes) };
                buf.copy_from_host_async(raw, &self.streams.compute)
                    .map_err(|e| format!("GPU H2D conv_w: {e}"))?;
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync conv_w: {e}"))?;
                e.insert(buf);
            }
        }
        if let std::collections::hash_map::Entry::Vacant(e) = pool.norm_weights.entry(ssm_idx) {
            let nw_bytes = std::mem::size_of_val(ssm_norm);
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), nw_bytes)
                .map_err(|e| format!("GPU alloc ssm_norm: {e}"))?;
            let raw = unsafe { std::slice::from_raw_parts(ssm_norm.as_ptr().cast::<u8>(), nw_bytes) };
            buf.copy_from_host_async(raw, &self.streams.compute)
                .map_err(|e| format!("GPU H2D ssm_norm: {e}"))?;
            self.streams
                .compute
                .synchronize()
                .map_err(|e| format!("GPU sync ssm_norm: {e}"))?;
            e.insert(buf);
        }

        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let x_ptr = ensure_dev_buf(&self.ctx, &mut sc.x_dev, normed.len() * 4, 64 * 1024)?;
        let qkv_ptr = ensure_dev_buf(&self.ctx, &mut pool.qkv_t1_dev, q_rows * 4, 64 * 1024)?;
        let conv_ptr = ensure_dev_buf(&self.ctx, &mut pool.conv_t1_dev, qkv_dim * 4, 64 * 1024)?;
        let ba_ptr = ensure_dev_buf(&self.ctx, &mut pool.ba_t1_dev, b_rows * 4, 4096)?;
        let beta_ptr = ensure_dev_buf(&self.ctx, &mut pool.beta_dev, n_v_heads * 4, 4096)?;
        let decay_ptr = ensure_dev_buf(&self.ctx, &mut pool.decay_dev, n_v_heads * 4, 4096)?;
        let out_ptr = ensure_dev_buf(&self.ctx, &mut pool.out_dev, v_len * 4, 64 * 1024)?;
        let normed_ptr = ensure_dev_buf(&self.ctx, &mut pool.normed_t1_dev, v_len * 4, 64 * 1024)?;

        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();

        // Phase 1: H2D normed -> qkv_gate + ba + conv1d_silu (ZERO Q/K/V D2H!)
        self.h2d_f32_fast(x_ptr.as_raw(), normed, stream)?;
        Self::enqueue_linear(
            disp, stream, qw_buf.dev_ptr().as_raw(), x_ptr.as_raw(), qkv_ptr.as_raw(),
            1, q_rows, q_cols, qq, oqq, ql, 1.0,
        )?;
        Self::enqueue_linear(
            disp, stream, bw_buf.dev_ptr().as_raw(), x_ptr.as_raw(), ba_ptr.as_raw(),
            1, b_rows, b_cols, bq, obq, bl, 1.0,
        )?;
        let (state_ptr, conv_state_ptr) = {
            let (sts, cvs) = pool.seq_states.get(&seq_id).unwrap();
            (sts[ssm_idx].dev_ptr(), cvs[ssm_idx].dev_ptr())
        };
        let active_qkv_ptr = if let Some(cw_buf) = pool.conv_weights.get(&ssm_idx) {
            unsafe {
                disp.deltanet_conv1d_silu(
                    stream,
                    qkv_ptr,
                    conv_state_ptr,
                    cw_buf.dev_ptr(),
                    CudaDevicePtr::null(),
                    conv_ptr,
                    1,
                    qkv_dim as u32,
                    conv_kernel as u32,
                    1,
                )
            }
            .map_err(|e| format!("GPU t1 deltanet_conv1d_silu: {e}"))?;
            conv_ptr
        } else {
            qkv_ptr
        };

        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync t1 ssm phase1: {e}"))?;
        let mut ba_host = vec![0.0_f32; b_rows];
        drv.check("cuMemcpyDtoH_v2(t1_ba)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(ba_host.as_mut_ptr().cast(), ba_ptr.as_raw(), b_rows * 4)
        })
        .map_err(|e| format!("GPU D2H t1_ba: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(t1_gate)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(
                out_gate.as_mut_ptr().cast(),
                qkv_ptr.as_raw() + (qkv_dim * 4) as u64,
                v_len * 4,
            )
        })
        .map_err(|e| format!("GPU D2H t1_gate: {e}"))?;

        let mut beta_v = vec![0.0_f32; n_v_heads];
        let mut decay_v = vec![0.0_f32; n_v_heads];
        for h in 0..n_v_heads {
            let a_idx = h % ssm_a.len();
            let neg_a = if ssm_a[a_idx] <= 0.0 {
                ssm_a[a_idx]
            } else {
                -ssm_a[a_idx].exp()
            };
            beta_v[h] = sigmoid_f32(ba_host[a_idx]);
            decay_v[h] = neg_a * softplus_f32(ba_host[ssm_a.len() + a_idx] + dt_bias[a_idx]);
        }

        // Phase 2: H2D beta+decay (256B!) -> recurrent_decode + per-head rmsnorm_f32 (1 sync!)
        self.h2d_f32_fast(beta_ptr.as_raw(), &beta_v, stream)?;
        self.h2d_f32_fast(decay_ptr.as_raw(), &decay_v, stream)?;
        let l2_flags: u32 = ((n_qk_groups as u32) << 16) | 3u32;
        unsafe {
            disp.deltanet_recurrent_decode(
                stream,
                active_qkv_ptr,
                active_qkv_ptr.offset((q_len * 4) as u64),
                active_qkv_ptr.offset((2 * q_len * 4) as u64),
                beta_ptr,
                decay_ptr,
                state_ptr,
                out_ptr,
                1,
                n_v_heads as u32,
                state_size as u32,
                state_size as u32,
                l2_flags,
                eps,
            )
            .map_err(|e| format!("GPU t1 deltanet_recurrent_decode: {e}"))?;
            disp.rmsnorm_f32(
                stream,
                out_ptr,
                CudaDevicePtr::null(),
                pool.norm_weights[&ssm_idx].dev_ptr(),
                normed_ptr,
                CudaDevicePtr::null(),
                n_v_heads as u32,
                state_size as u32,
                eps,
                0.0,
            )
            .map_err(|e| format!("GPU t1 ssm rmsnorm_f32: {e}"))?;
        }
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync t1 ssm phase2: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(t1_ssm_normed)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(out_ssm_normed.as_mut_ptr().cast(), normed_ptr.as_raw(), v_len * 4)
        })
        .map_err(|e| format!("GPU D2H t1_ssm_normed: {e}"))?;
        Ok(true)
    }

    /// Executes 1 GQA Attention layer entirely in GDDR7 VRAM via fused
    /// `oflo_qk_rmsnorm_rope_kv_write` + `oflo_flash_attn_prefill` (prefill) or
    /// `oflo_flash_attn_decode_splitkv` (decode) over FP16 paged KV pools.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gpu_gqa_attention(
        &self,
        seq_id: u32,
        attn_idx: usize,
        start_pos: usize,
        batch_tokens: usize,
        q_in: &[f32],
        k_in: &[f32],
        v_in: &[f32],
        q_norm: Option<(&str, &[f32])>,
        k_norm: Option<(&str, &[f32])>,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        rope_dim: usize,
        rms_eps: f32,
        rope_theta: f32,
        out_attn: &mut [f32],
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let mut guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(false);
        };
        let total_kv = start_pos + batch_tokens;
        if attn_idx >= pool.num_layers
            || total_kv > pool.max_pages * pool.page_tokens
            || n_kv != pool.n_kv
            || head_dim != pool.head_dim
        {
            return Ok(false);
        }

        // Allocate per-sequence GPU FP16 KV pools once (reused cleanly across rollbacks!).
        if !pool.seq_kv.contains_key(&seq_id) {
            let layer_kv_bytes = pool.max_pages * pool.page_tokens * pool.n_kv * pool.head_dim * 2;
            let total_bytes = (pool.num_layers * 2 * layer_kv_bytes) as u64;
            let ok = {
                let mut b = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
                b.try_reserve(VramAllocationKind::KvAndSsmState, total_bytes)
                    .is_ok()
            };
            if !ok {
                return Ok(false);
            }
            let mut layers_kv = Vec::with_capacity(pool.num_layers);
            for _ in 0..pool.num_layers {
                let kb = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), layer_kv_bytes)
                    .map_err(|e| format!("GPU alloc K pool: {e}"))?;
                let vb = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), layer_kv_bytes)
                    .map_err(|e| format!("GPU alloc V pool: {e}"))?;
                layers_kv.push((kb, vb));
            }
            pool.seq_kv.insert(seq_id, layers_kv);
        }

        let qn_ptr = if let Some((name, w)) = q_norm {
            if !pool.norm_weights.contains_key(name) {
                let b_len = std::mem::size_of_val(w);
                let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), b_len)
                    .map_err(|e| format!("GPU alloc q_norm: {e}"))?;
                let raw = unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), b_len) };
                buf.copy_from_host_async(raw, &self.streams.compute)
                    .map_err(|e| format!("GPU H2D q_norm: {e}"))?;
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync q_norm: {e}"))?;
                pool.norm_weights.insert(name.to_string(), buf);
            }
            pool.norm_weights[name].dev_ptr()
        } else {
            CudaDevicePtr::null()
        };
        let kn_ptr = if let Some((name, w)) = k_norm {
            if !pool.norm_weights.contains_key(name) {
                let b_len = std::mem::size_of_val(w);
                let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), b_len)
                    .map_err(|e| format!("GPU alloc k_norm: {e}"))?;
                let raw = unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), b_len) };
                buf.copy_from_host_async(raw, &self.streams.compute)
                    .map_err(|e| format!("GPU H2D k_norm: {e}"))?;
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync k_norm: {e}"))?;
                pool.norm_weights.insert(name.to_string(), buf);
            }
            pool.norm_weights[name].dev_ptr()
        } else {
            CudaDevicePtr::null()
        };

        let q_bytes = std::mem::size_of_val(q_in);
        let kv_bytes = std::mem::size_of_val(k_in);
        let pos_bytes = batch_tokens * 4;
        let q_ptr = ensure_dev_buf(&self.ctx, &mut pool.q_dev, q_bytes, 64 * 1024)?;
        let k_ptr = ensure_dev_buf(&self.ctx, &mut pool.k_dev, kv_bytes, 16 * 1024)?;
        let v_ptr = ensure_dev_buf(&self.ctx, &mut pool.v_dev, kv_bytes, 16 * 1024)?;
        let pos_ptr = ensure_dev_buf(&self.ctx, &mut pool.pos_dev, pos_bytes, 4096)?;
        let out_ptr = ensure_dev_buf(&self.ctx, &mut pool.out_dev, q_bytes, 64 * 1024)?;

        let positions: Vec<u32> = (start_pos..start_pos + batch_tokens)
            .map(|p| p as u32)
            .collect();
        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();
        drv.check("cuMemcpyHtoDAsync_v2(q_attn)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(q_ptr.as_raw(), q_in.as_ptr().cast(), q_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D q_attn: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(k_attn)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(k_ptr.as_raw(), k_in.as_ptr().cast(), kv_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D k_attn: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(v_attn)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(v_ptr.as_raw(), v_in.as_ptr().cast(), kv_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D v_attn: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(pos)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(pos_ptr.as_raw(), positions.as_ptr().cast(), pos_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D pos: {e}"))?;

        let (k_cache_ptr, v_cache_ptr) = {
            let lkv = &pool.seq_kv[&seq_id][attn_idx];
            (lkv.0.dev_ptr(), lkv.1.dev_ptr())
        };
        let pt_ptr = pool.page_table_dev.dev_ptr();

        unsafe {
            disp.qk_rmsnorm_rope_kv_write(
                stream,
                q_ptr,
                k_ptr,
                v_ptr,
                qn_ptr,
                kn_ptr,
                k_cache_ptr,
                v_cache_ptr,
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                pt_ptr,
                pos_ptr,
                batch_tokens as u32,
                n_heads as u32,
                n_kv as u32,
                head_dim as u32,
                rope_dim as u32,
                pool.page_tokens as u32,
                rms_eps,
                0.0,
                rope_theta,
                1.0,
                1.0,
                OfloRoPeMode::NeoX as u8,
                OfloKvDtype::Fp16 as u8,
            )
        }
        .map_err(|e| format!("GPU qk_rmsnorm_rope_kv_write: {e}"))?;

        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        if batch_tokens == 1 {
            let n_splits = if total_kv >= 64 { 4u32 } else { 1u32 };
            let po_bytes = (n_splits as usize) * n_heads * head_dim * 4;
            let pl_bytes = (n_splits as usize) * n_heads * 2 * 4;
            let po_ptr = ensure_dev_buf(&self.ctx, &mut pool.part_o_dev, po_bytes, 64 * 1024)?;
            let pl_ptr = ensure_dev_buf(&self.ctx, &mut pool.part_lse_dev, pl_bytes, 4096)?;
            let desc = OfloFlashAttnDesc {
                q_ptr: q_ptr.as_raw(),
                k_cache_ptr: k_cache_ptr.as_raw(),
                v_cache_ptr: v_cache_ptr.as_raw(),
                k_scales_ptr: 0,
                v_scales_ptr: 0,
                page_table_ptr: pt_ptr.as_raw(),
                out_ptr: out_ptr.as_raw(),
                split_partial_o_ptr: po_ptr.as_raw(),
                split_partial_lse_ptr: pl_ptr.as_raw(),
                q_len: 1,
                kv_len: total_kv as u32,
                start_pos: start_pos as u32,
                n_head: n_heads as u32,
                n_kv: n_kv as u32,
                head_dim: head_dim as u32,
                page_tokens: pool.page_tokens as u32,
                n_splits,
                sliding_window: 0,
                scale,
                logit_softcap: 0.0,
                kv_dtype: OfloKvDtype::Fp16 as u8,
                q_is_fp16: 0,
                causal: 1,
                _pad: 0,
            };
            unsafe { disp.flash_attn_decode_splitkv(stream, desc) }
                .map_err(|e| format!("GPU flash_attn_decode_splitkv: {e}"))?;
        } else {
            let desc = OfloFlashAttnDesc {
                q_ptr: q_ptr.as_raw(),
                k_cache_ptr: k_cache_ptr.as_raw(),
                v_cache_ptr: v_cache_ptr.as_raw(),
                k_scales_ptr: 0,
                v_scales_ptr: 0,
                page_table_ptr: pt_ptr.as_raw(),
                out_ptr: out_ptr.as_raw(),
                split_partial_o_ptr: 0,
                split_partial_lse_ptr: 0,
                q_len: batch_tokens as u32,
                kv_len: total_kv as u32,
                start_pos: start_pos as u32,
                n_head: n_heads as u32,
                n_kv: n_kv as u32,
                head_dim: head_dim as u32,
                page_tokens: pool.page_tokens as u32,
                n_splits: 1,
                sliding_window: 0,
                scale,
                logit_softcap: 0.0,
                kv_dtype: OfloKvDtype::Fp16 as u8,
                q_is_fp16: 0,
                causal: 1,
                _pad: 0,
            };
            unsafe { disp.flash_attn_prefill(stream, desc) }
                .map_err(|e| format!("GPU flash_attn_prefill: {e}"))?;
        }

        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync flash_attn: {e}"))?;
        drv.check("cuMemcpyDtoH_v2(attn_out)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(out_attn.as_mut_ptr().cast(), out_ptr.as_raw(), q_bytes)
        })
        .map_err(|e| format!("GPU D2H attn_out: {e}"))?;
        Ok(true)
    }

    /// Ensures `cache_dir_dev[layer_idx]` & `layer_layout[layer_idx]` are initialized in VRAM.
    fn ensure_layer_moe_meta(
        &self,
        pool: &mut GpuMoeSlabPool,
        store: &GgufWeightStore,
        layer_idx: usize,
        g_exps: &str,
        u_exps: &str,
        d_exps: &str,
    ) -> Result<Option<LayerMoeLayout>, String> {
        if !pool.cache_dir_dev.contains_key(&layer_idx) {
            let host_dir = vec![OFLO_CACHE_MISS_SENTINEL; pool.n_experts_per_layer];
            let dir_bytes = host_dir.len() * 4;
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), dir_bytes)
                .map_err(|e| format!("GPU alloc cache_dir L{layer_idx}: {e}"))?;
            let raw = unsafe { std::slice::from_raw_parts(host_dir.as_ptr().cast::<u8>(), dir_bytes) };
            buf.copy_from_host_async(raw, &self.streams.compute)
                .map_err(|e| format!("GPU H2D cache_dir L{layer_idx}: {e}"))?;
            self.streams
                .compute
                .synchronize()
                .map_err(|e| format!("GPU sync cache_dir L{layer_idx}: {e}"))?;
            pool.cache_dir_dev.insert(layer_idx, buf);
            pool.cache_dir_host.insert(layer_idx, host_dir);
        }
        if let Some(&lay) = pool.layer_layout.get(&layer_idx) {
            return Ok(Some(lay));
        }
        let (Some(gm), Some(um), Some(dm)) = (store.meta(g_exps), store.meta(u_exps), store.meta(d_exps))
        else {
            return Ok(None);
        };
        let (Ok(gq), Ok(uq), Ok(dq)) = (
            ggml_type_to_quant(gm.ggml_type),
            ggml_type_to_quant(um.ggml_type),
            ggml_type_to_quant(dm.ggml_type),
        ) else {
            return Ok(None);
        };
        let g_cols = gm.dims[0] as usize;
        let g_rows = gm.dims[1] as usize;
        let u_cols = um.dims[0] as usize;
        let u_rows = um.dims[1] as usize;
        let d_cols = dm.dims[0] as usize;
        let d_rows = dm.dims[1] as usize;
        let gl = if !gq.is_dense() && gq.tile128_k() > 0 && g_cols.is_multiple_of(gq.tile128_k()) {
            WeightLayout::Tile128SoA
        } else {
            WeightLayout::RawGguf
        };
        let dl = if !dq.is_dense() && dq.tile128_k() > 0 && d_cols.is_multiple_of(dq.tile128_k()) {
            WeightLayout::Tile128SoA
        } else {
            WeightLayout::RawGguf
        };
        if gl != dl {
            return Ok(None);
        }
        let gb = g_rows * (g_cols / gq.block_elems()) * gq.raw_block_bytes();
        let ub = u_rows * (u_cols / uq.block_elems()) * uq.raw_block_bytes();
        let db = d_rows * (d_cols / dq.block_elems()) * dq.raw_block_bytes();
        let up_off = align_up(gb, 256);
        let down_off = align_up(up_off + ub, 256);
        if down_off + db > pool.slot_stride {
            return Ok(None);
        }
        let lay = LayerMoeLayout {
            up_off,
            down_off,
            gate_up_quant: gq,
            down_quant: dq,
            layout: gl,
        };
        pool.layer_layout.insert(layer_idx, lay);
        Ok(Some(lay))
    }

    /// Updates a single 4-byte entry in `cache_dir_dev[layer_idx]` asynchronously on `compute` stream.
    fn update_cache_dir_entry(
        &self,
        pool: &mut GpuMoeSlabPool,
        layer_idx: usize,
        eid: usize,
        slot_val: u32,
    ) -> Result<(), String> {
        if let Some(hdir) = pool.cache_dir_host.get_mut(&layer_idx) {
            if eid < hdir.len() {
                hdir[eid] = slot_val;
                if let Some(ddir) = pool.cache_dir_dev.get(&layer_idx) {
                    if eid < pool.n_experts_per_layer {
                        let drv = self.ctx.driver();
                        let stream = self.streams.compute.raw();
                        drv.check("cuMemcpyHtoDAsync_v2(cache_dir_ent)", unsafe {
                            (drv.cu_memcpy_htod_async_v2)(
                                ddir.dev_ptr().as_raw() + (eid * 4) as u64,
                                hdir.as_ptr().add(eid).cast(),
                                4,
                                stream.as_raw(),
                            )
                        })
                        .map_err(|e| format!("GPU H2D cache_dir_ent: {e}"))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Ensures `(layer_idx, eid)` is admitted into the VRAM slab pool with real `oflo-tier`
    /// LFU-CRF scoring & optional dynamic eviction (`allow_evict = true` during decode, `false`
    /// during prefill so synthetic prefill bursts never thrash or lock out hot decode experts!).
    #[allow(clippy::too_many_arguments)]
    fn try_admit_vram_expert_crf(
        &self,
        pool: &mut GpuMoeSlabPool,
        store: &GgufWeightStore,
        layer_idx: usize,
        eid: usize,
        g_exps: &str,
        u_exps: &str,
        d_exps: &str,
        hit_boost: f32,
        allow_evict: bool,
    ) -> Result<Option<GpuMoeSlotInfo>, String> {
        let _ = self.ensure_layer_moe_meta(pool, store, layer_idx, g_exps, u_exps, d_exps)?;
        let step = pool.step_counter;
        let key = (layer_idx, eid);
        if let Some(&cached) = pool.slot_map.get(&key) {
            if let Some(Some(meta)) = pool.slot_meta.get_mut(cached.slot as usize) {
                meta.crf_score =
                    decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, hit_boost);
                meta.last_step = step;
            }
            return Ok(Some(cached));
        }

        let layer_cnt = pool.layer_slot_counts.get(&layer_idx).copied().unwrap_or(0);
        let chosen_slot = if pool.next_cursor < pool.num_slots && layer_cnt < pool.max_slots_per_layer
        {
            let s = pool.next_cursor;
            pool.next_cursor += 1;
            *pool.layer_slot_counts.entry(layer_idx).or_insert(0) += 1;
            pool.layer_slots.entry(layer_idx).or_default().push(s as u32);
            s
        } else if allow_evict {
            let (old_s, old_step) = pool.miss_crf.get(&key).copied().unwrap_or((0.0, step));
            let miss_score = decay_crf_score(old_s, old_step, step, 32.0, hit_boost);
            pool.miss_crf.insert(key, (miss_score, step));

            let mut best_victim: Option<(usize, usize, f32)> = None;
            if let Some(slots) = pool.layer_slots.get(&layer_idx) {
                for &sl in slots {
                    if let Some(Some(meta)) = pool.slot_meta.get(sl as usize) {
                        let v_score =
                            decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, 0.0);
                        if best_victim.is_none_or(|(_, _, bs)| v_score < bs) {
                            best_victim = Some((sl as usize, meta.eid, v_score));
                        }
                    }
                }
            }
            let Some((victim_slot, victim_eid, victim_score)) = best_victim else {
                return Ok(None);
            };
            if !should_admit_vram_promotion(miss_score, victim_score, 1) {
                return Ok(None);
            }
            pool.slot_map.remove(&(layer_idx, victim_eid));
            pool.miss_crf.insert((layer_idx, victim_eid), (victim_score, step));
            self.update_cache_dir_entry(pool, layer_idx, victim_eid, OFLO_CACHE_MISS_SENTINEL)?;
            victim_slot
        } else {
            return Ok(None);
        };

        let (gb, _, _, gq, gl) = store.read_expert_slice_uncached(g_exps, eid)?;
        let (ub, _, _, _, _) = store.read_expert_slice_uncached(u_exps, eid)?;
        let (db, _, _, dq, dl) = store.read_expert_slice_uncached(d_exps, eid)?;
        let up_off = align_up(gb.len(), 256);
        let down_off = align_up(up_off + ub.len(), 256);
        let total_b = down_off + db.len();
        if total_b > pool.slot_stride || gl != dl {
            return Ok(None);
        }

        pool.host_slab_stage[..gb.len()].copy_from_slice(&gb);
        pool.host_slab_stage[up_off..up_off + ub.len()].copy_from_slice(&ub);
        pool.host_slab_stage[down_off..down_off + db.len()].copy_from_slice(&db);

        let stream = self.streams.compute.raw();
        let drv = self.ctx.driver();
        let dst_ptr = pool.slab_buf.dev_ptr().as_raw() + (chosen_slot * pool.slot_stride) as u64;
        drv.check("cuMemcpyHtoDAsync_v2(moe_slab)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(
                dst_ptr,
                pool.host_slab_stage.as_ptr().cast(),
                total_b,
                stream.as_raw(),
            )
        })
        .map_err(|e| format!("GPU H2D moe_slab: {e}"))?;
        self.update_cache_dir_entry(pool, layer_idx, eid, chosen_slot as u32)?;
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync moe_slab: {e}"))?;

        let slot_info = GpuMoeSlotInfo {
            slot: chosen_slot as u32,
            up_off,
            down_off,
            gate_up_quant: gq,
            down_quant: dq,
            layout: gl,
        };
        let init_score = pool
            .miss_crf
            .remove(&key)
            .map(|(s, _)| s.max(hit_boost))
            .unwrap_or(hit_boost);
        pool.slot_meta[chosen_slot] = Some(CrfSlotMeta {
            eid,
            crf_score: init_score,
            last_step: step,
        });
        pool.slot_map.insert(key, slot_info);
        store.evict_expert_host_copy(g_exps, u_exps, d_exps, eid);
        Ok(Some(slot_info))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_admit_vram_expert(
        &self,
        pool: &mut GpuMoeSlabPool,
        store: &GgufWeightStore,
        layer_idx: usize,
        eid: usize,
        g_exps: &str,
        u_exps: &str,
        d_exps: &str,
    ) -> Result<Option<GpuMoeSlotInfo>, String> {
        self.try_admit_vram_expert_crf(pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, false)
    }

    /// GPU-resident zero-intermediate-sync `CudaMailbox` Hybrid MoE Decode (`1 <= batch_m <= 8`):
    /// Launches `router + shexp(gate,up,swiglu,down) + moe_router_mailbox + moe_grouped_forward +
    /// mailbox_wait_ack + mailbox_epilogue_merge + async pinned D2H` in ONE continuous GPU stream
    /// submission! Ryzen 7 9800X3D ONLY executes genuine Tier-2/3 cold misses via cached
    /// `CudaMailbox`, and dynamically tracks BOTH VRAM-hit CRF scores & LFU-CRF promotions!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_gpu_fused_moe_mailbox_step(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        layer_idx: usize,
        router_name: &str,
        n_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
        g_exps: &str,
        u_exps: &str,
        d_exps: &str,
        expert_dim: usize,
        shexp_names: Option<(&str, &str, &str, usize)>,
        normed: &[f32],
        batch_m: usize,
        d_emb: usize,
        vram_cutoff: usize,
        telemetry: &EngineTelemetry,
        routed_out: &mut [f32],
        sh_out_opt: Option<&mut [f32]>,
    ) -> Result<bool, String> {
        if batch_m == 0 || batch_m > 8 || n_experts > 512 || top_k > 16 {
            return Ok(false);
        }
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        let Some((rw_b, _, _, rq, rl)) = self.resolve_weight(store, router_name)? else {
            return Ok(false);
        };
        let Some(orq) = quant_to_cuda_format(rq) else {
            return Ok(false);
        };
        let shexp_res = if let Some((gs, us, ds, sh_dim)) = shexp_names {
            let (Some((gw_b, _, _, gq, gl)), Some((uw_b, _, _, uq, ul)), Some((dw_b, _, _, dq, dl))) = (
                self.resolve_weight(store, gs)?,
                self.resolve_weight(store, us)?,
                self.resolve_weight(store, ds)?,
            ) else {
                return Ok(false);
            };
            let (Some(ogq), Some(ouq), Some(odq)) = (
                quant_to_cuda_format(gq),
                quant_to_cuda_format(uq),
                quant_to_cuda_format(dq),
            ) else {
                return Ok(false);
            };
            Some((gw_b, gq, ogq, gl, uw_b, uq, ouq, ul, dw_b, dq, odq, dl, sh_dim))
        } else {
            None
        };

        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(false);
        };
        let Some(lay) = self.ensure_layer_moe_meta(pool, store, layer_idx, g_exps, u_exps, d_exps)?
        else {
            return Ok(false);
        };
        let (Some(gu_q), Some(dn_q)) = (
            quant_to_cuda_format(lay.gate_up_quant),
            quant_to_cuda_format(lay.down_quant),
        ) else {
            return Ok(false);
        };

        pool.step_counter = pool.step_counter.wrapping_add(1);
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let r_ptr = ensure_dev_buf(&self.ctx, &mut sc.y2_dev, batch_m * n_experts * 4, 16 * 1024)?;
        let (sg_ptr, su_ptr, sh_ptr) = if let Some((_, _, _, _, _, _, _, _, _, _, _, _, sh_dim)) =
            &shexp_res
        {
            let mid_b = batch_m * (*sh_dim) * 4;
            let sh_b = batch_m * d_emb * 4;
            (
                ensure_dev_buf(&self.ctx, &mut sc.mid_dev, mid_b, 64 * 1024)?,
                ensure_dev_buf(&self.ctx, &mut sc.mid2_dev, mid_b, 64 * 1024)?,
                ensure_dev_buf(&self.ctx, &mut sc.y_dev, sh_b, 64 * 1024)?,
            )
        } else {
            (CudaDevicePtr::null(), CudaDevicePtr::null(), CudaDevicePtr::null())
        };

        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();

        // Reset mailbox while compute stream is 100% idle so `miss_count = 0`, `req_seq = 0`,
        // `ack_seq = 0`, `cpu_computed_mask = 0` are Release-visible in host sysmem BEFORE any
        // kernel launches. The GPU stream is strictly feed-forward (ZERO GPU spin-wait blocking
        // Windows WDDM rings): `moe_router_mailbox` publishes misses via `__threadfence_system`
        // + `st.release.sys` and immediately launches `moe_grouped_forward` in parallel with
        // Ryzen 7 9800X3D cold misses, then merges in exact canonical FP32 order!
        self.mailbox.reset();

        // 1. Upload normed ONCE into `pool.x_dev` (zero-stall pinned staging!).
        self.h2d_f32_fast(pool.x_dev.dev_ptr().as_raw(), normed, stream)?;

        // 2. Enqueue router + shared expert + GPU Top-K/cache probe + VRAM MoE + mailbox wait + epilogue merge!
        Self::enqueue_linear(
            disp, stream, rw_b.dev_ptr().as_raw(), pool.x_dev.dev_ptr().as_raw(), r_ptr.as_raw(),
            batch_m, n_experts, d_emb, rq, orq, rl, 1.0,
        )?;
        if let Some((gw_b, gq, ogq, gl, uw_b, uq, ouq, ul, dw_b, dq, odq, dl, sh_dim)) = shexp_res {
            Self::enqueue_linear(
                disp, stream, gw_b.dev_ptr().as_raw(), pool.x_dev.dev_ptr().as_raw(), sg_ptr.as_raw(),
                batch_m, sh_dim, d_emb, gq, ogq, gl, 1.0,
            )?;
            Self::enqueue_linear(
                disp, stream, uw_b.dev_ptr().as_raw(), pool.x_dev.dev_ptr().as_raw(), su_ptr.as_raw(),
                batch_m, sh_dim, d_emb, uq, ouq, ul, 1.0,
            )?;
            unsafe { disp.swiglu_f32(stream, sg_ptr, su_ptr, sg_ptr, (batch_m * sh_dim) as u32) }
                .map_err(|e| format!("GPU mailbox shexp swiglu: {e}"))?;
            Self::enqueue_linear(
                disp, stream, dw_b.dev_ptr().as_raw(), sg_ptr.as_raw(), sh_ptr.as_raw(),
                batch_m, d_emb, sh_dim, dq, odq, dl, 1.0,
            )?;
        }

        let seq = 1u64;
        let cache_dir_ptr = pool.cache_dir_dev[&layer_idx].dev_ptr();
        unsafe {
            disp.moe_router_mailbox(
                stream,
                r_ptr,
                CudaDevicePtr::null(),
                cache_dir_ptr,
                pool.x_dev.dev_ptr(),
                self.mailbox.activation_in_dev_ptr(),
                pool.hit_ids_dev.dev_ptr(),
                pool.hit_slots_dev.dev_ptr(),
                pool.hit_masks_dev.dev_ptr(),
                pool.hit_weights_dev.dev_ptr(),
                pool.hit_count_dev.dev_ptr(),
                self.mailbox.control_block_dev_ptr(),
                layer_idx as u32,
                batch_m as u32,
                d_emb as u32,
                n_experts as u32,
                top_k as u32,
                0,
                u32::from(norm_topk_prob),
                1.0,
                seq,
            )
            .map_err(|e| format!("GPU moe_router_mailbox: {e}"))?;
        }

        let max_hits = (batch_m * top_k).min(64) as u32;
        let moe_desc = OfloMoeExpertDesc {
            gate_up_down_base_ptr: pool.slab_buf.dev_ptr().as_raw(),
            expert_slot_stride: pool.slot_stride as u64,
            gate_offset: 0,
            up_offset: lay.up_off as u64,
            down_offset: lay.down_off as u64,
            x_ptr: pool.x_dev.dev_ptr().as_raw(),
            out_ptr: pool.out_dev.dev_ptr().as_raw(),
            hit_expert_ids_ptr: pool.hit_ids_dev.dev_ptr().as_raw(),
            hit_slot_ids_ptr: pool.hit_slots_dev.dev_ptr().as_raw(),
            hit_token_masks_ptr: pool.hit_masks_dev.dev_ptr().as_raw(),
            hit_weights_ptr: pool.hit_weights_dev.dev_ptr().as_raw(),
            hit_count_ptr: pool.hit_count_dev.dev_ptr().as_raw(),
            scratch_mid_ptr: pool.mid_dev.dev_ptr().as_raw(),
            batch_tokens: batch_m as u32,
            hidden_dim: d_emb as u32,
            ffn_dim: expert_dim as u32,
            max_hits,
            gate_up_quant: gu_q as u16,
            down_quant: dn_q as u16,
            weight_layout: weight_layout_to_cuda(lay.layout) as u8,
            _pad: [0; 3],
        };
        unsafe {
            disp.moe_grouped_forward(stream, moe_desc)
                .map_err(|e| format!("GPU mailbox moe_grouped: {e}"))?;
        }
        let out_bytes = std::mem::size_of_val(routed_out);
        let sh_bytes = sh_out_opt.as_ref().map(|s| std::mem::size_of_val(*s)).unwrap_or(0);
        let use_pinned_routed = pool
            .pinned_routed
            .as_ref()
            .is_some_and(|p| p.len() >= out_bytes);
        let use_pinned_sh = sh_bytes > 0
            && !sh_ptr.is_null()
            && pool.pinned_sh.as_ref().is_some_and(|p| p.len() >= sh_bytes);
        let use_pinned_hits = pool
            .pinned_hits
            .as_ref()
            .is_some_and(|p| p.len() >= (1 + max_hits as usize) * 4);
        if use_pinned_hits {
            let ph = pool.pinned_hits.as_ref().unwrap().host_ptr();
            drv.check("cuMemcpyDtoHAsync_v2(hit_cnt)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ph.cast(),
                    pool.hit_count_dev.dev_ptr().as_raw(),
                    4,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H hit_cnt: {e}"))?;
            drv.check("cuMemcpyDtoHAsync_v2(hit_slots)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ph.add(4).cast(),
                    pool.hit_slots_dev.dev_ptr().as_raw(),
                    (max_hits as usize) * 4,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H hit_slots: {e}"))?;
        }
        if use_pinned_routed {
            let pr = pool.pinned_routed.as_ref().unwrap().host_ptr();
            drv.check("cuMemcpyDtoHAsync_v2(routed)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    pr.cast(),
                    pool.out_dev.dev_ptr().as_raw(),
                    out_bytes,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H routed: {e}"))?;
        }
        if use_pinned_sh {
            let ps = pool.pinned_sh.as_ref().unwrap().host_ptr();
            drv.check("cuMemcpyDtoHAsync_v2(sh)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ps.cast(),
                    sh_ptr.as_raw(),
                    sh_bytes,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H sh: {e}"))?;
        }
        self.streams
            .compute
            .record_event(&pool.done_event)
            .map_err(|e| format!("GPU record done_event: {e}"))?;
        // Single flush of WDDM command queue so GPU begins router/shexp/moe_grouped immediately!
        let mut gpu_done = pool
            .done_event
            .is_complete()
            .map_err(|e| format!("GPU initial poll done_event: {e}"))?;

        // 3. Concurrently service Tier-2/3 cold misses on Ryzen 7 9800X3D WHILE RTX 5080 executes
        //    hot VRAM hits (`moe_grouped_forward`) — 0% WDDM deadlock risk!
        let mut missed_eids: Vec<usize> = Vec::new();
        let mut req_inline = MailboxRequestInline::new();
        let mut poll_spins: u64 = 0;
        let got_req = loop {
            if self.mailbox.poll_request_inline(0, &mut req_inline) {
                break true;
            }
            if gpu_done {
                // Re-check mailbox ONCE after `done_event` completes (`moe_router_mailbox`
                // executed `__threadfence_system() + st.release.sys` before `done_event`!).
                break self.mailbox.poll_request_inline(0, &mut req_inline);
            }
            poll_spins = poll_spins.wrapping_add(1);
            if (poll_spins & 511) == 0 {
                gpu_done = pool
                    .done_event
                    .is_complete()
                    .map_err(|e| format!("GPU poll done_event: {e}"))?;
            }
            oflo_cpu::cpu_pause();
        };

        let mut has_cpu_partial = false;
        if got_req {
            let m_cnt = req_inline.miss_count as usize;
            let t_dc0 = if prof().enabled { Some(Instant::now()) } else { None };
            if m_cnt > 0 {
                has_cpu_partial = true;
                telemetry
                    .moe_cache_misses_total
                    .fetch_add(m_cnt as u64, Ordering::Relaxed);
                telemetry
                    .moe_cache_hits_total
                    .fetch_add((batch_m * top_k).saturating_sub(m_cnt) as u64, Ordering::Relaxed);
                if prof().enabled {
                    prof().cpu_exp_calls.fetch_add(m_cnt as u64, Ordering::Relaxed);
                    prof().gpu_exp_calls.fetch_add(
                        (batch_m * top_k).saturating_sub(m_cnt) as u64,
                        Ordering::Relaxed,
                    );
                }
                let x_pinned = self.mailbox.activation_in_f32(batch_m);
                let mut expert_bufs = Vec::with_capacity(m_cnt);
                for i in 0..m_cnt {
                    let eid = req_inline.miss_expert_ids[i] as usize;
                    missed_eids.push(eid);
                    let tmask = req_inline.miss_token_masks[i] as u64;
                    let mut rw = [0.0_f32; 8];
                    rw.copy_from_slice(&req_inline.miss_router_weights[i * 8..(i + 1) * 8]);
                    let (gb, _, _, gq, gl) = store.read_expert_slice(g_exps, eid)?;
                    let (ub, _, _, _, _) = store.read_expert_slice(u_exps, eid)?;
                    let (db, _, _, dq, dl) = store.read_expert_slice(d_exps, eid)?;
                    let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                    expert_bufs.push((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout));
                }
                let cpu_out = unsafe { self.mailbox.cpu_partial_out_f32_mut(batch_m) };
                if batch_m == 1 && expert_bufs.len() >= 2 {
                    let n_e = expert_bufs.len();
                    let mut per_exp_outs = vec![0.0_f32; n_e * d_emb];
                    let out_addr = per_exp_outs.as_mut_ptr() as usize;
                    let bufs_ref = &expert_bufs;
                    spin_pool.parallel_for(n_e, |lo, hi| {
                        let mut g_buf = vec![0.0_f32; expert_dim];
                        let mut u_buf = vec![0.0_f32; expert_dim];
                        for (idx, (_, _, _, gb, ub, db, gq, dq, layout)) in
                            bufs_ref.iter().enumerate().take(hi).skip(lo)
                        {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(idx * d_emb),
                                    d_emb,
                                )
                            };
                            gemv_matrix(None, gb, x_pinned, &mut g_buf, expert_dim, d_emb, *gq, *layout);
                            gemv_matrix(None, ub, x_pinned, &mut u_buf, expert_dim, d_emb, *gq, *layout);
                            for j in 0..expert_dim {
                                g_buf[j] = silu_f32(g_buf[j]) * u_buf[j];
                            }
                            gemv_matrix(None, db, &g_buf, dst, d_emb, expert_dim, *dq, *layout);
                        }
                    });
                    cpu_out.fill(0.0);
                    for (idx, (_, _, rweights, ..)) in expert_bufs.iter().enumerate() {
                        let rw0 = rweights[0];
                        let src = &per_exp_outs[idx * d_emb..(idx + 1) * d_emb];
                        for d in 0..d_emb {
                            cpu_out[d] += rw0 * src[d];
                        }
                    }
                } else {
                    let moe_exec = HybridMoeExecutor::new(spin_pool);
                    let tasks: Vec<CpuExpertTask<'_>> = expert_bufs
                        .iter()
                        .map(|(eid, tmask, rweights, gb, ub, db, gq, dq, layout)| CpuExpertTask {
                            weights: ExpertWeightsView {
                                expert_id: *eid,
                                gate: gb,
                                up: ub,
                                down: db,
                                gate_up_quant: *gq,
                                down_quant: *dq,
                                layout: *layout,
                            },
                            token_mask: *tmask,
                            router_weights: *rweights,
                        })
                        .collect();
                    moe_exec.execute_cold_experts(x_pinned, batch_m, d_emb, expert_dim, &tasks, cpu_out);
                }
            }
            if let Some(t0) = t_dc0 {
                prof().moe_cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        } else {
            telemetry
                .moe_cache_hits_total
                .fetch_add((batch_m * top_k) as u64, Ordering::Relaxed);
            if prof().enabled {
                prof().gpu_exp_calls.fetch_add((batch_m * top_k) as u64, Ordering::Relaxed);
            }
        }

        // 4. Finalize ONE single GPU completion event, copy pinned GPU outputs, and merge
        //    `gpu_hot + cpu_partial` in exact canonical FP32 order!
        if !gpu_done {
            pool.done_event
                .synchronize()
                .map_err(|e| format!("GPU sync mailbox done_event: {e}"))?;
        }
        if use_pinned_routed {
            let pr = pool.pinned_routed.as_ref().unwrap().host_ptr();
            unsafe {
                std::ptr::copy_nonoverlapping(pr, routed_out.as_mut_ptr().cast::<u8>(), out_bytes);
            }
        } else {
            drv.check("cuMemcpyDtoH_v2(mailbox_routed)", unsafe {
                (drv.cu_memcpy_dtoh_v2)(
                    routed_out.as_mut_ptr().cast(),
                    pool.out_dev.dev_ptr().as_raw(),
                    out_bytes,
                )
            })
            .map_err(|e| format!("GPU D2H mailbox_routed: {e}"))?;
        }
        if has_cpu_partial {
            let cpu_out = unsafe { self.mailbox.cpu_partial_out_f32_mut(batch_m) };
            for (dst, &c) in routed_out.iter_mut().zip(cpu_out.iter()) {
                *dst += c;
            }
        }
        if let Some(sh_dst) = sh_out_opt {
            if use_pinned_sh {
                let ps = pool.pinned_sh.as_ref().unwrap().host_ptr();
                unsafe {
                    std::ptr::copy_nonoverlapping(ps, sh_dst.as_mut_ptr().cast::<u8>(), sh_bytes);
                }
            } else if !sh_ptr.is_null() {
                drv.check("cuMemcpyDtoH_v2(mailbox_sh)", unsafe {
                    (drv.cu_memcpy_dtoh_v2)(
                        sh_dst.as_mut_ptr().cast(),
                        sh_ptr.as_raw(),
                        sh_bytes,
                    )
                })
                .map_err(|e| format!("GPU D2H mailbox_sh: {e}"))?;
            }
        }
        if use_pinned_hits {
            let step = pool.step_counter;
            let ph = pool.pinned_hits.as_ref().unwrap().host_ptr() as *const u32;
            let h_cnt = (unsafe { *ph } as usize).min(max_hits as usize);
            for i in 0..h_cnt {
                let sl = unsafe { *ph.add(1 + i) } as usize;
                if let Some(Some(meta)) = pool.slot_meta.get_mut(sl) {
                    meta.crf_score =
                        decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, 1.0);
                    meta.last_step = step;
                }
            }
        }
        drop(sc);

        // 5. Dynamic LFU-CRF VRAM promotion for eligible misses (`eid < vram_cutoff`):
        //    - While free per-layer slots exist: admit all eligible misses cleanly.
        //    - When layer is full: rate-limit dynamic CRF replacement to <= 1 expert/layer/token!
        let mut evicted_this_step = 0usize;
        for eid in missed_eids {
            if eid >= vram_cutoff {
                continue;
            }
            let layer_cnt = pool.layer_slot_counts.get(&layer_idx).copied().unwrap_or(0);
            let has_free = pool.next_cursor < pool.num_slots && layer_cnt < pool.max_slots_per_layer;
            if has_free {
                let _ = self.try_admit_vram_expert_crf(
                    pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, false,
                )?;
            } else if evicted_this_step == 0
                && self
                    .try_admit_vram_expert_crf(
                        pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, true,
                    )?
                    .is_some()
            {
                evicted_this_step += 1;
            }
        }
        Ok(true)
    }

    /// Parallel Layer-Batched Prefill MoE Partition & Admission (`batch_tokens >= 16`):
    /// - Reserves `35%` of every layer's VRAM slots FREE for instant decode CRF promotion so
    ///   prefill bursts NEVER statically lock all VRAM slots before decode!
    /// - Admits only high-traffic prefill experts (`m_e >= 2`, descending token count, capped at
    ///   `<= 32` new uploads/layer/step), read & repacked in parallel across all Zen 5 physical
    ///   cores with ONE single `cuStreamSynchronize` per layer (cutting 21.3s `adm` -> < 0.8s!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn partition_and_admit_vram_experts(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        layer_idx: usize,
        g_exps: &str,
        u_exps: &str,
        d_exps: &str,
        active_eids: &[usize],
        expert_routes: &[Vec<(usize, f32)>],
        vram_cutoff: usize,
    ) -> Result<MoePrefillPartition, String> {
        let mut gpu_list = Vec::new();
        let mut cpu_list = Vec::new();
        if self.dispatcher.is_none() {
            cpu_list.extend_from_slice(active_eids);
            return Ok((gpu_list, cpu_list));
        }
        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            cpu_list.extend_from_slice(active_eids);
            return Ok((gpu_list, cpu_list));
        };
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let _ = self.ensure_layer_moe_meta(pool, store, layer_idx, g_exps, u_exps, d_exps)?;

        // 1. Collect already-resident VRAM experts (0 I/O, 0 sync) and eligible misses.
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for &eid in active_eids {
            if eid < vram_cutoff {
                if let Some(&info) = pool.slot_map.get(&(layer_idx, eid)) {
                    gpu_list.push((eid, info));
                    continue;
                }
                let m_e = expert_routes.get(eid).map(|v| v.len()).unwrap_or(0);
                if m_e >= 2 {
                    candidates.push((eid, m_e));
                    continue;
                }
            }
            cpu_list.push(eid);
        }

        // 2. Reserve >= 35% of per-layer VRAM slots FREE for decode CRF; batch-admit hottest
        //    prefill experts in parallel across Zen 5 cores with ONE single sync per layer!
        let prefill_slot_cap = ((pool.max_slots_per_layer * 65) / 100).max(1);
        let layer_cnt = pool.layer_slot_counts.get(&layer_idx).copied().unwrap_or(0);
        let global_free = pool.num_slots.saturating_sub(pool.next_cursor);
        let layer_free = prefill_slot_cap.saturating_sub(layer_cnt);
        let admit_budget = global_free.min(layer_free);

        if admit_budget > 0 && !candidates.is_empty() {
            candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let admit_n = admit_budget.min(candidates.len());
            for &(eid, _) in &candidates[admit_n..] {
                cpu_list.push(eid);
            }
            let chosen_eids: Vec<usize> = candidates[..admit_n].iter().map(|&(e, _)| e).collect();
            let slot_stride = pool.slot_stride;
            type StagedCell = Mutex<Option<(Vec<u8>, GpuMoeSlotInfo)>>;
            let staged: Vec<StagedCell> = (0..admit_n).map(|_| Mutex::new(None)).collect();
            let staged_ref = &staged;
            let eids_ref = &chosen_eids;
            spin_pool.parallel_for(admit_n, |lo, hi| {
                for idx in lo..hi {
                    let eid = eids_ref[idx];
                    let Ok((gb, _, _, gq, gl)) = store.read_expert_slice_uncached(g_exps, eid) else {
                        continue;
                    };
                    let Ok((ub, _, _, _, _)) = store.read_expert_slice_uncached(u_exps, eid) else {
                        continue;
                    };
                    let Ok((db, _, _, dq, dl)) = store.read_expert_slice_uncached(d_exps, eid) else {
                        continue;
                    };
                    let up_off = align_up(gb.len(), 256);
                    let down_off = align_up(up_off + ub.len(), 256);
                    let total_b = down_off + db.len();
                    if total_b > slot_stride || gl != dl {
                        continue;
                    }
                    let mut buf = vec![0u8; total_b];
                    buf[..gb.len()].copy_from_slice(&gb);
                    buf[up_off..up_off + ub.len()].copy_from_slice(&ub);
                    buf[down_off..down_off + db.len()].copy_from_slice(&db);
                    let info = GpuMoeSlotInfo {
                        slot: 0,
                        up_off,
                        down_off,
                        gate_up_quant: gq,
                        down_quant: dq,
                        layout: gl,
                    };
                    *staged_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some((buf, info));
                }
            });

            let drv = self.ctx.driver();
            let stream = self.streams.compute.raw();
            let step = pool.step_counter;
            let mut uploaded: Vec<Vec<u8>> = Vec::with_capacity(admit_n);
            for (idx, cell) in staged.into_iter().enumerate() {
                let eid = chosen_eids[idx];
                if let Some((buf, mut info)) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    if pool.next_cursor < pool.num_slots {
                        let slot = pool.next_cursor;
                        pool.next_cursor += 1;
                        *pool.layer_slot_counts.entry(layer_idx).or_insert(0) += 1;
                        pool.layer_slots.entry(layer_idx).or_default().push(slot as u32);
                        info.slot = slot as u32;
                        let dst_ptr =
                            pool.slab_buf.dev_ptr().as_raw() + (slot * slot_stride) as u64;
                        drv.check("cuMemcpyHtoDAsync_v2(pre_admit_batch)", unsafe {
                            (drv.cu_memcpy_htod_async_v2)(
                                dst_ptr,
                                buf.as_ptr().cast(),
                                buf.len(),
                                stream.as_raw(),
                            )
                        })
                        .map_err(|e| format!("GPU H2D pre_admit_batch: {e}"))?;
                        self.update_cache_dir_entry(pool, layer_idx, eid, slot as u32)?;
                        pool.slot_meta[slot] = Some(CrfSlotMeta {
                            eid,
                            crf_score: 0.5,
                            last_step: step,
                        });
                        pool.slot_map.insert((layer_idx, eid), info);
                        store.evict_expert_host_copy(g_exps, u_exps, d_exps, eid);
                        gpu_list.push((eid, info));
                        uploaded.push(buf);
                        continue;
                    }
                }
                cpu_list.push(eid);
            }
            if !uploaded.is_empty() {
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync pre_admit_batch L{layer_idx}: {e}"))?;
            }
            drop(uploaded);
        } else {
            for (eid, _) in candidates {
                cpu_list.push(eid);
            }
        }
        gpu_list.sort_unstable_by_key(|&(eid, _)| eid);
        cpu_list.sort_unstable();
        Ok((gpu_list, cpu_list))
    }

    /// Preloads a chosen subset of MoE experts per layer into the contiguous GDDR7 VRAM slab pool
    /// in parallel across Zen 5 cores (callable from warmed frequency profiles).
    #[allow(dead_code)]
    pub fn preload_moe_experts_parallel(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        layers: &[(usize, String, String, String)],
        vram_cutoff: usize,
    ) -> Result<usize, String> {
        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(0);
        };
        let n_per_layer = pool.max_slots_per_layer.min(vram_cutoff);
        if n_per_layer == 0 || layers.is_empty() {
            return Ok(0);
        }
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();
        let stream = self.streams.compute.raw();
        let slot_stride = pool.slot_stride;
        let mut total_loaded = 0usize;

        for (layer_idx, g_exps, u_exps, d_exps) in layers {
            if pool.next_cursor + n_per_layer > pool.num_slots {
                break;
            }
            // Read + OfloTile128 repack all `n_per_layer` experts for this layer in parallel across Zen 5 cores!
            type StagedExpertCell = Mutex<Option<(Vec<u8>, GpuMoeSlotInfo)>>;
            let staged_slots: Vec<StagedExpertCell> =
                (0..n_per_layer).map(|_| Mutex::new(None)).collect();
            let slots_ref = &staged_slots;
            spin_pool.parallel_for(n_per_layer, |lo, hi| {
                for (eid, cell) in slots_ref.iter().enumerate().take(hi).skip(lo) {
                    let Ok((gb, _, _, gq, gl)) = store.read_expert_slice_uncached(g_exps, eid) else {
                        continue;
                    };
                    let Ok((ub, _, _, _, _)) = store.read_expert_slice_uncached(u_exps, eid) else {
                        continue;
                    };
                    let Ok((db, _, _, dq, dl)) = store.read_expert_slice_uncached(d_exps, eid) else {
                        continue;
                    };
                    let up_off = align_up(gb.len(), 256);
                    let down_off = align_up(up_off + ub.len(), 256);
                    let total_b = down_off + db.len();
                    if total_b > slot_stride || gl != dl {
                        continue;
                    }
                    let mut buf = vec![0u8; total_b];
                    buf[..gb.len()].copy_from_slice(&gb);
                    buf[up_off..up_off + ub.len()].copy_from_slice(&ub);
                    buf[down_off..down_off + db.len()].copy_from_slice(&db);
                    let info = GpuMoeSlotInfo {
                        slot: 0,
                        up_off,
                        down_off,
                        gate_up_quant: gq,
                        down_quant: dq,
                        layout: gl,
                    };
                    *cell.lock().unwrap_or_else(|e| e.into_inner()) = Some((buf, info));
                }
            });

            // Batch upload all staged experts for this layer asynchronously with 1 single sync per layer!
            let mut uploaded_bufs: Vec<Vec<u8>> = Vec::with_capacity(n_per_layer);
            for (eid, cell) in staged_slots.into_iter().enumerate() {
                if pool.next_cursor >= pool.num_slots {
                    break;
                }
                if let Some((buf, mut info)) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    let chosen_slot = pool.next_cursor;
                    pool.next_cursor += 1;
                    *pool.layer_slot_counts.entry(*layer_idx).or_insert(0) += 1;
                    info.slot = chosen_slot as u32;
                    let dst_ptr =
                        pool.slab_buf.dev_ptr().as_raw() + (chosen_slot * slot_stride) as u64;
                    drv.check("cuMemcpyHtoDAsync_v2(preload_moe)", unsafe {
                        (drv.cu_memcpy_htod_async_v2)(
                            dst_ptr,
                            buf.as_ptr().cast(),
                            buf.len(),
                            stream.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU H2D preload_moe: {e}"))?;
                    pool.slot_map.insert((*layer_idx, eid), info);
                    uploaded_bufs.push(buf);
                    total_loaded += 1;
                }
            }
            self.streams
                .compute
                .synchronize()
                .map_err(|e| format!("GPU sync preload_moe layer {layer_idx}: {e}"))?;
            drop(uploaded_bufs);
        }
        Ok(total_loaded)
    }

    /// 1-Sweep Layer-Pipelined GPU MoE Prefill (ZERO per-expert sync!):
    /// Packs ALL GPU-routed tokens for the layer into 1 contiguous H2D buffer, dispatches all
    /// ~132 VRAM experts back-to-back on `compute` stream with ZERO intermediate syncs, then
    /// downloads ALL expert outputs in 1 single sync + 1 coalesced D2H!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_gpu_moe_prefill_batch(
        &self,
        normed_batch: &[f32],
        batch_tokens: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        gpu_experts: &[(usize, GpuMoeSlotInfo)],
        expert_routes: &[Vec<(usize, f32)>],
        use_bf16_mma: bool,
        gpu_out_accum: &mut [f32],
    ) -> Result<(), String> {
        if gpu_experts.is_empty() {
            return Ok(());
        }
        let Some(ref disp) = self.dispatcher else {
            return Ok(());
        };
        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(());
        };
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();
        let stream = self.streams.compute.raw();

        let mut max_m = 1usize;
        let mut total_routed = 0usize;
        let mut offsets = Vec::with_capacity(gpu_experts.len());
        for &(eid, _) in gpu_experts {
            let m_e = expert_routes[eid].len();
            offsets.push(total_routed);
            total_routed += m_e;
            max_m = max_m.max(m_e);
        }
        if total_routed == 0 {
            return Ok(());
        }

        let total_x_elems = total_routed * hidden_dim;
        let total_x_bytes = total_x_elems * 4;
        let x_ptr = ensure_dev_buf(&self.ctx, &mut pool.pre_x_dev, total_x_bytes, 256 * 1024)?;
        let o_ptr = ensure_dev_buf(&self.ctx, &mut pool.pre_out_dev, total_x_bytes, 256 * 1024)?;
        let g_ptr = ensure_dev_buf(&self.ctx, &mut pool.pre_gate_dev, max_m * ffn_dim * 4, 256 * 1024)?;
        let u_ptr = ensure_dev_buf(&self.ctx, &mut pool.pre_up_dev, max_m * ffn_dim * 4, 256 * 1024)?;

        if pool.pre_x_host.len() < total_x_elems {
            pool.pre_x_host.resize(total_x_elems, 0.0);
        }
        if pool.pre_y_host.len() < total_x_elems {
            pool.pre_y_host.resize(total_x_elems, 0.0);
        }
        let x_all = &mut pool.pre_x_host[..total_x_elems];
        let y_all = &mut pool.pre_y_host[..total_x_elems];
        let _ = batch_tokens;

        for (idx, &(eid, _)) in gpu_experts.iter().enumerate() {
            let base = offsets[idx];
            for (local_i, &(tok_i, _)) in expert_routes[eid].iter().enumerate() {
                let dst_off = (base + local_i) * hidden_dim;
                let src_off = tok_i * hidden_dim;
                x_all[dst_off..dst_off + hidden_dim]
                    .copy_from_slice(&normed_batch[src_off..src_off + hidden_dim]);
            }
        }

        // ONE single coalesced pinned-DMA H2D upload for ALL GPU-routed tokens in this layer!
        self.h2d_f32_fast(x_ptr.as_raw(), x_all, stream)?;

        for (idx, &(eid, info)) in gpu_experts.iter().enumerate() {
            let m_e = expert_routes[eid].len();
            if m_e == 0 {
                continue;
            }
            let (Some(gu_q), Some(dn_q)) = (
                quant_to_cuda_format(info.gate_up_quant),
                quant_to_cuda_format(info.down_quant),
            ) else {
                continue;
            };
            let tok_byte_off = (offsets[idx] * hidden_dim * 4) as u64;
            let x_e = x_ptr.as_raw() + tok_byte_off;
            let o_e = o_ptr.as_raw() + tok_byte_off;

            let slab_base =
                pool.slab_buf.dev_ptr().as_raw() + (info.slot as usize * pool.slot_stride) as u64;
            let gate_w = slab_base;
            let up_w = slab_base + info.up_off as u64;
            let down_w = slab_base + info.down_off as u64;
            let w_layout = weight_layout_to_cuda(info.layout) as u8;

            let dispatch_mm = |w_ptr: u64,
                               a_p: u64,
                               c_p: u64,
                               n_rows: usize,
                               k_cols: usize,
                               q_fmt: OfloQuantFormat|
             -> Result<(), String> {
                if use_bf16_mma && m_e >= 16 {
                    let desc = OfloGemmDesc {
                        weight_ptr: w_ptr,
                        a_ptr: a_p,
                        c_ptr: c_p,
                        m: m_e as u32,
                        n: n_rows as u32,
                        k: k_cols as u32,
                        quant_format: q_fmt as u16,
                        weight_layout: w_layout,
                        a_dtype: OfloActivationDtype::F32 as u8,
                        c_dtype: OfloActivationDtype::F32 as u8,
                        accumulate: 0,
                        _pad: 0,
                        alpha: 1.0,
                        beta: 0.0,
                    };
                    unsafe { disp.gemm_bf16_mma(stream, desc) }
                        .map_err(|e| format!("GPU moe prefill gemm_bf16_mma: {e}"))?;
                } else {
                    let mut off = 0usize;
                    while off < m_e {
                        let cm = (m_e - off).min(8);
                        let desc = OfloGemmDesc {
                            weight_ptr: w_ptr,
                            a_ptr: a_p + (off * k_cols * 4) as u64,
                            c_ptr: c_p + (off * n_rows * 4) as u64,
                            m: cm as u32,
                            n: n_rows as u32,
                            k: k_cols as u32,
                            quant_format: q_fmt as u16,
                            weight_layout: w_layout,
                            a_dtype: OfloActivationDtype::F32 as u8,
                            c_dtype: OfloActivationDtype::F32 as u8,
                            accumulate: 0,
                            _pad: 0,
                            alpha: 1.0,
                            beta: 0.0,
                        };
                        unsafe { disp.gemv_batch(stream, desc) }
                            .map_err(|e| format!("GPU moe prefill gemv_batch: {e}"))?;
                        off += cm;
                    }
                }
                Ok(())
            };

            dispatch_mm(gate_w, x_e, g_ptr.as_raw(), ffn_dim, hidden_dim, gu_q)?;
            dispatch_mm(up_w, x_e, u_ptr.as_raw(), ffn_dim, hidden_dim, gu_q)?;
            unsafe {
                disp.swiglu_f32(stream, g_ptr, u_ptr, g_ptr, (m_e * ffn_dim) as u32)
            }
            .map_err(|e| format!("GPU moe prefill swiglu: {e}"))?;
            dispatch_mm(down_w, g_ptr.as_raw(), o_e, hidden_dim, ffn_dim, dn_q)?;
        }

        // ONE single sync + ONE single coalesced pinned-DMA D2H for ALL GPU experts in this layer!
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync pre_moe_all: {e}"))?;
        let _ = drv;
        self.d2h_f32_fast(y_all, o_ptr.as_raw())?;

        for (idx, &(eid, _)) in gpu_experts.iter().enumerate() {
            let base = offsets[idx];
            for (local_i, &(tok_i, rw)) in expert_routes[eid].iter().enumerate() {
                let dst = &mut gpu_out_accum[tok_i * hidden_dim..(tok_i + 1) * hidden_dim];
                let src = &y_all[(base + local_i) * hidden_dim..(base + local_i + 1) * hidden_dim];
                for d in 0..hidden_dim {
                    dst[d] += rw * src[d];
                }
            }
        }
        Ok(())
    }

    /// Asynchronously launches `oflo_moe_grouped_forward` on RTX 5080 for all VRAM-resident /
    /// newly admitted experts (`eid < vram_cutoff`, sorted ascending by `expert_id`) without
    /// evicting existing slots! Returns `(gpu_launched, overflow_entries_for_cpu)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_gpu_moe_chunk(
        &self,
        store: &GgufWeightStore,
        layer_idx: usize,
        g_exps: &str,
        u_exps: &str,
        d_exps: &str,
        x_chunk: &[f32],
        batch_m: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        gpu_entries: &[(usize, u32, [f32; 8])],
    ) -> Result<(bool, Vec<CpuMoeOverflowEntry>), String> {
        let mut overflow_cpu = Vec::new();
        if gpu_entries.is_empty() || batch_m == 0 || batch_m > 8 {
            for &(eid, tm, rw) in gpu_entries {
                overflow_cpu.push((eid, tm as u64, rw));
            }
            return Ok((false, overflow_cpu));
        }
        let Some(ref disp) = self.dispatcher else {
            for &(eid, tm, rw) in gpu_entries {
                overflow_cpu.push((eid, tm as u64, rw));
            }
            return Ok((false, overflow_cpu));
        };
        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            for &(eid, tm, rw) in gpu_entries {
                overflow_cpu.push((eid, tm as u64, rw));
            }
            return Ok((false, overflow_cpu));
        };
        if gpu_entries.len() > 64 {
            for &(eid, tm, rw) in gpu_entries {
                overflow_cpu.push((eid, tm as u64, rw));
            }
            return Ok((false, overflow_cpu));
        }

        let stream = self.streams.compute.raw();
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let drv = self.ctx.driver();

        let mut hit_ids = Vec::with_capacity(gpu_entries.len());
        let mut hit_slots = Vec::with_capacity(gpu_entries.len());
        let mut hit_masks = Vec::with_capacity(gpu_entries.len());
        let mut hit_weights = Vec::with_capacity(gpu_entries.len() * 8);
        let mut layer_up_off = 0usize;
        let mut layer_down_off = 0usize;
        let mut layer_gu_q = QuantFormat::Q4K;
        let mut layer_dn_q = QuantFormat::Q4K;
        let mut layer_layout = WeightLayout::Tile128SoA;

        for &(eid, tmask, rweights) in gpu_entries {
            if let Some(info) =
                self.try_admit_vram_expert(pool, store, layer_idx, eid, g_exps, u_exps, d_exps)?
            {
                layer_up_off = info.up_off;
                layer_down_off = info.down_off;
                layer_gu_q = info.gate_up_quant;
                layer_dn_q = info.down_quant;
                layer_layout = info.layout;
                hit_ids.push(eid as u32);
                hit_slots.push(info.slot);
                hit_masks.push(tmask);
                hit_weights.extend_from_slice(&rweights);
            } else {
                overflow_cpu.push((eid, tmask as u64, rweights));
            }
        }
        if hit_ids.is_empty() {
            return Ok((false, overflow_cpu));
        }

        let (Some(gu_q), Some(dn_q)) = (
            quant_to_cuda_format(layer_gu_q),
            quant_to_cuda_format(layer_dn_q),
        ) else {
            for &(eid, tm, rw) in gpu_entries {
                overflow_cpu.push((eid, tm as u64, rw));
            }
            return Ok((false, overflow_cpu));
        };

        let x_bytes = std::mem::size_of_val(x_chunk);
        let ids_bytes = hit_ids.len() * 4;
        let w_bytes = hit_weights.len() * 4;
        drv.check("cuMemcpyHtoDAsync_v2(moe_x)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(pool.x_dev.dev_ptr().as_raw(), x_chunk.as_ptr().cast(), x_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D moe_x: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(moe_ids)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(pool.hit_ids_dev.dev_ptr().as_raw(), hit_ids.as_ptr().cast(), ids_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D moe_ids: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(moe_slots)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(pool.hit_slots_dev.dev_ptr().as_raw(), hit_slots.as_ptr().cast(), ids_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D moe_slots: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(moe_masks)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(pool.hit_masks_dev.dev_ptr().as_raw(), hit_masks.as_ptr().cast(), ids_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D moe_masks: {e}"))?;
        drv.check("cuMemcpyHtoDAsync_v2(moe_w)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(pool.hit_weights_dev.dev_ptr().as_raw(), hit_weights.as_ptr().cast(), w_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D moe_w: {e}"))?;

        let desc = OfloMoeExpertDesc {
            gate_up_down_base_ptr: pool.slab_buf.dev_ptr().as_raw(),
            expert_slot_stride: pool.slot_stride as u64,
            gate_offset: 0,
            up_offset: layer_up_off as u64,
            down_offset: layer_down_off as u64,
            x_ptr: pool.x_dev.dev_ptr().as_raw(),
            out_ptr: pool.out_dev.dev_ptr().as_raw(),
            hit_expert_ids_ptr: pool.hit_ids_dev.dev_ptr().as_raw(),
            hit_slot_ids_ptr: pool.hit_slots_dev.dev_ptr().as_raw(),
            hit_token_masks_ptr: pool.hit_masks_dev.dev_ptr().as_raw(),
            hit_weights_ptr: pool.hit_weights_dev.dev_ptr().as_raw(),
            hit_count_ptr: 0,
            scratch_mid_ptr: pool.mid_dev.dev_ptr().as_raw(),
            batch_tokens: batch_m as u32,
            hidden_dim: hidden_dim as u32,
            ffn_dim: ffn_dim as u32,
            max_hits: hit_ids.len() as u32,
            gate_up_quant: gu_q as u16,
            down_quant: dn_q as u16,
            weight_layout: weight_layout_to_cuda(layer_layout) as u8,
            _pad: [0; 3],
        };
        unsafe { disp.moe_grouped_forward(stream, desc) }
            .map_err(|e| format!("GPU moe_grouped_forward: {e}"))?;
        Ok((true, overflow_cpu))
    }

    /// Synchronizes an in-flight `launch_gpu_moe_chunk` and downloads `gpu_out` directly (`zero-copy`).
    pub fn finish_gpu_moe_chunk(&self, gpu_out: &mut [f32]) -> Result<(), String> {
        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(());
        };
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync moe_grouped: {e}"))?;
        let out_bytes = std::mem::size_of_val(gpu_out);
        let drv = self.ctx.driver();
        drv.check("cuMemcpyDtoH_v2(moe_out)", unsafe {
            (drv.cu_memcpy_dtoh_v2)(
                gpu_out.as_mut_ptr().cast(),
                pool.out_dev.dev_ptr().as_raw(),
                out_bytes,
            )
        })
        .map_err(|e| format!("GPU D2H moe_out: {e}"))?;
        Ok(())
    }
}

fn quant_to_cuda_format(q: QuantFormat) -> Option<OfloQuantFormat> {
    Some(match q {
        QuantFormat::F32 => OfloQuantFormat::F32,
        QuantFormat::F16 => OfloQuantFormat::F16,
        QuantFormat::BF16 => OfloQuantFormat::BF16,
        QuantFormat::FP8E4M3 => OfloQuantFormat::FP8E4M3,
        QuantFormat::Q8_0 => OfloQuantFormat::Q8_0,
        QuantFormat::Q4K => OfloQuantFormat::Q4K,
        QuantFormat::Q5K => OfloQuantFormat::Q5K,
        QuantFormat::Q6K => OfloQuantFormat::Q6K,
        QuantFormat::IQ4XS => OfloQuantFormat::IQ4XS,
        QuantFormat::IQ4NL => OfloQuantFormat::IQ4NL,
        QuantFormat::IQ3S => OfloQuantFormat::IQ3S,
        QuantFormat::IQ3XXS => OfloQuantFormat::IQ3XXS,
        QuantFormat::IQ2XXS => OfloQuantFormat::IQ2XXS,
        QuantFormat::IQ2XS => OfloQuantFormat::IQ2XS,
        QuantFormat::IQ2S => OfloQuantFormat::IQ2S,
        QuantFormat::IQ1S => OfloQuantFormat::IQ1S,
        QuantFormat::IQ1M => OfloQuantFormat::IQ1M,
        QuantFormat::MXFP4 => OfloQuantFormat::MXFP4,
    })
}

#[derive(Default)]
struct HcHostScratch {
    tilde_r: Vec<f32>,
    di: Vec<f32>,
    down_silu: Vec<f32>,
    up: Vec<f32>,
}

/// Real GGUF weight-backed inference backend wired directly to `oflo-cuda` (`nvcuda.dll`),
/// `oflo-cpu` (Zen 5 AVX-512 `SpinPool`, `gemv_matrix`, `HybridMoeExecutor`, `dequant_iq4nl_row`),
/// `oflo-kv` (`PagedKvPool`, `SsmSnapshotRing`, `RadixPrefixTree`),
/// `oflo-bw` (Win11 `IoRing`/`OVERLAPPED` DirectIO PLE/Engram prefetcher), and
/// `oflo-tier` (live DXGI `WddmBudgetGuard`, `MoeExpertCache`, `U_eff(m)` union batcher, `c*` split).
pub struct GgufCpuHybridBackend {
    pub store: Arc<GgufWeightStore>,
    pub pool: Arc<SpinPool>,
    pub plan: CompiledExecutionPlan,
    pub cuda: Option<CudaGpuRuntime>,
    pub ple_prefetcher: Option<PleEngramPrefetcher>,
    pub moe_cache: Mutex<MoeExpertCache>,
    pub split_ctrl: Mutex<OnlineSplitController>,
    pub kv_pool: Mutex<PagedKvPool<HostMemoryBackend>>,
    pub mla_cache: Option<Mutex<MlaCache<HostMemoryBackend>>>,
    pub ssm_ring: Option<Mutex<SsmSnapshotRing<HostMemoryBackend>>>,
    pub radix: Arc<RadixPrefixTree>,
    /// Bounded per-sequence dilated PLE conv1d ring (`seq_id -> (base_pos, VecDeque<Vec<f32>>)`
    /// holding only the last `(k_sz - 1) * dilation + 1 <= 16` frames = <= 512 KiB vs 64 MiB!).
    ple_conv_history: Mutex<PleConvHistoryMap>,
    /// Bounded RAM cache (256 MiB) for hot Shard-1 `IQ4_NL` PLE n-gram rows.
    ple_row_cache: RwLock<HashMap<u64, Vec<u8>>>,
    ple_row_cache_bytes: AtomicUsize,
    /// Grow-only reusable HC scratch buffers avoiding 80x `VirtualAlloc` zero-page faults per prefill!
    hc_scratch: Mutex<HcHostScratch>,
    layer_to_attn_idx: Vec<Option<usize>>,
    layer_to_ssm_idx: Vec<Option<usize>>,
    seq_kv_len: Mutex<HashMap<u32, usize>>,
}

impl GgufCpuHybridBackend {
    pub fn new(
        discovered: &DiscoveredGgufModel,
        plan: CompiledExecutionPlan,
    ) -> Result<Self, String> {
        let store = Arc::new(GgufWeightStore::open(discovered)?);
        let pool = Arc::new(SpinPool::physical_default());
        let host_mem = Arc::new(HostMemoryBackend::new());

        let mut layer_to_attn_idx = vec![None; plan.layers.len()];
        let mut layer_to_ssm_idx = vec![None; plan.layers.len()];
        let mut attn_n = 0usize;
        let mut ssm_n = 0usize;
        for (idx, l) in plan.layers.iter().enumerate() {
            if l.is_mtp_layer {
                continue;
            }
            match l.mixer {
                LayerMixerKind::GatedDeltaNetSsm { .. } => {
                    layer_to_ssm_idx[idx] = Some(ssm_n);
                    ssm_n += 1;
                }
                LayerMixerKind::GqaAttention { .. } | LayerMixerKind::MlaAttention { .. } => {
                    layer_to_attn_idx[idx] = Some(attn_n);
                    attn_n += 1;
                }
            }
        }

        let hp = &plan.hyper;
        let max_pages = (hp.context_length.min(4096) / 16).max(32);
        let kv_cfg = PagedKvConfig {
            num_attn_layers: attn_n.max(1),
            n_kv_heads: hp.head_count_kv.max(1),
            head_dim: hp.key_length.max(1),
            dtype: KvDtype::Fp16,
            max_pages,
        };
        let kv_pool = PagedKvPool::new(Arc::clone(&host_mem), kv_cfg)
            .map_err(|e| format!("init PagedKvPool: {e}"))?;

        let mla_cache = if hp.kv_lora_rank > 0 && attn_n > 0 {
            let mla_cfg = MlaConfig {
                num_layers: attn_n,
                kv_lora_rank: hp.kv_lora_rank,
                qk_rope_head_dim: hp.rope_dim.max(1),
                indexer_heads: hp.indexer_head_count.max(1),
                indexer_dim: hp.indexer_key_length.max(1),
                csa2_top_k: hp.indexer_top_k.max(128),
                local_window: 128,
                sink_tokens: 4,
                dtype: MlaDtype::Fp16,
                max_pages,
            };
            let cache = MlaCache::new(Arc::clone(&host_mem), mla_cfg)
                .map_err(|e| format!("init MlaCache: {e}"))?;
            Some(Mutex::new(cache))
        } else {
            None
        };

        let ssm_ring = if ssm_n > 0 {
            let spec = SsmLayerSpec {
                num_ssm_layers: ssm_n,
                num_heads: hp.ssm_time_step_rank.max(hp.ssm_group_count).max(1),
                state_dim_k: hp.ssm_state_size.max(1),
                state_dim_v: hp.ssm_state_size.max(1),
                conv_taps: hp.ssm_conv_kernel.max(1),
                conv_channels: (hp.ssm_inner_size * 2).max(hp.embedding_length),
                dtype: SsmStateDtype::F32,
            };
            let ring = SsmSnapshotRing::new(Arc::clone(&host_mem), spec, 8, 6)
                .map_err(|e| format!("init SsmSnapshotRing: {e}"))?;
            Some(Mutex::new(ring))
        } else {
            None
        };

        let cuda = CudaGpuRuntime::try_init(0, hp.embedding_length, plan.memory.usable_vram_bytes);
        if let Some(ref cu) = cuda {
            if cu.has_loaded_kernels() {
                if ssm_n > 0 {
                    cu.init_gpu_ssm(
                        ssm_n,
                        hp.ssm_time_step_rank.max(hp.ssm_group_count).max(1),
                        hp.ssm_state_size.max(1),
                        (hp.ssm_inner_size * 2).max(hp.embedding_length),
                        hp.ssm_conv_kernel.max(1),
                    );
                }
                if attn_n > 0 && hp.kv_lora_rank == 0 {
                    let gpu_max_pages = (hp.context_length.min(8192) / 16).max(32);
                    cu.init_gpu_kv(attn_n, hp.head_count_kv.max(1), hp.key_length.max(1), gpu_max_pages);
                }
                // Preload & repack all static backbone 2D weights (`OfloTile128`) and 1D norms/biases
                // once during startup so cold TTFT & prompt_ms measure pure inference, NOT disk I/O!
                let mut static_2d_names: Vec<String> = Vec::new();
                let mut static_1d_names: Vec<String> = Vec::new();
                for l in &plan.layers {
                    if l.is_mtp_layer {
                        continue;
                    }
                    for (role, tname) in &l.tensors {
                        if matches!(
                            role.as_str(),
                            "ple_table"
                                | "ffn_gate_exps"
                                | "ffn_up_exps"
                                | "ffn_down_exps"
                                | "indexer_q_proj"
                                | "indexer_k_proj"
                                | "indexer_q_norm"
                                | "indexer_k_norm"
                        ) {
                            continue;
                        }
                        if let Some(meta) = store.meta(tname) {
                            if meta.dims.len() >= 2 && !role.ends_with("conv1d") {
                                static_2d_names.push(tname.clone());
                            } else {
                                static_1d_names.push(tname.clone());
                            }
                        }
                    }
                }
                for extra in ["output_hc_down.weight", "output_hc_up.weight", "output.weight"] {
                    if store.meta(extra).is_some() {
                        static_2d_names.push(extra.to_string());
                    }
                }
                for extra_1d in ["output_norm.weight", "output_hc_norm.weight"] {
                    if store.meta(extra_1d).is_some() {
                        static_1d_names.push(extra_1d.to_string());
                    }
                }
                // Parallel disk read + OfloTile128 repack across Zen 5 physical cores, then GPU H2D.
                if !static_2d_names.is_empty() {
                    let s_ref = &store;
                    let names_ref = &static_2d_names;
                    pool.parallel_for(names_ref.len(), |lo, hi| {
                        for name in &names_ref[lo..hi] {
                            let _ = s_ref.get_matrix_bytes(name);
                        }
                    });
                    for tname in &static_2d_names {
                        if let Ok((bytes, rows, cols, quant, layout)) = store.get_matrix_bytes(tname) {
                            if cu
                                .preload_weight_with_meta(tname, &bytes, rows, cols, quant, layout)
                                .unwrap_or(false)
                            {
                                // Reclaim ~2.5 GiB duplicate host RAM once resident in GDDR7 VRAM!
                                store.evict_static_host_copy(tname);
                            }
                        }
                    }
                }
                for tname in &static_1d_names {
                    let _ = store.get_f32_vec(tname);
                }

                // Explicitly reserve GraphWorkspace inside WddmVramBudget BEFORE MoE slab pool
                // so scratch buffers (`x_dev`, `y_dev`, `pre_x/out_dev`, `q/k/v`) NEVER spill!
                let rem_before_ws = cu.remaining_vram_bytes();
                let ws_bytes = if rem_before_ws > 2 * 1024 * MIB {
                    512 * MIB
                } else {
                    (rem_before_ws / 6).min(256 * MIB)
                };
                if ws_bytes > 0 {
                    let _ = cu.reserve_graph_workspace(ws_bytes);
                }

                // Allocate ONE contiguous WDDM-guarded GDDR7 VRAM slab pool for hot MoE experts!
                let mut max_slab_bytes = 0usize;
                let mut num_moe_layers = 0usize;
                let mut total_moe_experts = 0usize;
                let mut moe_ffn_dim = hp.expert_ffn_length.max(1);
                for l in &plan.layers {
                    if l.is_mtp_layer {
                        continue;
                    }
                    if let LayerFfnKind::RoutedMoe {
                        n_experts,
                        expert_dim,
                        ..
                    } = l.ffn
                    {
                        num_moe_layers += 1;
                        total_moe_experts += n_experts;
                        moe_ffn_dim = moe_ffn_dim.max(expert_dim);
                        if let (Some(gn), Some(un), Some(dn)) = (
                            l.tensors.get("ffn_gate_exps"),
                            l.tensors.get("ffn_up_exps"),
                            l.tensors.get("ffn_down_exps"),
                        ) {
                            if let (Some(gm), Some(um), Some(dm)) =
                                (store.meta(gn), store.meta(un), store.meta(dn))
                            {
                                if let (Ok(gq), Ok(uq), Ok(dq)) = (
                                    ggml_type_to_quant(gm.ggml_type),
                                    ggml_type_to_quant(um.ggml_type),
                                    ggml_type_to_quant(dm.ggml_type),
                                ) {
                                    let gb = (gm.dims[1] as usize)
                                        * ((gm.dims[0] as usize) / gq.block_elems())
                                        * gq.raw_block_bytes();
                                    let ub = (um.dims[1] as usize)
                                        * ((um.dims[0] as usize) / uq.block_elems())
                                        * uq.raw_block_bytes();
                                    let db = (dm.dims[1] as usize)
                                        * ((dm.dims[0] as usize) / dq.block_elems())
                                        * dq.raw_block_bytes();
                                    let up_off = align_up(gb, 256);
                                    let dn_off = align_up(up_off + ub, 256);
                                    max_slab_bytes = max_slab_bytes.max(dn_off + db);
                                }
                            }
                        }
                    }
                }
                if max_slab_bytes > 0 && total_moe_experts > 0 {
                    let _ = cu.init_moe_slab_pool(
                        max_slab_bytes,
                        num_moe_layers,
                        hp.expert_count.max(1),
                        total_moe_experts,
                        hp.embedding_length,
                        moe_ffn_dim,
                    );
                }
            }
        }

        // Initialize verbatim DirectIO/Win11 IoRing PLE prefetcher via `oflo-bw` when PLE exists.
        let ple_prefetcher = discovered
            .tensor_index
            .get("per_layer_token_embd.weight")
            .and_then(|meta| {
                let shard = discovered.shards.get(meta.shard_idx)?;
                let cols = *meta.dims.first()?;
                let rows = *meta.dims.get(1)?;
                let quant = TensorQuantFormat::from_ggml_type(meta.ggml_type)?;
                let total_bytes = quant.raw_matrix_bytes(rows, cols);
                let span = TensorFileSpan::new(
                    meta.shard_idx as u16,
                    shard.data_offset + meta.rel_offset,
                    total_bytes,
                );
                let spec = LookupTableSpec::new(
                    "per_layer_token_embd.weight",
                    quant,
                    rows,
                    cols,
                    span,
                )
                .ok()?;
                let reader = Arc::new(NvmeDirectReader::open(&shard.path, 64).ok()?);
                Some(PleEngramPrefetcher::new(spec, reader))
            });

        // Initialize `oflo-tier` 3-Tier MoE cache metadata + online c* split controller.
        let n_layers = hp.backbone_blocks.max(1);
        let n_exps = hp.expert_count.max(1);
        let mut moe_cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: n_layers as u16,
            num_experts_per_layer: n_exps as u16,
            total_vram_slots: ((n_layers * n_exps) as f32
                * plan.vram_cache_fraction.clamp(0.0, 1.0))
                .round() as u32,
            vram_base_dev_ptr: 0,
            vram_slot_stride_bytes: 1536 * 1024,
            crf_half_life_steps: 64.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        let vram_cutoff = ((n_exps as f32) * plan.vram_cache_fraction.clamp(0.0, 1.0)).round() as usize;
        for l in 0..n_layers {
            for e in 0..n_exps {
                let key = ExpertKey::new(l as u16, e as u16);
                if e < vram_cutoff {
                    moe_cache.register_vram_static_expert(key, 0, 0);
                } else {
                    moe_cache.register_pinned_ram_expert(key, 0, 0, 0, 1.0);
                }
            }
        }
        let split_ctrl = OnlineSplitController::new_rtx5080_zen5();

        Ok(Self {
            store,
            pool,
            plan,
            cuda,
            ple_prefetcher,
            moe_cache: Mutex::new(moe_cache),
            split_ctrl: Mutex::new(split_ctrl),
            kv_pool: Mutex::new(kv_pool),
            mla_cache,
            ssm_ring,
            radix: Arc::new(RadixPrefixTree::new(1024)),
            ple_conv_history: Mutex::new(HashMap::new()),
            ple_row_cache: RwLock::new(HashMap::new()),
            ple_row_cache_bytes: AtomicUsize::new(0),
            hc_scratch: Mutex::new(HcHostScratch::default()),
            layer_to_attn_idx,
            layer_to_ssm_idx,
            seq_kv_len: Mutex::new(HashMap::new()),
        })
    }

    /// Executes Qwen4Exp Hyper-Connections pre-mixer / pre-FFN read-mix:
    /// - `T == 1`: single-sync fused GPU `hc_down(scale=inv_cnt) -> swiglu(ones) -> hc_up` + AVX-512 read-mix.
    /// - `T >= 2`: 8-core parallel `branchwise_rms_norm_f32` + GPU GEMM + 8-core parallel AVX-512 `hc_read_mix_row_fast`.
    #[allow(clippy::too_many_arguments)]
    fn run_hc_pre_mix(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        stream_w: usize,
        d_emb: usize,
        cnt: usize,
        lr: usize,
        rms_eps: f32,
        hc_norm_name: &str,
        down_name: &str,
        up_name: &str,
        normed_batch: &mut [f32],
    ) -> Result<Vec<Vec<f32>>, String> {
        let inv_cnt = 1.0_f32 / (cnt as f32);
        let w = self.store.get_f32_vec(hc_norm_name)?;
        let mut hcs = self.hc_scratch.lock().unwrap_or_else(|e| e.into_inner());
        let tr_len = batch_tokens * stream_w;
        if hcs.tilde_r.len() < tr_len {
            hcs.tilde_r.resize(tr_len, 0.0);
        }
        let di_dim = lr + cnt;
        let di_len = batch_tokens * di_dim;
        if hcs.di.len() < di_len {
            hcs.di.resize(di_len, 0.0);
        }
        let ds_len = batch_tokens * lr;
        if hcs.down_silu.len() < ds_len {
            hcs.down_silu.resize(ds_len, 0.0);
        }
        if hcs.up.len() < tr_len {
            hcs.up.resize(tr_len, 0.0);
        }
        let HcHostScratch {
            tilde_r,
            di,
            down_silu,
            up,
        } = &mut *hcs;
        let tilde_r_batch = &mut tilde_r[..tr_len];
        let di_batch = &mut di[..di_len];
        let down_silu_batch = &mut down_silu[..ds_len];
        let up_batch = &mut up[..tr_len];

        if batch_tokens >= 8 {
            let tr_addr = tilde_r_batch.as_mut_ptr() as usize;
            let w_ref = w.as_slice();
            self.pool.parallel_for(batch_tokens, |lo, hi| {
                for tok_i in lo..hi {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (tr_addr as *mut f32).add(tok_i * stream_w),
                            stream_w,
                        )
                    };
                    qwen4exp::branchwise_rms_norm_f32(
                        &hidden[tok_i * stream_w..(tok_i + 1) * stream_w],
                        w_ref,
                        cnt,
                        d_emb,
                        rms_eps,
                        dst,
                    );
                }
            });
        } else {
            for tok_i in 0..batch_tokens {
                qwen4exp::branchwise_rms_norm_f32(
                    &hidden[tok_i * stream_w..(tok_i + 1) * stream_w],
                    &w,
                    cnt,
                    d_emb,
                    rms_eps,
                    &mut tilde_r_batch[tok_i * stream_w..(tok_i + 1) * stream_w],
                );
            }
        }

        // T == 1 single-sync GPU fused HC path (ZERO host RAM weight lookup)!
        if batch_tokens == 1 {
            if let Some(ref cu) = self.cuda {
                let mut di_tail = vec![0.0_f32; cnt];
                if cu.try_gpu_hc_t1(
                    &self.store,
                    down_name,
                    up_name,
                    tilde_r_batch,
                    lr,
                    cnt,
                    inv_cnt,
                    &mut di_tail,
                    up_batch,
                )? {
                    let inj: Vec<f32> = di_tail
                        .iter()
                        .map(|&v| 2.0_f32 * sigmoid_f32(v))
                        .collect();
                    hc_read_mix_row_fast(tilde_r_batch, up_batch, normed_batch, cnt, d_emb, inv_cnt);
                    return Ok(vec![inj]);
                }
            }
        }

        self.matvec_batch(down_name, batch_tokens, tilde_r_batch, di_batch)?;

        let mut injects = Vec::with_capacity(batch_tokens);
        for tok_i in 0..batch_tokens {
            let di_row = &di_batch[tok_i * di_dim..(tok_i + 1) * di_dim];
            let d_out = &mut down_silu_batch[tok_i * lr..(tok_i + 1) * lr];
            for i in 0..lr {
                d_out[i] = silu_f32(di_row[i] * inv_cnt);
            }
            let mut inj = Vec::with_capacity(cnt);
            for s in 0..cnt {
                inj.push(2.0_f32 * sigmoid_f32(di_row[lr + s] * inv_cnt));
            }
            injects.push(inj);
        }

        self.matvec_batch(up_name, batch_tokens, down_silu_batch, up_batch)?;

        if batch_tokens >= 8 {
            let norm_addr = normed_batch.as_mut_ptr() as usize;
            let tr_ref = &*tilde_r_batch;
            let up_ref = &*up_batch;
            self.pool.parallel_for(batch_tokens, |lo, hi| {
                for tok_i in lo..hi {
                    let tr = &tr_ref[tok_i * stream_w..(tok_i + 1) * stream_w];
                    let up_r = &up_ref[tok_i * stream_w..(tok_i + 1) * stream_w];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (norm_addr as *mut f32).add(tok_i * d_emb),
                            d_emb,
                        )
                    };
                    hc_read_mix_row_fast(tr, up_r, dst, cnt, d_emb, inv_cnt);
                }
            });
        } else {
            for tok_i in 0..batch_tokens {
                let tr = &tilde_r_batch[tok_i * stream_w..(tok_i + 1) * stream_w];
                let up_r = &up_batch[tok_i * stream_w..(tok_i + 1) * stream_w];
                let dst = &mut normed_batch[tok_i * d_emb..(tok_i + 1) * d_emb];
                hc_read_mix_row_fast(tr, up_r, dst, cnt, d_emb, inv_cnt);
            }
        }
        Ok(injects)
    }

    fn apply_hc_post_residual(
        &self,
        hidden: &mut [f32],
        sub_out: &[f32],
        injects: &[Vec<f32>],
        batch_tokens: usize,
        stream_w: usize,
        d_emb: usize,
    ) {
        if batch_tokens >= 16 {
            let h_addr = hidden.as_mut_ptr() as usize;
            self.pool.parallel_for(batch_tokens, |lo, hi| {
                for tok_i in lo..hi {
                    let h_full = unsafe {
                        std::slice::from_raw_parts_mut(
                            (h_addr as *mut f32).add(tok_i * stream_w),
                            stream_w,
                        )
                    };
                    let m_out = &sub_out[tok_i * d_emb..(tok_i + 1) * d_emb];
                    for (s, &w_s) in injects[tok_i].iter().enumerate() {
                        let base = s * d_emb;
                        for d in 0..d_emb {
                            h_full[base + d] += w_s * m_out[d];
                        }
                    }
                }
            });
        } else {
            for (tok_i, inj) in injects.iter().enumerate() {
                let h_full = &mut hidden[tok_i * stream_w..(tok_i + 1) * stream_w];
                let m_out = &sub_out[tok_i * d_emb..(tok_i + 1) * d_emb];
                for (s, &w_s) in inj.iter().enumerate() {
                    let base = s * d_emb;
                    for d in 0..d_emb {
                        h_full[base + d] += w_s * m_out[d];
                    }
                }
            }
        }
    }

    fn matvec(&self, tensor_name: &str, x: &[f32], y: &mut [f32]) -> Result<(), String> {
        if let Some(ref cu) = self.cuda {
            if cu.try_gpu_linear_resident(tensor_name, x, y, 1)? {
                return Ok(());
            }
        }
        let (bytes, rows, cols, quant, layout) = self.store.get_matrix_bytes(tensor_name)?;
        if cols != x.len() || rows != y.len() {
            return Err(format!(
                "matvec shape mismatch for '{tensor_name}': weight [{rows}, {cols}] vs x[{}] -> y[{}]",
                x.len(),
                y.len()
            ));
        }
        if let Some(ref cu) = self.cuda {
            if cu.try_gpu_gemv(tensor_name, &bytes, x, y, rows, cols, quant, layout)? {
                return Ok(());
            }
        }
        gemv_matrix(
            Some(&self.pool),
            &bytes,
            x,
            y,
            rows,
            cols,
            quant,
            layout,
        );
        Ok(())
    }

    /// Batched linear projection `[batch, cols] x [rows, cols]^T -> [batch, rows]`, dispatching
    /// `M >= 64` via RTX 5080 `sm_120a` Tensor Core `gemm_bf16_mma` and `2 <= M < 64` via
    /// FP32 `gemv_batch`, resolving VRAM-resident weights directly with ZERO host RAM access!
    fn matvec_batch(
        &self,
        tensor_name: &str,
        batch: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        if batch <= 1 {
            return self.matvec(tensor_name, x, y);
        }
        if let Some(ref cu) = self.cuda {
            if cu.try_gpu_linear_resident(tensor_name, x, y, batch)? {
                return Ok(());
            }
        }
        let (bytes, rows, cols, quant, layout) = self.store.get_matrix_bytes(tensor_name)?;
        if cols * batch != x.len() || rows * batch != y.len() {
            return Err(format!(
                "matvec_batch shape mismatch for '{tensor_name}': weight [{rows}, {cols}] vs x[{}]/batch({batch}) -> y[{}]",
                x.len(),
                y.len()
            ));
        }
        if let Some(ref cu) = self.cuda {
            if cu.try_gpu_gemm_batch(tensor_name, &bytes, x, y, batch, rows, cols, quant, layout)? {
                return Ok(());
            }
        }
        for t in 0..batch {
            gemv_matrix(
                Some(&self.pool),
                &bytes,
                &x[t * cols..(t + 1) * cols],
                &mut y[t * rows..(t + 1) * rows],
                rows,
                cols,
                quant,
                layout,
            );
        }
        Ok(())
    }

    fn ensure_seq_ready(&self, seq_id: u32, pos: usize) -> Result<(), String> {
        let sid = SeqId(seq_id as u64);
        {
            let mut kv = self.kv_pool.lock().unwrap_or_else(|e| e.into_inner());
            if kv.sequence_view(sid).is_err() {
                kv.create_sequence(sid)
                    .map_err(|e| format!("kv create_sequence: {e}"))?;
            }
            let cur_pages = kv
                .sequence_view(sid)
                .map(|v| v.page_table.len())
                .unwrap_or(0);
            let need_tokens = pos + 1;
            if cur_pages * 16 < need_tokens {
                kv.reserve_for_tokens(sid, need_tokens, StreamHandle::DEFAULT)
                    .map_err(|e| format!("kv reserve_for_tokens: {e}"))?;
            }
        }
        if let Some(mla_mtx) = &self.mla_cache {
            let mut mla = mla_mtx.lock().unwrap_or_else(|e| e.into_inner());
            if mla.page_table(sid).is_err() {
                mla.create_sequence(sid)
                    .map_err(|e| format!("mla create_sequence: {e}"))?;
            }
            mla.reserve(sid, pos + 1)
                .map_err(|e| format!("mla reserve: {e}"))?;
        }
        if let Some(ring_mtx) = &self.ssm_ring {
            let mut ring = ring_mtx.lock().unwrap_or_else(|e| e.into_inner());
            if ring.active_slot(sid).is_err() {
                ring.alloc_sequence(sid, StreamHandle::DEFAULT)
                    .map_err(|e| format!("ssm alloc_sequence: {e}"))?;
            }
        }
        Ok(())
    }
}

impl LayerComputeBackend for GgufCpuHybridBackend {
    fn backend_label(&self) -> String {
        let feat = detect_cpu_features();
        if let Some(ref cu) = self.cuda {
            let p = cu.ctx.props();
            let mode = if cu.has_loaded_kernels() {
                "cuda+avx"
            } else {
                "driver-ready+cpu"
            };
            format!(
                "oflo-gguf-{mode}-sm{}{}-{:?}-{}c",
                p.cc_major,
                p.cc_minor,
                feat.tier,
                self.pool.num_threads()
            )
        } else {
            format!(
                "oflo-gguf-cpu-{:?}-{}c",
                feat.tier,
                self.pool.num_threads()
            )
        }
    }

    fn embed_tokens(&self, tokens: &[u32], stream_width: usize) -> Result<Vec<f32>, String> {
        let meta = self
            .store
            .meta("token_embd.weight")
            .ok_or_else(|| "missing token_embd.weight".to_string())?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let embd_dim = meta.dims[0] as usize;
        let row_bytes = (embd_dim / quant.block_elems()) * quant.raw_block_bytes();
        let mut raw_row = vec![0u8; row_bytes];
        let mut row_f32 = vec![0.0_f32; embd_dim];
        let mut out = vec![0.0_f32; tokens.len() * stream_width];
        let hc_streams = (stream_width / embd_dim).max(1);

        for (t_idx, &tok) in tokens.iter().enumerate() {
            let rel_off = (tok as u64) * (row_bytes as u64);
            self.store
                .read_slice_into("token_embd.weight", rel_off, &mut raw_row)?;
            dequant_row_f32(&raw_row, embd_dim, quant, &mut row_f32)?;
            // For Hyper-Connections (count=4), initialize all stream copies from token embedding.
            let dst = &mut out[t_idx * stream_width..(t_idx + 1) * stream_width];
            for s in 0..hc_streams {
                let slice_end = ((s + 1) * embd_dim).min(stream_width);
                let len = slice_end - s * embd_dim;
                dst[s * embd_dim..slice_end].copy_from_slice(&row_f32[..len]);
            }
        }
        Ok(out)
    }

    fn forward_layer(
        &self,
        seq_id: u32,
        layer_spec: &CompiledLayerSpec,
        start_pos: usize,
        batch_tokens: usize,
        hidden: &mut [f32],
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        telemetry: &EngineTelemetry,
    ) -> Result<(), String> {
        let hp = &self.plan.hyper;
        let d_emb = hp.embedding_length;
        let stream_w = hidden.len() / batch_tokens.max(1);
        let sid = SeqId(seq_id as u64);

        if batch_tokens == 0 {
            return Ok(());
        }
        self.ensure_seq_ready(seq_id, start_pos + batch_tokens - 1)?;

        // 0. Optional Shard-1 PLE injection on blk.1 (BEFORE hc_attn on 4-stream residual R!)
        let t_ple0 = if prof().enabled { Some(Instant::now()) } else { None };
        if layer_spec.has_ple_inject {
            if let (Some(rows_batch), Some(ple_spec)) = (ple_rows, &hp.ple) {
                let hc_cnt = hp
                    .hyper_connection
                    .map(|h| h.count as usize)
                    .unwrap_or(1)
                    .max(1);
                let row_dim = ple_spec.embd_dim as usize;
                let row_bytes = (row_dim / 32) * 18;
                // Deduplicated RAM-cached PLE lookup (256 MiB bounded RAM cache -> misses fetched
                // ONCE via Win11 IoRing coalesced DirectIO `oflo-bw`).
                let mut missing_row_ids: Vec<u64> = Vec::new();
                {
                    let cache_r = self
                        .ple_row_cache
                        .read()
                        .unwrap_or_else(|e| e.into_inner());
                    for rows in rows_batch.iter().take(batch_tokens) {
                        for &rid in rows {
                            if !cache_r.contains_key(&rid) {
                                missing_row_ids.push(rid);
                            }
                        }
                    }
                }
                missing_row_ids.sort_unstable();
                missing_row_ids.dedup();
                let prefetched = if !missing_row_ids.is_empty() {
                    self.ple_prefetcher
                        .as_ref()
                        .and_then(|pf| pf.prefetch_rows_batch(&missing_row_ids, 64 * 1024).ok())
                } else {
                    None
                };
                if !missing_row_ids.is_empty() {
                    const PLE_CACHE_CAP_BYTES: usize = 256 * 1024 * 1024;
                    let mut raw_fb = vec![0u8; row_bytes];
                    let mut to_insert: Vec<(u64, Vec<u8>)> = Vec::new();
                    for &rid in &missing_row_ids {
                        if let Some(raw_hit) = prefetched.as_ref().and_then(|b| b.get_row(rid)) {
                            to_insert.push((rid, raw_hit.to_vec()));
                        } else if self
                            .store
                            .read_slice_into(
                                "per_layer_token_embd.weight",
                                rid * (row_bytes as u64),
                                &mut raw_fb,
                            )
                            .is_ok()
                        {
                            to_insert.push((rid, raw_fb.clone()));
                        }
                    }
                    let cur_b = self.ple_row_cache_bytes.load(Ordering::Relaxed);
                    if cur_b < PLE_CACHE_CAP_BYTES && !to_insert.is_empty() {
                        let mut cache_w = self
                            .ple_row_cache
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        let mut added = 0usize;
                        for (rid, data) in to_insert {
                            if cur_b + added + data.len() > PLE_CACHE_CAP_BYTES {
                                break;
                            }
                            if let std::collections::hash_map::Entry::Vacant(e) = cache_w.entry(rid) {
                                added += data.len();
                                e.insert(data);
                            }
                        }
                        self.ple_row_cache_bytes.fetch_add(added, Ordering::Relaxed);
                    }
                }

                let mut ple_e_batch = vec![0.0_f32; batch_tokens * d_emb];
                {
                    let cache_r = self
                        .ple_row_cache
                        .read()
                        .unwrap_or_else(|e| e.into_inner());
                    let mut raw_fallback = vec![0u8; row_bytes];
                    let mut dec = vec![0.0_f32; row_dim];
                    for tok_i in 0..batch_tokens {
                        if let Some(rows) = rows_batch.get(tok_i) {
                            let dst_e = &mut ple_e_batch[tok_i * d_emb..(tok_i + 1) * d_emb];
                            for (head_i, &row_id) in rows.iter().enumerate() {
                                if (head_i + 1) * row_dim > d_emb {
                                    break;
                                }
                                if let Some(cached) = cache_r.get(&row_id) {
                                    dequant_iq4nl_row(cached, &mut dec);
                                    dst_e[head_i * row_dim..(head_i + 1) * row_dim]
                                        .copy_from_slice(&dec);
                                } else if let Some(raw_hit) =
                                    prefetched.as_ref().and_then(|b| b.get_row(row_id))
                                {
                                    dequant_iq4nl_row(raw_hit, &mut dec);
                                    dst_e[head_i * row_dim..(head_i + 1) * row_dim]
                                        .copy_from_slice(&dec);
                                } else if self
                                    .store
                                    .read_slice_into(
                                        "per_layer_token_embd.weight",
                                        row_id * (row_bytes as u64),
                                        &mut raw_fallback,
                                    )
                                    .is_ok()
                                {
                                    dequant_iq4nl_row(&raw_fallback, &mut dec);
                                    dst_e[head_i * row_dim..(head_i + 1) * row_dim]
                                        .copy_from_slice(&dec);
                                }
                            }
                        }
                    }
                }

                if let (
                    Some(key_name),
                    Some(val_name),
                    Some(nq_name),
                    Some(nk_name),
                    Some(nc_name),
                    Some(conv_name),
                ) = (
                    layer_spec.tensors.get("ple_key"),
                    layer_spec.tensors.get("ple_value"),
                    layer_spec.tensors.get("ple_norm_query"),
                    layer_spec.tensors.get("ple_norm_key"),
                    layer_spec.tensors.get("ple_norm_conv"),
                    layer_spec.tensors.get("ple_conv1d"),
                ) {
                    let mut key_batch = vec![0.0_f32; batch_tokens * stream_w];
                    let mut val_batch = vec![0.0_f32; batch_tokens * d_emb];
                    self.matvec_batch(key_name, batch_tokens, &ple_e_batch, &mut key_batch)?;
                    self.matvec_batch(val_name, batch_tokens, &ple_e_batch, &mut val_batch)?;
                    let nq = self.store.get_f32_vec(nq_name)?;
                    let nk = self.store.get_f32_vec(nk_name)?;
                    let nc = self.store.get_f32_vec(nc_name)?;
                    let conv_w = self.store.get_f32_vec(conv_name)?;
                    let k_sz = (ple_spec.conv_kernel as usize).max(1);
                    let dilation = (ple_spec.ngram_size as usize).max(1);

                    let ring_cap = (k_sz.saturating_sub(1) * dilation) + 1;
                    let mut hist_map = self
                        .ple_conv_history
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    let (base_pos, seq_ring) = hist_map
                        .entry(seq_id)
                        .or_insert_with(|| (0, VecDeque::with_capacity(ring_cap + 1)));
                    let mut gated = vec![0.0_f32; stream_w];
                    let mut norm_conv = vec![0.0_f32; stream_w];

                    for tok_i in 0..batch_tokens {
                        let pos = start_pos + tok_i;
                        let h_full = &mut hidden[tok_i * stream_w..(tok_i + 1) * stream_w];
                        qwen4exp::ple_signed_sqrt_cross_gate_f32(
                            h_full,
                            &key_batch[tok_i * stream_w..(tok_i + 1) * stream_w],
                            &val_batch[tok_i * d_emb..(tok_i + 1) * d_emb],
                            &nq,
                            &nk,
                            &nc,
                            hc_cnt,
                            d_emb,
                            hp.rms_eps,
                            &mut gated,
                            &mut norm_conv,
                        );
                        // Maintain exact bounded ring covering `[pos - (ring_cap - 1) ..= pos]`.
                        if pos < *base_pos {
                            seq_ring.clear();
                            *base_pos = pos;
                        } else if *base_pos + seq_ring.len() > pos {
                            seq_ring.truncate(pos - *base_pos);
                        }
                        while *base_pos + seq_ring.len() < pos {
                            seq_ring.push_back(vec![0.0_f32; stream_w]);
                            if seq_ring.len() > ring_cap {
                                seq_ring.pop_front();
                                *base_pos += 1;
                            }
                        }
                        let mut frame = if seq_ring.len() >= ring_cap {
                            let reused = seq_ring.pop_front().unwrap();
                            *base_pos += 1;
                            reused
                        } else {
                            vec![0.0_f32; stream_w]
                        };
                        frame.copy_from_slice(&norm_conv);
                        seq_ring.push_back(frame);

                        // Dilated causal depthwise 1D conv (kernel=4, dilation=3) + SiLU + residual.
                        if conv_w.len() >= stream_w * k_sz {
                            for c in 0..stream_w {
                                let w_base = c * k_sz;
                                let mut acc = 0.0_f32;
                                for k in 0..k_sz {
                                    let back = (k_sz - 1 - k) * dilation;
                                    if pos >= back {
                                        let tap_pos = pos - back;
                                        if tap_pos >= *base_pos {
                                            if let Some(tap_frame) = seq_ring.get(tap_pos - *base_pos) {
                                                acc += tap_frame[c] * conv_w[w_base + k];
                                            }
                                        }
                                    }
                                }
                                h_full[c] += gated[c] + silu_f32(acc);
                            }
                        } else {
                            for c in 0..stream_w {
                                h_full[c] += gated[c];
                            }
                        }
                    }
                }
            }
        }

        // 1. Pre-mixer RMSNorm or exact Qwen4ExpTextGatedResidual read-mix (batched!)
        if let Some(t0) = t_ple0 {
            prof().ple_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_hc0 = if prof().enabled { Some(Instant::now()) } else { None };
        let mut normed_batch = vec![0.0_f32; batch_tokens * d_emb];
        let mut hc_attn_inject: Option<Vec<Vec<f32>>> = None;

        if let Some(norm_name) = layer_spec.tensors.get("attn_norm") {
            let w = self.store.get_f32_vec(norm_name)?;
            for tok_i in 0..batch_tokens {
                let h_in = &hidden[tok_i * stream_w..tok_i * stream_w + d_emb];
                rms_norm_f32(
                    h_in,
                    &w,
                    hp.rms_eps,
                    &mut normed_batch[tok_i * d_emb..(tok_i + 1) * d_emb],
                );
            }
        } else if let (Some(hc_spec), Some(hc_norm_name), Some(down_name), Some(up_name)) = (
            hp.hyper_connection,
            layer_spec.tensors.get("hc_attn_norm"),
            layer_spec.tensors.get("hc_attn_down_inject"),
            layer_spec.tensors.get("hc_attn_up"),
        ) {
            hc_attn_inject = Some(self.run_hc_pre_mix(
                hidden,
                batch_tokens,
                stream_w,
                d_emb,
                hc_spec.count as usize,
                hc_spec.low_rank as usize,
                hp.rms_eps,
                hc_norm_name,
                down_name,
                up_name,
                &mut normed_batch,
            )?);
        } else {
            for tok_i in 0..batch_tokens {
                normed_batch[tok_i * d_emb..(tok_i + 1) * d_emb]
                    .copy_from_slice(&hidden[tok_i * stream_w..tok_i * stream_w + d_emb]);
            }
        }

        // 2. Attention or Gated DeltaNet SSM mixer (batched linear projections on RTX 5080!)
        if let Some(t0) = t_hc0 {
            prof().hc_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_mix0 = if prof().enabled { Some(Instant::now()) } else { None };
        let mut mixer_out_batch = vec![0.0_f32; batch_tokens * d_emb];
        match &layer_spec.mixer {
            LayerMixerKind::GqaAttention {
                gated_q, qk_norm, ..
            } => {
                let attn_idx = self.layer_to_attn_idx[layer_spec.layer_idx].unwrap_or(0);
                let n_heads = hp.head_count;
                let n_kv = hp.head_count_kv;
                let hd = hp.key_length;
                let q_dim = n_heads * hd;
                let kv_dim = n_kv * hd;

                let q_name = layer_spec.tensors.get("attn_q").ok_or("missing attn_q")?;
                let k_name = layer_spec.tensors.get("attn_k").ok_or("missing attn_k")?;
                let v_name = layer_spec.tensors.get("attn_v").ok_or("missing attn_v")?;
                let o_name = layer_spec
                    .tensors
                    .get("attn_output")
                    .ok_or("missing attn_output")?;

                let q_rows = if *gated_q { q_dim * 2 } else { q_dim };
                let mut q_full_batch = vec![0.0_f32; batch_tokens * q_rows];
                let mut k_batch = vec![0.0_f32; batch_tokens * kv_dim];
                let mut v_batch = vec![0.0_f32; batch_tokens * kv_dim];
                let ran_tri_gpu = if let Some(ref cu) = self.cuda {
                    cu.try_gpu_triple_gemm_batch(
                        &self.store,
                        q_name,
                        k_name,
                        v_name,
                        &normed_batch,
                        batch_tokens,
                        &mut q_full_batch,
                        &mut k_batch,
                        &mut v_batch,
                    )?
                } else {
                    false
                };
                if !ran_tri_gpu {
                    self.matvec_batch(q_name, batch_tokens, &normed_batch, &mut q_full_batch)?;
                    self.matvec_batch(k_name, batch_tokens, &normed_batch, &mut k_batch)?;
                    self.matvec_batch(v_name, batch_tokens, &normed_batch, &mut v_batch)?;
                }

                let qw_opt = if *qk_norm {
                    layer_spec
                        .tensors
                        .get("attn_q_norm")
                        .and_then(|n| self.store.get_f32_vec(n).ok())
                } else {
                    None
                };
                let kw_opt = if *qk_norm {
                    layer_spec
                        .tensors
                        .get("attn_k_norm")
                        .and_then(|n| self.store.get_f32_vec(n).ok())
                } else {
                    None
                };

                let rope_d = hp.rope_dim.min(hd);
                let scale = 1.0_f32 / (hd as f32).sqrt();
                let group_size = (n_heads / n_kv).max(1);
                let mut attn_concat_batch = vec![0.0_f32; batch_tokens * q_dim];

                let mut q_ready_batch = vec![0.0_f32; batch_tokens * q_dim];
                let mut gate_ready_batch = if *gated_q {
                    vec![0.0_f32; batch_tokens * q_dim]
                } else {
                    Vec::new()
                };
                for tok_i in 0..batch_tokens {
                    let q_full = &q_full_batch[tok_i * q_rows..(tok_i + 1) * q_rows];
                    let q_dst = &mut q_ready_batch[tok_i * q_dim..(tok_i + 1) * q_dim];
                    if *gated_q {
                        let g_dst = &mut gate_ready_batch[tok_i * q_dim..(tok_i + 1) * q_dim];
                        for h in 0..n_heads {
                            let src_base = h * (2 * hd);
                            let dst_base = h * hd;
                            q_dst[dst_base..dst_base + hd]
                                .copy_from_slice(&q_full[src_base..src_base + hd]);
                            g_dst[dst_base..dst_base + hd]
                                .copy_from_slice(&q_full[src_base + hd..src_base + 2 * hd]);
                        }
                    } else {
                        q_dst.copy_from_slice(q_full);
                    }
                }

                // Fast path: GPU-resident FP16 Paged FlashAttention-2 / Split-KV on RTX 5080!
                let qn_pair = qw_opt.as_ref().and_then(|w| {
                    layer_spec
                        .tensors
                        .get("attn_q_norm")
                        .map(|n| (n.as_str(), w.as_slice()))
                });
                let kn_pair = kw_opt.as_ref().and_then(|w| {
                    layer_spec
                        .tensors
                        .get("attn_k_norm")
                        .map(|n| (n.as_str(), w.as_slice()))
                });
                let ran_gpu_attn = if let Some(ref cu) = self.cuda {
                    cu.try_gpu_gqa_attention(
                        seq_id,
                        attn_idx,
                        start_pos,
                        batch_tokens,
                        &q_ready_batch,
                        &k_batch,
                        &v_batch,
                        qn_pair,
                        kn_pair,
                        n_heads,
                        n_kv,
                        hd,
                        rope_d,
                        hp.rms_eps,
                        hp.rope_freq_base,
                        &mut attn_concat_batch,
                    )?
                } else {
                    false
                };

                if ran_gpu_attn {
                    if *gated_q {
                        if batch_tokens >= 8 {
                            let ac_addr = attn_concat_batch.as_mut_ptr() as usize;
                            let gr_ref = &gate_ready_batch;
                            self.pool.parallel_for(batch_tokens, |lo, hi| {
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (ac_addr as *mut f32).add(lo * q_dim),
                                        (hi - lo) * q_dim,
                                    )
                                };
                                mul_sigmoid_inplace_fast(dst, &gr_ref[lo * q_dim..hi * q_dim]);
                            });
                        } else {
                            mul_sigmoid_inplace_fast(&mut attn_concat_batch, &gate_ready_batch);
                        }
                    }
                } else {
                    let mut norm_tmp = vec![0.0_f32; hd];
                    let mut kv_guard = self.kv_pool.lock().unwrap_or_else(|e| e.into_inner());
                    for tok_i in 0..batch_tokens {
                        let pos = start_pos + tok_i;
                        let q_vec = &mut q_ready_batch[tok_i * q_dim..(tok_i + 1) * q_dim];
                        let k_vec = &mut k_batch[tok_i * kv_dim..(tok_i + 1) * kv_dim];
                        let v_vec = &v_batch[tok_i * kv_dim..(tok_i + 1) * kv_dim];

                        if let Some(ref qw) = qw_opt {
                            for h in 0..n_heads {
                                rms_norm_f32(
                                    &q_vec[h * hd..(h + 1) * hd],
                                    qw,
                                    hp.rms_eps,
                                    &mut norm_tmp,
                                );
                                q_vec[h * hd..(h + 1) * hd].copy_from_slice(&norm_tmp);
                            }
                        }
                        if let Some(ref kw) = kw_opt {
                            for h in 0..n_kv {
                                rms_norm_f32(
                                    &k_vec[h * hd..(h + 1) * hd],
                                    kw,
                                    hp.rms_eps,
                                    &mut norm_tmp,
                                );
                                k_vec[h * hd..(h + 1) * hd].copy_from_slice(&norm_tmp);
                            }
                        }

                        apply_rope_neox_f32(q_vec, n_heads, hd, rope_d, pos, hp.rope_freq_base);
                        apply_rope_neox_f32(k_vec, n_kv, hd, rope_d, pos, hp.rope_freq_base);

                        kv_guard
                            .write_token_kv(sid, attn_idx, pos, k_vec, v_vec, StreamHandle::DEFAULT)
                            .map_err(|e| format!("write_token_kv: {e}"))?;
                    }

                    let total_kv = start_pos + batch_tokens;
                    let mut past_kv = Vec::with_capacity(total_kv);
                    for p in 0..total_kv {
                        let pair = kv_guard
                            .read_token_kv(sid, attn_idx, p)
                            .map_err(|e| format!("read_token_kv@{p}: {e}"))?;
                        past_kv.push(pair);
                    }
                    drop(kv_guard);

                    for tok_i in 0..batch_tokens {
                        let pos = start_pos + tok_i;
                        let q_tok = &q_ready_batch[tok_i * q_dim..(tok_i + 1) * q_dim];
                        let attn_concat = &mut attn_concat_batch[tok_i * q_dim..(tok_i + 1) * q_dim];
                        for h in 0..n_heads {
                            let kv_h = h / group_size;
                            let qh = &q_tok[h * hd..(h + 1) * hd];
                            let mut scores = Vec::with_capacity(pos + 1);
                            for (pk, _) in past_kv.iter().take(pos + 1) {
                                let kh = &pk[kv_h * hd..(kv_h + 1) * hd];
                                let dot: f64 = qh
                                    .iter()
                                    .zip(kh.iter())
                                    .map(|(&a, &b)| (a as f64) * (b as f64))
                                    .sum();
                                scores.push((dot as f32) * scale);
                            }
                            softmax_inplace_f32(&mut scores);
                            let out_h = &mut attn_concat[h * hd..(h + 1) * hd];
                            for (d_i, out_slot) in out_h.iter_mut().enumerate().take(hd) {
                                let mut acc = 0.0_f64;
                                for (p, &w) in scores.iter().enumerate() {
                                    acc += (w as f64) * (past_kv[p].1[kv_h * hd + d_i] as f64);
                                }
                                *out_slot = acc as f32;
                            }
                        }
                        if *gated_q {
                            let gate = &gate_ready_batch[tok_i * q_dim..(tok_i + 1) * q_dim];
                            for (val, &g) in attn_concat.iter_mut().zip(gate.iter()) {
                                *val *= sigmoid_f32(g);
                            }
                        }
                    }
                }
                self.matvec_batch(o_name, batch_tokens, &attn_concat_batch, &mut mixer_out_batch)?;
            }
            LayerMixerKind::GatedDeltaNetSsm {
                inner_size,
                state_size,
                group_count,
                ..
            } => {
                let ssm_idx = self.layer_to_ssm_idx[layer_spec.layer_idx].unwrap_or(0);
                let qkv_gate_name = layer_spec
                    .tensors
                    .get("attn_qkv_gate")
                    .ok_or("missing attn_qkv_gate")?;
                let ba_name = layer_spec
                    .tensors
                    .get("ssm_beta_alpha")
                    .ok_or("missing ssm_beta_alpha")?;
                let ssm_a = self
                    .store
                    .get_f32_vec(layer_spec.tensors.get("ssm_a").ok_or("missing ssm_a")?)?;
                let dt_bias = self.store.get_f32_vec(
                    layer_spec
                        .tensors
                        .get("ssm_dt_bias")
                        .ok_or("missing ssm_dt_bias")?,
                )?;
                let ssm_norm = self.store.get_f32_vec(
                    layer_spec
                        .tensors
                        .get("ssm_norm")
                        .ok_or("missing ssm_norm")?,
                )?;
                let ssm_out_name = layer_spec.tensors.get("ssm_out").ok_or("missing ssm_out")?;
                let conv_w_opt = layer_spec
                    .tensors
                    .get("ssm_conv1d")
                    .and_then(|n| self.store.get_f32_vec(n).ok());

                let qkv_dim = *inner_size * 2;
                let qkv_gate_stride = qkv_dim + *inner_size;
                let ba_stride = ssm_a.len() * 2;
                let mut ssm_y_batch = vec![0.0_f32; batch_tokens * *inner_size];
                let k_sz = hp.ssm_conv_kernel.clamp(1, 4);
                let d_k = *state_size;
                let n_qk_groups = (*group_count).max(1);
                let n_v_heads = ssm_a.len().max(n_qk_groups);
                let q_len = n_qk_groups * d_k;
                let v_len = n_v_heads * d_k;

                // T == 1 ultra-fast ZERO-QKV-D2H GPU-resident DeltaNet decode (fuses qkv_gate +
                // ba + conv1d_silu -> recurrent_decode + per-head rmsnorm_f32 in VRAM!).
                let mut ran_t1_fused = false;
                if batch_tokens == 1 {
                    if let Some(ref cu) = self.cuda {
                        let mut gate_t1 = vec![0.0_f32; v_len];
                        if cu.try_gpu_deltanet_t1_fused(
                            &self.store,
                            seq_id,
                            ssm_idx,
                            qkv_gate_name,
                            ba_name,
                            &normed_batch,
                            &ssm_a,
                            &dt_bias,
                            &ssm_norm,
                            conv_w_opt.as_deref().map(|v| v.as_slice()),
                            k_sz,
                            n_qk_groups,
                            n_v_heads,
                            d_k,
                            hp.rms_eps,
                            &mut ssm_y_batch,
                            &mut gate_t1,
                        )? {
                            mul_sigmoid_inplace_fast(&mut ssm_y_batch, &gate_t1);
                            ran_t1_fused = true;
                        }
                    }
                }

                if !ran_t1_fused {
                let mut qkv_gate_batch = vec![0.0_f32; batch_tokens * qkv_gate_stride];
                let mut ba_batch = vec![0.0_f32; batch_tokens * ba_stride];
                let ran_dual_gpu = if let Some(ref cu) = self.cuda {
                    cu.try_gpu_dual_gemm_batch(
                        &self.store,
                        qkv_gate_name,
                        ba_name,
                        &normed_batch,
                        batch_tokens,
                        &mut qkv_gate_batch,
                        &mut ba_batch,
                    )?
                } else {
                    false
                };
                if !ran_dual_gpu {
                    self.matvec_batch(
                        qkv_gate_name,
                        batch_tokens,
                        &normed_batch,
                        &mut qkv_gate_batch,
                    )?;
                    self.matvec_batch(ba_name, batch_tokens, &normed_batch, &mut ba_batch)?;
                }

                // Fast path: ZERO-D2H GPU-resident 30L Gated DeltaNet SSM (channel-sliced conv1d + WY/recurrent)!
                let ran_gpu_ssm = if let Some(ref cu) = self.cuda {
                    let mut q_only = vec![0.0_f32; batch_tokens * q_len];
                    let mut k_only = vec![0.0_f32; batch_tokens * q_len];
                    let mut v_only = vec![0.0_f32; batch_tokens * v_len];
                    let mut beta_v = vec![0.0_f32; batch_tokens * n_v_heads];
                    let mut decay_v = vec![0.0_f32; batch_tokens * n_v_heads];
                    let neg_a_arr: Vec<f32> = ssm_a
                        .iter()
                        .map(|&a| if a <= 0.0 { a } else { -a.exp() })
                        .collect();
                    if batch_tokens >= 16 {
                        let qa = q_only.as_mut_ptr() as usize;
                        let ka = k_only.as_mut_ptr() as usize;
                        let va = v_only.as_mut_ptr() as usize;
                        let bta = beta_v.as_mut_ptr() as usize;
                        let dca = decay_v.as_mut_ptr() as usize;
                        let qg_ref = &qkv_gate_batch;
                        let ba_ref = &ba_batch;
                        let na_ref = &neg_a_arr;
                        let dt_ref = dt_bias.as_slice();
                        let ssm_a_len = ssm_a.len();
                        self.pool.parallel_for(batch_tokens, |lo, hi| {
                            for tok_i in lo..hi {
                                let src = &qg_ref[tok_i * qkv_gate_stride..tok_i * qkv_gate_stride + qkv_dim];
                                unsafe {
                                    std::slice::from_raw_parts_mut((qa as *mut f32).add(tok_i * q_len), q_len)
                                        .copy_from_slice(&src[..q_len]);
                                    std::slice::from_raw_parts_mut((ka as *mut f32).add(tok_i * q_len), q_len)
                                        .copy_from_slice(&src[q_len..2 * q_len]);
                                    std::slice::from_raw_parts_mut((va as *mut f32).add(tok_i * v_len), v_len)
                                        .copy_from_slice(&src[2 * q_len..2 * q_len + v_len]);
                                    let b_dst = std::slice::from_raw_parts_mut((bta as *mut f32).add(tok_i * n_v_heads), n_v_heads);
                                    let d_dst = std::slice::from_raw_parts_mut((dca as *mut f32).add(tok_i * n_v_heads), n_v_heads);
                                    let ba = &ba_ref[tok_i * ba_stride..(tok_i + 1) * ba_stride];
                                    for h in 0..n_v_heads {
                                        let a_idx = h % ssm_a_len;
                                        b_dst[h] = sigmoid_f32(ba[a_idx]);
                                        d_dst[h] = na_ref[a_idx] * softplus_f32(ba[ssm_a_len + a_idx] + dt_ref[a_idx]);
                                    }
                                }
                            }
                        });
                    } else {
                        for tok_i in 0..batch_tokens {
                            let src = &qkv_gate_batch[tok_i * qkv_gate_stride..tok_i * qkv_gate_stride + qkv_dim];
                            q_only[tok_i * q_len..(tok_i + 1) * q_len].copy_from_slice(&src[..q_len]);
                            k_only[tok_i * q_len..(tok_i + 1) * q_len].copy_from_slice(&src[q_len..2 * q_len]);
                            v_only[tok_i * v_len..(tok_i + 1) * v_len].copy_from_slice(&src[2 * q_len..2 * q_len + v_len]);
                            let ba = &ba_batch[tok_i * ba_stride..(tok_i + 1) * ba_stride];
                            for h in 0..n_v_heads {
                                let a_idx = h % ssm_a.len();
                                beta_v[tok_i * n_v_heads + h] = sigmoid_f32(ba[a_idx]);
                                decay_v[tok_i * n_v_heads + h] =
                                    neg_a_arr[a_idx] * softplus_f32(ba[ssm_a.len() + a_idx] + dt_bias[a_idx]);
                            }
                        }
                    }
                    let ok = cu.try_gpu_deltanet(
                        seq_id,
                        ssm_idx,
                        batch_tokens,
                        &q_only,
                        &k_only,
                        &v_only,
                        &beta_v,
                        &decay_v,
                        conv_w_opt.as_deref().map(|v| v.as_slice()),
                        k_sz,
                        n_qk_groups,
                        n_v_heads,
                        d_k,
                        hp.rms_eps,
                        &mut ssm_y_batch,
                    )?;
                    if ok {
                        // Exact Qwen4-Exp `build_norm_gated`: RMSNorm(y_h, ssm_norm) * sigmoid(z_h),
                        // parallelized across Zen 5 AVX-512 cores for prefill!
                        let inner = *inner_size;
                        if batch_tokens >= 8 {
                            let sy_addr = ssm_y_batch.as_mut_ptr() as usize;
                            let qg_ref = &qkv_gate_batch;
                            let sn_ref = ssm_norm.as_slice();
                            let eps = hp.rms_eps;
                            self.pool.parallel_for(batch_tokens, |lo, hi| {
                                let mut normed_h = vec![0.0_f32; d_k];
                                for tok_i in lo..hi {
                                    let g_part = &qg_ref[tok_i * qkv_gate_stride + qkv_dim..tok_i * qkv_gate_stride + qkv_dim + inner];
                                    let ssm_y = unsafe {
                                        std::slice::from_raw_parts_mut((sy_addr as *mut f32).add(tok_i * inner), inner)
                                    };
                                    for h in 0..n_v_heads {
                                        let off = h * d_k;
                                        if off + d_k <= inner {
                                            rms_norm_f32(&ssm_y[off..off + d_k], sn_ref, eps, &mut normed_h);
                                            ssm_y[off..off + d_k].copy_from_slice(&normed_h);
                                        }
                                    }
                                    mul_sigmoid_inplace_fast(ssm_y, g_part);
                                }
                            });
                        } else {
                            let mut normed_h = vec![0.0_f32; d_k];
                            for tok_i in 0..batch_tokens {
                                let g_part = &qkv_gate_batch
                                    [tok_i * qkv_gate_stride + qkv_dim..tok_i * qkv_gate_stride + qkv_dim + inner];
                                let ssm_y = &mut ssm_y_batch[tok_i * inner..(tok_i + 1) * inner];
                                for h in 0..n_v_heads {
                                    let off = h * d_k;
                                    if off + d_k <= ssm_y.len() {
                                        rms_norm_f32(&ssm_y[off..off + d_k], &ssm_norm, hp.rms_eps, &mut normed_h);
                                        ssm_y[off..off + d_k].copy_from_slice(&normed_h);
                                    }
                                }
                                mul_sigmoid_inplace_fast(ssm_y, g_part);
                            }
                        }
                    }
                    ok
                } else {
                    false
                };

                if !ran_gpu_ssm {
                    if let Some(ring_mtx) = &self.ssm_ring {
                        let mut ring = ring_mtx.lock().unwrap_or_else(|e| e.into_inner());
                        let slot = ring
                            .active_slot(sid)
                            .map_err(|e| format!("ssm active_slot: {e}"))?;
                        let (state_bytes, conv_bytes) = ring
                            .read_layer_bytes(slot, ssm_idx)
                            .map_err(|e| format!("ssm read_layer_bytes: {e}"))?;
                        let mut state_f32: Vec<f32> = state_bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect();
                        let mut conv_f32: Vec<f32> = conv_bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| f32::from_le_bytes(*c))
                            .collect();

                        let km1 = k_sz - 1;
                        let q_len = n_qk_groups * d_k;
                        let mut y_h = vec![0.0_f32; d_k];

                        for tok_i in 0..batch_tokens {
                            let qkv_gate = &mut qkv_gate_batch
                                [tok_i * qkv_gate_stride..(tok_i + 1) * qkv_gate_stride];
                            let ba = &ba_batch[tok_i * ba_stride..(tok_i + 1) * ba_stride];
                            let ssm_y =
                                &mut ssm_y_batch[tok_i * *inner_size..(tok_i + 1) * *inner_size];

                            // Apply exact 4-tap causal depthwise conv1d + SiLU on Q+K+V (`qkv_dim`).
                            if let Some(ref conv_w) = conv_w_opt {
                                if conv_w.len() >= qkv_dim * k_sz && conv_f32.len() >= qkv_dim * k_sz {
                                    for (c, qkv_slot) in
                                        qkv_gate.iter_mut().enumerate().take(qkv_dim)
                                    {
                                        let cur = *qkv_slot;
                                        let w_base = c * k_sz;
                                        let h_base = c * k_sz;
                                        let mut acc = 0.0_f32;
                                        for k in 0..km1 {
                                            acc += conv_f32[h_base + k] * conv_w[w_base + k];
                                        }
                                        acc += cur * conv_w[w_base + km1];
                                        *qkv_slot = silu_f32(acc);
                                        for k in 0..km1.saturating_sub(1) {
                                            conv_f32[h_base + k] = conv_f32[h_base + k + 1];
                                        }
                                        if km1 > 0 {
                                            conv_f32[h_base + km1 - 1] = cur;
                                        }
                                    }
                                }
                            }

                            let q_part = &qkv_gate[..q_len];
                            let k_part = &qkv_gate[q_len..2 * q_len];
                            let v_part = &qkv_gate[2 * q_len..2 * q_len + *inner_size];
                            let g_part = &qkv_gate[qkv_dim..qkv_dim + *inner_size];

                            for h in 0..n_v_heads {
                                // Upstream `ggml_compute_forward_gated_delta_net`: iq1 = iv1 % neq1!
                                let qk_h = h % n_qk_groups;
                                let qk_off = qk_h * d_k;
                                let v_off = h * d_k;
                                let st_off = h * d_k * d_k;
                                let a_idx = h % ssm_a.len();
                                if v_off + d_k <= v_part.len()
                                    && v_off + d_k <= g_part.len()
                                    && qk_off + d_k <= q_part.len()
                                    && st_off + d_k * d_k <= state_f32.len()
                                {
                                    // Exact ssm_beta_alpha layout: [beta(0..32), alpha(32..64)]!
                                    let beta_raw = ba[a_idx];
                                    let alpha_raw = ba[ssm_a.len() + a_idx];
                                    qwen4exp::deltanet_recurrent_step_head_f32(
                                        &mut state_f32[st_off..st_off + d_k * d_k],
                                        &q_part[qk_off..qk_off + d_k],
                                        &k_part[qk_off..qk_off + d_k],
                                        &v_part[v_off..v_off + d_k],
                                        &g_part[v_off..v_off + d_k],
                                        &ssm_norm,
                                        alpha_raw,
                                        beta_raw,
                                        ssm_a[a_idx],
                                        dt_bias[a_idx],
                                        hp.rms_eps,
                                        &mut y_h,
                                    );
                                    if v_off + d_k <= ssm_y.len() {
                                        ssm_y[v_off..v_off + d_k].copy_from_slice(&y_h);
                                    }
                                }
                            }
                        }

                        let mut new_state_bytes = Vec::with_capacity(state_f32.len() * 4);
                        for v in &state_f32 {
                            new_state_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        let mut new_conv_bytes = Vec::with_capacity(conv_f32.len() * 4);
                        for v in &conv_f32 {
                            new_conv_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        ring.write_layer_bytes(
                            sid,
                            ssm_idx,
                            &new_state_bytes,
                            &new_conv_bytes,
                            StreamHandle::DEFAULT,
                        )
                        .map_err(|e| format!("ssm write_layer_bytes: {e}"))?;
                    }
                }
                }
                self.matvec_batch(ssm_out_name, batch_tokens, &ssm_y_batch, &mut mixer_out_batch)?;
            }
            LayerMixerKind::MlaAttention {
                kv_lora_rank,
                q_lora_rank,
                ..
            } => {
                let attn_idx = self.layer_to_attn_idx[layer_spec.layer_idx].unwrap_or(0);
                let rope_d = hp.rope_dim.max(1);
                let kv_a_name = layer_spec
                    .tensors
                    .get("attn_kv_a_mqa")
                    .ok_or("missing attn_kv_a_mqa")?;
                let kv_a_stride = kv_lora_rank + rope_d;
                let mut kv_a_batch = vec![0.0_f32; batch_tokens * kv_a_stride];
                self.matvec_batch(kv_a_name, batch_tokens, &normed_batch, &mut kv_a_batch)?;

                for tok_i in 0..batch_tokens {
                    let pos = start_pos + tok_i;
                    let normed = &normed_batch[tok_i * d_emb..(tok_i + 1) * d_emb];
                    let kv_a = &kv_a_batch[tok_i * kv_a_stride..(tok_i + 1) * kv_a_stride];
                    let mixer_out = &mut mixer_out_batch[tok_i * d_emb..(tok_i + 1) * d_emb];

                    let mut c_kv = kv_a[..*kv_lora_rank].to_vec();
                    let mut k_r = kv_a[*kv_lora_rank..kv_lora_rank + rope_d].to_vec();
                    if let Some(kv_norm_name) = layer_spec.tensors.get("attn_kv_a_norm") {
                        if let Ok(kw) = self.store.get_f32_vec(kv_norm_name) {
                            let mut tmp = vec![0.0_f32; *kv_lora_rank];
                            rms_norm_f32(&c_kv, &kw, hp.rms_eps, &mut tmp);
                            c_kv = tmp;
                        }
                    }
                    apply_rope_neox_f32(&mut k_r, 1, rope_d, rope_d, pos, hp.rope_freq_base);

                    if let Some(mla_mtx) = &self.mla_cache {
                        let mut mla = mla_mtx.lock().unwrap_or_else(|e| e.into_inner());
                        mla.write_token_latent(
                            sid,
                            attn_idx,
                            pos,
                            &c_kv,
                            &k_r,
                            None,
                            StreamHandle::DEFAULT,
                        )
                        .map_err(|e| format!("mla write_token_latent: {e}"))?;

                        let q_latent = if *q_lora_rank > 0 {
                            if let Some(qa_name) = layer_spec.tensors.get("attn_q_a") {
                                let mut qa = vec![0.0_f32; *q_lora_rank];
                                self.matvec(qa_name, normed, &mut qa)?;
                                if let Some(qn) = layer_spec.tensors.get("attn_q_a_norm") {
                                    if let Ok(qw) = self.store.get_f32_vec(qn) {
                                        let mut tmp = vec![0.0_f32; *q_lora_rank];
                                        rms_norm_f32(&qa, &qw, hp.rms_eps, &mut tmp);
                                        qa = tmp;
                                    }
                                }
                                qa
                            } else {
                                normed.to_vec()
                            }
                        } else {
                            normed.to_vec()
                        };

                        let scale = 1.0_f32 / ((*kv_lora_rank + rope_d) as f32).sqrt();
                        let mut scores = Vec::with_capacity(pos + 1);
                        let mut latents = Vec::with_capacity(pos + 1);
                        for p in 0..=pos {
                            let (pc, pkr) = mla
                                .read_token_latent(sid, attn_idx, p)
                                .map_err(|e| format!("mla read_token_latent@{p}: {e}"))?;
                            let cmp_len = q_latent.len().min(pc.len());
                            let mut dot: f64 = q_latent[..cmp_len]
                                .iter()
                                .zip(pc[..cmp_len].iter())
                                .map(|(&a, &b)| (a as f64) * (b as f64))
                                .sum();
                            for (a, b) in k_r.iter().zip(pkr.iter()) {
                                dot += (*a as f64) * (*b as f64);
                            }
                            scores.push((dot as f32) * scale);
                            latents.push(pc);
                        }
                        softmax_inplace_f32(&mut scores);
                        let mut ctx_latent = vec![0.0_f32; *kv_lora_rank];
                        for (p, &w) in scores.iter().enumerate() {
                            for (dst, &val) in ctx_latent.iter_mut().zip(latents[p].iter()) {
                                *dst += w * val;
                            }
                        }
                        for (i, dst) in mixer_out.iter_mut().enumerate() {
                            *dst = ctx_latent[i % ctx_latent.len()];
                        }
                    }
                }
            }
        }

        // Post-mixer residual write-back across Hyper-Connection streams (or single residual stream).
        if let Some(t0) = t_mix0 {
            prof().mixer_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_hc2 = if prof().enabled { Some(Instant::now()) } else { None };
        if let Some(ref injects) = hc_attn_inject {
            self.apply_hc_post_residual(hidden, &mixer_out_batch, injects, batch_tokens, stream_w, d_emb);
        } else {
            for tok_i in 0..batch_tokens {
                let h_full = &mut hidden[tok_i * stream_w..tok_i * stream_w + d_emb];
                let m_out = &mixer_out_batch[tok_i * d_emb..(tok_i + 1) * d_emb];
                for d in 0..d_emb {
                    h_full[d] += m_out[d];
                }
            }
        }

        // 3. Pre-FFN RMSNorm or exact Qwen4ExpTextGatedResidual read-mix (batched!)
        let mut hc_ffn_inject: Option<Vec<Vec<f32>>> = None;
        if let Some(ffn_norm_name) = layer_spec.tensors.get("ffn_norm") {
            let w = self.store.get_f32_vec(ffn_norm_name)?;
            for tok_i in 0..batch_tokens {
                let h_in = &hidden[tok_i * stream_w..tok_i * stream_w + d_emb];
                rms_norm_f32(
                    h_in,
                    &w,
                    hp.rms_eps,
                    &mut normed_batch[tok_i * d_emb..(tok_i + 1) * d_emb],
                );
            }
        } else if let (Some(hc_spec), Some(hc_norm_name), Some(down_name), Some(up_name)) = (
            hp.hyper_connection,
            layer_spec.tensors.get("hc_ffn_norm"),
            layer_spec.tensors.get("hc_ffn_down_inject"),
            layer_spec.tensors.get("hc_ffn_up"),
        ) {
            hc_ffn_inject = Some(self.run_hc_pre_mix(
                hidden,
                batch_tokens,
                stream_w,
                d_emb,
                hc_spec.count as usize,
                hc_spec.low_rank as usize,
                hp.rms_eps,
                hc_norm_name,
                down_name,
                up_name,
                &mut normed_batch,
            )?);
        } else {
            for tok_i in 0..batch_tokens {
                normed_batch[tok_i * d_emb..(tok_i + 1) * d_emb]
                    .copy_from_slice(&hidden[tok_i * stream_w..tok_i * stream_w + d_emb]);
            }
        }

        // 4. FFN / MoE sublayer (batched GPU linear ops + U_eff(m) coalesced canonical MoE!)
        if let Some(t0) = t_hc2 {
            prof().hc_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let mut ffn_out_batch = vec![0.0_f32; batch_tokens * d_emb];
        match &layer_spec.ffn {
            LayerFfnKind::DenseSwiGlu { ffn_dim } => {
                let g_name = layer_spec.tensors.get("ffn_gate").ok_or("missing ffn_gate")?;
                let u_name = layer_spec.tensors.get("ffn_up").ok_or("missing ffn_up")?;
                let d_name = layer_spec.tensors.get("ffn_down").ok_or("missing ffn_down")?;
                let mut g = vec![0.0_f32; batch_tokens * *ffn_dim];
                let mut u = vec![0.0_f32; batch_tokens * *ffn_dim];
                self.matvec_batch(g_name, batch_tokens, &normed_batch, &mut g)?;
                self.matvec_batch(u_name, batch_tokens, &normed_batch, &mut u)?;
                for i in 0..g.len() {
                    g[i] = silu_f32(g[i]) * u[i];
                }
                self.matvec_batch(d_name, batch_tokens, &g, &mut ffn_out_batch)?;
            }
            LayerFfnKind::RoutedMoe {
                n_experts,
                top_k,
                expert_dim,
                shared_dim,
                shared_sigmoid_gate,
                norm_topk_prob,
            } => {
                let router_name = layer_spec
                    .tensors
                    .get("ffn_gate_inp")
                    .ok_or("missing ffn_gate_inp")?;
                let g_exps = layer_spec
                    .tensors
                    .get("ffn_gate_exps")
                    .ok_or("missing ffn_gate_exps")?;
                let u_exps = layer_spec
                    .tensors
                    .get("ffn_up_exps")
                    .ok_or("missing ffn_up_exps")?;
                let d_exps = layer_spec
                    .tensors
                    .get("ffn_down_exps")
                    .ok_or("missing ffn_down_exps")?;

                let vram_cutoff =
                    ((*n_experts as f32) * vram_cache_fraction.clamp(0.0, 1.0)).round() as usize;

                let mut fused_sh_out: Option<Vec<f32>> = None;
                let mut ran_mailbox_decode = false;

                // GPU-RESIDENT ZERO-SYNC `CudaMailbox` DECODE FAST PATH (`1 <= batch_tokens <= 8`):
                // Runs `router + shexp + moe_router_mailbox + moe_grouped_forward + mailbox_wait_ack
                // + mailbox_epilogue_merge` in ONE continuous GPU pipeline + dynamic LFU-CRF promotion!
                if batch_tokens <= 8 {
                    if let Some(ref cu) = self.cuda {
                        let t_mb0 = if prof().enabled { Some(Instant::now()) } else { None };
                        let shexp_spec = if *shared_dim > 0 {
                            match (
                                layer_spec.tensors.get("ffn_gate_shexp"),
                                layer_spec.tensors.get("ffn_up_shexp"),
                                layer_spec.tensors.get("ffn_down_shexp"),
                            ) {
                                (Some(gs), Some(us), Some(ds)) => {
                                    Some((gs.as_str(), us.as_str(), ds.as_str(), *shared_dim))
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let mut sh_buf = if shexp_spec.is_some() {
                            vec![0.0_f32; batch_tokens * d_emb]
                        } else {
                            Vec::new()
                        };
                        let ok = cu.try_gpu_fused_moe_mailbox_step(
                            &self.store,
                            &self.pool,
                            layer_spec.layer_idx,
                            router_name,
                            *n_experts,
                            *top_k,
                            *norm_topk_prob,
                            g_exps,
                            u_exps,
                            d_exps,
                            *expert_dim,
                            shexp_spec,
                            &normed_batch,
                            batch_tokens,
                            d_emb,
                            vram_cutoff,
                            telemetry,
                            &mut ffn_out_batch,
                            if shexp_spec.is_some() {
                                Some(&mut sh_buf)
                            } else {
                                None
                            },
                        )?;
                        if ok {
                            if let Some(t0) = t_mb0 {
                                prof().moe_gpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                            if shexp_spec.is_some() {
                                fused_sh_out = Some(sh_buf);
                            }
                            ran_mailbox_decode = true;
                        }
                    }
                }

                if !ran_mailbox_decode {
                let t_rtr0 = if prof().enabled { Some(Instant::now()) } else { None };
                let mut r_logits_batch = vec![0.0_f32; batch_tokens * *n_experts];
                // Fused GPU Router + Shared Expert (1 H2D + 5 back-to-back kernels + 1 sync!)
                if *shared_dim > 0 {
                    if let (Some(ref cu), Some(gs), Some(us), Some(ds)) = (
                        &self.cuda,
                        layer_spec.tensors.get("ffn_gate_shexp"),
                        layer_spec.tensors.get("ffn_up_shexp"),
                        layer_spec.tensors.get("ffn_down_shexp"),
                    ) {
                        let mut sh_buf = vec![0.0_f32; batch_tokens * d_emb];
                        if cu.try_gpu_router_and_shexp(
                            &self.store,
                            router_name,
                            *n_experts,
                            gs,
                            us,
                            ds,
                            *shared_dim,
                            &normed_batch,
                            batch_tokens,
                            d_emb,
                            &mut r_logits_batch,
                            &mut sh_buf,
                        )? {
                            fused_sh_out = Some(sh_buf);
                        }
                    }
                }
                if fused_sh_out.is_none() {
                    self.matvec_batch(router_name, batch_tokens, &normed_batch, &mut r_logits_batch)?;
                }
                if let Some(t0) = t_rtr0 {
                    prof().router_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                // Canonical top-k routing per token.
                let mut token_routes: Vec<Vec<(u16, f32)>> = Vec::with_capacity(batch_tokens);
                for tok_i in 0..batch_tokens {
                    let chosen = topk_router_canonical_f32(
                        &r_logits_batch[tok_i * *n_experts..(tok_i + 1) * *n_experts],
                        *top_k,
                        *norm_topk_prob,
                    );
                    token_routes.push(
                        chosen
                            .into_iter()
                            .map(|(eid, w)| (eid as u16, w))
                            .collect(),
                    );
                }

                if batch_tokens >= 16 {
                    // 1-Sweep Layer-Pipelined MoE Prefill: group ALL `batch_tokens` by ascending
                    // `expert_id` so EVERY expert weight matrix is read EXACTLY ONCE per layer!
                    // VRAM-resident experts run on RTX 5080 Tensor Cores CONCURRENTLY with DDR5
                    // experts running across all Zen 5 AVX-512 cores (hot in 96 MiB 3D V-Cache!).
                    let mut expert_routes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); *n_experts];
                    for (tok_i, routes) in token_routes.iter().enumerate() {
                        for &(eid_u16, rw) in routes {
                            let eid = eid_u16 as usize;
                            if eid < vram_cutoff {
                                telemetry.moe_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                            } else {
                                telemetry.moe_cache_misses_total.fetch_add(1, Ordering::Relaxed);
                            }
                            expert_routes[eid].push((tok_i, rw));
                        }
                    }
                    let active_eids: Vec<usize> = (0..*n_experts)
                        .filter(|&e| !expert_routes[e].is_empty())
                        .collect();

                    let t_adm0 = if prof().enabled { Some(Instant::now()) } else { None };
                    let (gpu_experts, cpu_eids) = if let Some(ref cu) = self.cuda {
                        cu.partition_and_admit_vram_experts(
                            &self.store,
                            &self.pool,
                            layer_spec.layer_idx,
                            g_exps,
                            u_exps,
                            d_exps,
                            &active_eids,
                            &expert_routes,
                            vram_cutoff,
                        )?
                    } else {
                        (Vec::new(), active_eids)
                    };
                    if let Some(t0) = t_adm0 {
                        prof().moe_admit_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        prof().gpu_exp_calls.fetch_add(gpu_experts.len() as u64, Ordering::Relaxed);
                        prof().cpu_exp_calls.fetch_add(cpu_eids.len() as u64, Ordering::Relaxed);
                    }

                    // Parallel DDR5 expert load + OfloTile128 repack across all Zen 5 physical cores!
                    let t_cl0 = if prof().enabled { Some(Instant::now()) } else { None };
                    type LoadedCpuExpert = (
                        usize,
                        Arc<Vec<u8>>,
                        Arc<Vec<u8>>,
                        Arc<Vec<u8>>,
                        QuantFormat,
                        QuantFormat,
                        WeightLayout,
                    );
                    let mut cpu_loaded: Vec<LoadedCpuExpert> = Vec::with_capacity(cpu_eids.len());
                    if cpu_eids.len() >= 4 {
                        let cells: Vec<Mutex<Option<Result<LoadedCpuExpert, String>>>> =
                            (0..cpu_eids.len()).map(|_| Mutex::new(None)).collect();
                        let cells_ref = &cells;
                        let eids_ref = &cpu_eids;
                        let store_ref = &self.store;
                        self.pool.parallel_for(cpu_eids.len(), |lo, hi| {
                            for idx in lo..hi {
                                let eid = eids_ref[idx];
                                let res = (|| -> Result<LoadedCpuExpert, String> {
                                    let (gb, _, _, gq, gl) = store_ref.read_expert_slice(g_exps, eid)?;
                                    let (ub, _, _, _, _) = store_ref.read_expert_slice(u_exps, eid)?;
                                    let (db, _, _, dq, dl) = store_ref.read_expert_slice(d_exps, eid)?;
                                    let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                                    Ok((eid, gb, ub, db, gq, dq, layout))
                                })();
                                *cells_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                            }
                        });
                        for cell in cells {
                            if let Some(res) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
                                cpu_loaded.push(res?);
                            }
                        }
                    } else {
                        for eid in cpu_eids {
                            let (gb, _, _, gq, gl) = self.store.read_expert_slice(g_exps, eid)?;
                            let (ub, _, _, _, _) = self.store.read_expert_slice(u_exps, eid)?;
                            let (db, _, _, dq, dl) = self.store.read_expert_slice(d_exps, eid)?;
                            let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                            cpu_loaded.push((eid, gb, ub, db, gq, dq, layout));
                        }
                    }
                    if let Some(t0) = t_cl0 {
                        prof().moe_cpu_load_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }

                    let mut gpu_accum = vec![0.0_f32; batch_tokens * d_emb];
                    let num_cpu = cpu_loaded.len();
                    let n_workers = self.pool.num_threads().max(1).min(num_cpu.max(1));
                    let mut worker_accums: Vec<Vec<f32>> =
                        vec![vec![0.0_f32; batch_tokens * d_emb]; n_workers];

                    let use_bf16_mma = batch_tokens >= 64;
                    let exp_dim = *expert_dim;
                    let mut gpu_err: Option<String> = None;

                    std::thread::scope(|s| {
                        let gpu_handle = if !gpu_experts.is_empty() {
                            self.cuda.as_ref().map(|cu| {
                                let norm_ref = &normed_batch;
                                let routes_ref = &expert_routes;
                                let gpu_exp_ref = &gpu_experts;
                                let gpu_acc_ref = &mut gpu_accum;
                                s.spawn(move || {
                                    let tg0 = if prof().enabled { Some(Instant::now()) } else { None };
                                    let res = cu.run_gpu_moe_prefill_batch(
                                        norm_ref,
                                        batch_tokens,
                                        d_emb,
                                        exp_dim,
                                        gpu_exp_ref,
                                        routes_ref,
                                        use_bf16_mma,
                                        gpu_acc_ref,
                                    );
                                    if let Some(t0) = tg0 {
                                        prof().moe_gpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                    }
                                    res
                                })
                            })
                        } else {
                            None
                        };

                        // L2-resident matrix-first + LPT work-stealing cold CPU MoE prefill across
                        // all 8 Zen 5 physical cores (each 450 KB matrix stays locked in 1 MB L2
                        // across all `m_e` routed tokens for that expert!).
                        if num_cpu > 0 {
                            let tc0 = if prof().enabled { Some(Instant::now()) } else { None };
                            let norm_ref = &normed_batch;
                            let routes_ref = &expert_routes;
                            // Sort cold experts by descending token count (LPT load balancing!).
                            let mut lpt_order: Vec<usize> = (0..num_cpu).collect();
                            lpt_order.sort_unstable_by(|&a, &b| {
                                routes_ref[cpu_loaded[b].0]
                                    .len()
                                    .cmp(&routes_ref[cpu_loaded[a].0].len())
                            });
                            let lpt_ref = &lpt_order;
                            let loaded_ref = &cpu_loaded;
                            let next_job = AtomicUsize::new(0);
                            let next_job_ref = &next_job;
                            let w_ptrs: Vec<usize> = worker_accums
                                .iter_mut()
                                .map(|v| v.as_mut_ptr() as usize)
                                .collect();
                            let w_ptrs_ref = &w_ptrs;
                            let out_len = batch_tokens * d_emb;
                            self.pool.parallel_for(n_workers, |w_lo, w_hi| {
                                let mut g_mat: Vec<f32> = Vec::new();
                                let mut u_buf = vec![0.0_f32; exp_dim];
                                let mut e_out = vec![0.0_f32; d_emb];
                                for &w_ptr in w_ptrs_ref.iter().take(w_hi).skip(w_lo) {
                                    let acc_slice = unsafe {
                                        std::slice::from_raw_parts_mut(w_ptr as *mut f32, out_len)
                                    };
                                    loop {
                                        let job = next_job_ref.fetch_add(1, Ordering::Relaxed);
                                        if job >= num_cpu {
                                            break;
                                        }
                                        let (eid, gb, ub, db, gq, dq, layout) =
                                            &loaded_ref[lpt_ref[job]];
                                        let routes = &routes_ref[*eid];
                                        let m_e = routes.len();
                                        if m_e == 0 {
                                            continue;
                                        }
                                        // 1. Gate sweep (450 KB `gb` stays 100% resident in 1 MB L2!)
                                        g_mat.resize(m_e * exp_dim, 0.0);
                                        for (li, &(tok_i, _)) in routes.iter().enumerate() {
                                            let xt = &norm_ref[tok_i * d_emb..(tok_i + 1) * d_emb];
                                            gemv_matrix(
                                                None,
                                                gb,
                                                xt,
                                                &mut g_mat[li * exp_dim..(li + 1) * exp_dim],
                                                exp_dim,
                                                d_emb,
                                                *gq,
                                                *layout,
                                            );
                                        }
                                        // 2. Up sweep (450 KB `ub` stays 100% resident in 1 MB L2!) + SwiGLU
                                        for (li, &(tok_i, _)) in routes.iter().enumerate() {
                                            let xt = &norm_ref[tok_i * d_emb..(tok_i + 1) * d_emb];
                                            gemv_matrix(
                                                None,
                                                ub,
                                                xt,
                                                &mut u_buf,
                                                exp_dim,
                                                d_emb,
                                                *gq,
                                                *layout,
                                            );
                                            let g_row = &mut g_mat[li * exp_dim..(li + 1) * exp_dim];
                                            for i in 0..exp_dim {
                                                g_row[i] = silu_f32(g_row[i]) * u_buf[i];
                                            }
                                        }
                                        // 3. Down sweep (512 KB `db` stays 100% resident in 1 MB L2!)
                                        for (li, &(tok_i, rw)) in routes.iter().enumerate() {
                                            let g_row = &g_mat[li * exp_dim..(li + 1) * exp_dim];
                                            gemv_matrix(
                                                None,
                                                db,
                                                g_row,
                                                &mut e_out,
                                                d_emb,
                                                exp_dim,
                                                *dq,
                                                *layout,
                                            );
                                            let dst =
                                                &mut acc_slice[tok_i * d_emb..(tok_i + 1) * d_emb];
                                            for d in 0..d_emb {
                                                dst[d] += rw * e_out[d];
                                            }
                                        }
                                    }
                                }
                            });
                            if let Some(t0) = tc0 {
                                prof().moe_cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                        }

                        if let Some(jh) = gpu_handle {
                            match jh.join() {
                                Ok(Ok(())) => {}
                                Ok(Err(e)) => gpu_err = Some(e),
                                Err(_) => gpu_err = Some("GPU MoE prefill thread panicked".into()),
                            }
                        }
                    });
                    if let Some(err) = gpu_err {
                        return Err(err);
                    }
                    // Deterministic reduction: GPU VRAM experts + CPU workers in fixed worker order.
                    ffn_out_batch.copy_from_slice(&gpu_accum);
                    for wa in &worker_accums {
                        for (dst, &v) in ffn_out_batch.iter_mut().zip(wa.iter()) {
                            *dst += v;
                        }
                    }
                } else {
                    // Low-latency decode / speculative verification (`batch_tokens < 16`):
                    // single-launch GPU `oflo_moe_grouped_forward` overlapped with parallel
                    // multi-expert Zen 5 AVX-512 execution (1 barrier per layer!).
                    let moe_exec = HybridMoeExecutor::new(&self.pool);
                    let mut chunk_start = 0usize;
                    while chunk_start < batch_tokens {
                        let chunk_end = (chunk_start + 8).min(batch_tokens);
                        let chunk_m = chunk_end - chunk_start;

                        let slice_refs: Vec<&[(u16, f32)]> = token_routes[chunk_start..chunk_end]
                            .iter()
                            .map(Vec::as_slice)
                            .collect();
                        {
                            let cache_g = self.moe_cache.lock().unwrap_or_else(|e| e.into_inner());
                            let split_g = self.split_ctrl.lock().unwrap_or_else(|e| e.into_inner());
                            let _plan = build_union_batch_plan(
                                layer_spec.layer_idx as u16,
                                &slice_refs,
                                &cache_g,
                                &split_g,
                            );
                        }

                        let mut coalesced: BTreeMap<usize, (u64, [f32; 8])> = BTreeMap::new();
                        for (local_t, routes) in
                            token_routes[chunk_start..chunk_end].iter().enumerate()
                        {
                            for &(eid_u16, rw) in routes {
                                let eid = eid_u16 as usize;
                                if eid < vram_cutoff {
                                    telemetry.moe_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    telemetry
                                        .moe_cache_misses_total
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                                let entry = coalesced.entry(eid).or_insert((0u64, [0.0_f32; 8]));
                                entry.0 |= 1u64 << local_t;
                                entry.1[local_t] += rw;
                            }
                        }

                        let mut gpu_entries: Vec<(usize, u32, [f32; 8])> = Vec::new();
                        let mut cpu_entries: Vec<(usize, u64, [f32; 8])> = Vec::new();
                        for (eid, (tmask, rweights)) in coalesced {
                            if eid < vram_cutoff && self.cuda.is_some() {
                                gpu_entries.push((eid, tmask as u32, rweights));
                            } else {
                                cpu_entries.push((eid, tmask, rweights));
                            }
                        }

                        let x_chunk = &normed_batch[chunk_start * d_emb..chunk_end * d_emb];
                        let out_chunk = &mut ffn_out_batch[chunk_start * d_emb..chunk_end * d_emb];

                        let t_dec_adm0 = if prof().enabled { Some(Instant::now()) } else { None };
                        let gpu_entries_len = gpu_entries.len();
                        let (gpu_launched, overflow_cpu) = if !gpu_entries.is_empty() {
                            if let Some(ref cu) = self.cuda {
                                cu.launch_gpu_moe_chunk(
                                    &self.store,
                                    layer_spec.layer_idx,
                                    g_exps,
                                    u_exps,
                                    d_exps,
                                    x_chunk,
                                    chunk_m,
                                    d_emb,
                                    *expert_dim,
                                    &gpu_entries,
                                )?
                            } else {
                                (
                                    false,
                                    gpu_entries
                                        .into_iter()
                                        .map(|(e, tm, rw)| (e, tm as u64, rw))
                                        .collect(),
                                )
                            }
                        } else {
                            (false, Vec::new())
                        };
                        if let Some(t0) = t_dec_adm0 {
                            prof().moe_admit_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            prof().gpu_exp_calls.fetch_add(
                                gpu_entries_len.saturating_sub(overflow_cpu.len()) as u64,
                                Ordering::Relaxed,
                            );
                        }
                        if !overflow_cpu.is_empty() {
                            cpu_entries.extend(overflow_cpu);
                            cpu_entries.sort_unstable_by_key(|&(eid, _, _)| eid);
                        }

                        if !cpu_entries.is_empty() {
                            let t_dcl0 = if prof().enabled { Some(Instant::now()) } else { None };
                            prof().cpu_exp_calls.fetch_add(cpu_entries.len() as u64, Ordering::Relaxed);
                            let mut expert_bufs = Vec::with_capacity(cpu_entries.len());
                            for (eid, tmask, rweights) in cpu_entries {
                                let (gb, _, _, gq, gl) = self.store.read_expert_slice(g_exps, eid)?;
                                let (ub, _, _, _, _) = self.store.read_expert_slice(u_exps, eid)?;
                                let (db, _, _, dq, dl) = self.store.read_expert_slice(d_exps, eid)?;
                                let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                                expert_bufs.push((
                                    eid as u32, tmask, rweights, gb, ub, db, gq, dq, layout,
                                ));
                            }
                            if let Some(t0) = t_dcl0 {
                                prof().moe_cpu_load_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                            let t_dc0 = if prof().enabled { Some(Instant::now()) } else { None };
                            if chunk_m == 1 && expert_bufs.len() >= 2 {
                                // 1-barrier parallel multi-expert decode across Zen 5 cores +
                                // deterministic canonical ascending expert_id FP32 reduction!
                                let n_e = expert_bufs.len();
                                let exp_dim = *expert_dim;
                                let mut per_exp_outs = vec![0.0_f32; n_e * d_emb];
                                let out_addr = per_exp_outs.as_mut_ptr() as usize;
                                let bufs_ref = &expert_bufs;
                                self.pool.parallel_for(n_e, |lo, hi| {
                                    let mut g_buf = vec![0.0_f32; exp_dim];
                                    let mut u_buf = vec![0.0_f32; exp_dim];
                                    for (idx, (_, _, _, gb, ub, db, gq, dq, layout)) in
                                        bufs_ref.iter().enumerate().take(hi).skip(lo)
                                    {
                                        let dst = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                (out_addr as *mut f32).add(idx * d_emb),
                                                d_emb,
                                            )
                                        };
                                        gemv_matrix(
                                            None, gb, x_chunk, &mut g_buf, exp_dim, d_emb, *gq,
                                            *layout,
                                        );
                                        gemv_matrix(
                                            None, ub, x_chunk, &mut u_buf, exp_dim, d_emb, *gq,
                                            *layout,
                                        );
                                        for i in 0..exp_dim {
                                            g_buf[i] = silu_f32(g_buf[i]) * u_buf[i];
                                        }
                                        gemv_matrix(
                                            None, db, &g_buf, dst, d_emb, exp_dim, *dq, *layout,
                                        );
                                    }
                                });
                                out_chunk.fill(0.0);
                                for (idx, (_, _, rweights, ..)) in expert_bufs.iter().enumerate() {
                                    let rw = rweights[0];
                                    let src = &per_exp_outs[idx * d_emb..(idx + 1) * d_emb];
                                    for d in 0..d_emb {
                                        out_chunk[d] += rw * src[d];
                                    }
                                }
                            } else {
                                let tasks: Vec<CpuExpertTask<'_>> = expert_bufs
                                    .iter()
                                    .map(|(eid, tmask, rweights, gb, ub, db, gq, dq, layout)| {
                                        CpuExpertTask {
                                            weights: ExpertWeightsView {
                                                expert_id: *eid,
                                                gate: gb,
                                                up: ub,
                                                down: db,
                                                gate_up_quant: *gq,
                                                down_quant: *dq,
                                                layout: *layout,
                                            },
                                            token_mask: *tmask,
                                            router_weights: *rweights,
                                        }
                                    })
                                    .collect();
                                moe_exec.execute_cold_experts(
                                    x_chunk,
                                    chunk_m,
                                    d_emb,
                                    *expert_dim,
                                    &tasks,
                                    out_chunk,
                                );
                            }
                            if let Some(t0) = t_dc0 {
                                prof().moe_cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                        } else {
                            out_chunk.fill(0.0);
                        }

                        if gpu_launched {
                            if let Some(ref cu) = self.cuda {
                                let t_dg0 = if prof().enabled { Some(Instant::now()) } else { None };
                                let mut gpu_out = vec![0.0_f32; chunk_m * d_emb];
                                cu.finish_gpu_moe_chunk(&mut gpu_out)?;
                                if let Some(t0) = t_dg0 {
                                    prof().moe_gpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                }
                                for (dst, &g) in out_chunk.iter_mut().zip(gpu_out.iter()) {
                                    *dst += g;
                                }
                            }
                        }
                        chunk_start = chunk_end;
                    }
                }
                }

                // Shared expert (uses already-computed fused GPU `fused_sh_out` when available!)
                let t_sh0 = if prof().enabled { Some(Instant::now()) } else { None };
                if *shared_dim > 0 {
                    let sh_out_opt = if let Some(sh) = fused_sh_out {
                        Some(sh)
                    } else if let (Some(gs), Some(us), Some(ds)) = (
                        layer_spec.tensors.get("ffn_gate_shexp"),
                        layer_spec.tensors.get("ffn_up_shexp"),
                        layer_spec.tensors.get("ffn_down_shexp"),
                    ) {
                        let mut sg = vec![0.0_f32; batch_tokens * *shared_dim];
                        let mut su = vec![0.0_f32; batch_tokens * *shared_dim];
                        let mut sh_out = vec![0.0_f32; batch_tokens * d_emb];
                        self.matvec_batch(gs, batch_tokens, &normed_batch, &mut sg)?;
                        self.matvec_batch(us, batch_tokens, &normed_batch, &mut su)?;
                        for i in 0..sg.len() {
                            sg[i] = silu_f32(sg[i]) * su[i];
                        }
                        self.matvec_batch(ds, batch_tokens, &sg, &mut sh_out)?;
                        Some(sh_out)
                    } else {
                        None
                    };
                    if let Some(sh_out) = sh_out_opt {
                        let gw_opt = if *shared_sigmoid_gate {
                            layer_spec
                                .tensors
                                .get("ffn_gate_inp_shexp")
                                .and_then(|gn| self.store.get_f32_vec(gn).ok())
                        } else {
                            None
                        };
                        for tok_i in 0..batch_tokens {
                            let sh_scale = if let Some(ref gw) = gw_opt {
                                let normed = &normed_batch[tok_i * d_emb..(tok_i + 1) * d_emb];
                                let dot: f64 = gw
                                    .iter()
                                    .zip(normed.iter())
                                    .map(|(&a, &b)| (a as f64) * (b as f64))
                                    .sum();
                                sigmoid_f32(dot as f32)
                            } else {
                                1.0
                            };
                            let dst = &mut ffn_out_batch[tok_i * d_emb..(tok_i + 1) * d_emb];
                            let src = &sh_out[tok_i * d_emb..(tok_i + 1) * d_emb];
                            for i in 0..d_emb {
                                dst[i] += src[i] * sh_scale;
                            }
                        }
                    }
                }
                if let Some(t0) = t_sh0 {
                    prof().shexp_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        }

        // Post-FFN residual write-back across Hyper-Connection streams (or single residual stream).
        if let Some(ref injects) = hc_ffn_inject {
            self.apply_hc_post_residual(hidden, &ffn_out_batch, injects, batch_tokens, stream_w, d_emb);
        } else {
            for tok_i in 0..batch_tokens {
                let h_full = &mut hidden[tok_i * stream_w..tok_i * stream_w + d_emb];
                let f_out = &ffn_out_batch[tok_i * d_emb..(tok_i + 1) * d_emb];
                for d in 0..d_emb {
                    h_full[d] += f_out[d];
                }
            }
        }

        self.seq_kv_len
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(seq_id, start_pos + batch_tokens);
        Ok(())
    }

    fn lm_head_logits(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        stream_width: usize,
        vocab_size: usize,
    ) -> Result<Vec<f32>, String> {
        let hp = &self.plan.hyper;
        let d_emb = hp.embedding_length;
        let out_norm = self.store.get_f32_vec("output_norm.weight").ok();
        let lm_name = if self.store.meta("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut final_h_batch = vec![0.0_f32; batch_tokens * d_emb];

        if let Some(ref nw) = out_norm {
            for t in 0..batch_tokens {
                let h_in = &hidden[t * stream_width..t * stream_width + d_emb];
                rms_norm_f32(
                    h_in,
                    nw,
                    hp.rms_eps,
                    &mut final_h_batch[t * d_emb..(t + 1) * d_emb],
                );
            }
        } else if let (Some(hc_spec), Ok(hc_nw)) = (
            hp.hyper_connection,
            self.store.get_f32_vec("output_hc_norm.weight"),
        ) {
            // Exact Qwen4Exp output Hyper-Connections collapse (output_hc_norm -> down -> SiLU -> up -> sigmoid -> sum).
            let cnt = hc_spec.count as usize;
            let lr = hc_spec.low_rank as usize;
            let inv_cnt = 1.0_f32 / (cnt as f32);
            let mut tilde_r_batch = vec![0.0_f32; batch_tokens * stream_width];
            for t in 0..batch_tokens {
                qwen4exp::branchwise_rms_norm_f32(
                    &hidden[t * stream_width..(t + 1) * stream_width],
                    &hc_nw,
                    cnt,
                    d_emb,
                    hp.rms_eps,
                    &mut tilde_r_batch[t * stream_width..(t + 1) * stream_width],
                );
            }
            if self.store.meta("output_hc_down.weight").is_some()
                && self.store.meta("output_hc_up.weight").is_some()
            {
                let mut down_batch = vec![0.0_f32; batch_tokens * lr];
                self.matvec_batch(
                    "output_hc_down.weight",
                    batch_tokens,
                    &tilde_r_batch,
                    &mut down_batch,
                )?;
                for v in &mut down_batch {
                    *v = silu_f32(*v * inv_cnt);
                }
                let mut up_batch = vec![0.0_f32; batch_tokens * stream_width];
                self.matvec_batch(
                    "output_hc_up.weight",
                    batch_tokens,
                    &down_batch,
                    &mut up_batch,
                )?;
                for t in 0..batch_tokens {
                    let tr = &tilde_r_batch[t * stream_width..(t + 1) * stream_width];
                    let up = &up_batch[t * stream_width..(t + 1) * stream_width];
                    let dst = &mut final_h_batch[t * d_emb..(t + 1) * d_emb];
                    dst.fill(0.0);
                    for s in 0..cnt {
                        let base = s * d_emb;
                        for d in 0..d_emb {
                            dst[d] += sigmoid_f32(up[base + d]) * tr[base + d];
                        }
                    }
                    for val in dst.iter_mut() {
                        *val *= inv_cnt;
                    }
                }
            } else {
                for t in 0..batch_tokens {
                    final_h_batch[t * d_emb..(t + 1) * d_emb]
                        .copy_from_slice(&tilde_r_batch[t * stream_width..t * stream_width + d_emb]);
                }
            }
        } else {
            for t in 0..batch_tokens {
                final_h_batch[t * d_emb..(t + 1) * d_emb]
                    .copy_from_slice(&hidden[t * stream_width..t * stream_width + d_emb]);
            }
        }

        let t_lm0 = if prof().enabled { Some(Instant::now()) } else { None };
        let mut logits = vec![0.0_f32; batch_tokens * vocab_size];
        self.matvec_batch(lm_name, batch_tokens, &final_h_batch, &mut logits)?;
        if let Some(t0) = t_lm0 {
            prof().lm_head_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if prof().enabled {
            dump_and_reset_prof("fwd", batch_tokens, Some(&self.store));
        }
        Ok(logits)
    }

    fn checkpoint_seq(&self, seq_id: u32) -> Result<u16, String> {
        if let Some(ref cu) = self.cuda {
            if let Some(slot) = cu.ssm_checkpoint(seq_id)? {
                return Ok(slot);
            }
        }
        let kv_len = self
            .seq_kv_len
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&seq_id)
            .copied()
            .unwrap_or(0);
        if let Some(ring_mtx) = &self.ssm_ring {
            let mut ring = ring_mtx.lock().unwrap_or_else(|e| e.into_inner());
            let sid = SeqId(seq_id as u64);
            if ring.active_slot(sid).is_ok() {
                let ckpt = ring
                    .take_snapshot(sid, kv_len, kv_len as u64)
                    .map_err(|e| format!("ssm take_snapshot: {e}"))?;
                return Ok((ckpt.slot.index as u16).max(1));
            }
        }
        Ok(1)
    }

    fn rollback_seq(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String> {
        if let Some(ref cu) = self.cuda {
            cu.ssm_rollback(seq_id, new_kv_len, checkpoint_slot)?;
            cu.kv_rollback(seq_id, new_kv_len);
        }
        let sid = SeqId(seq_id as u64);
        {
            let mut kv = self.kv_pool.lock().unwrap_or_else(|e| e.into_inner());
            if let Ok(view) = kv.sequence_view(sid) {
                if new_kv_len == 0 {
                    let _ = kv.remove_sequence(sid);
                } else if new_kv_len <= view.backbone_kv_len {
                    let _ = kv.rollback(sid, new_kv_len);
                }
            }
        }
        if let Some(mla_mtx) = &self.mla_cache {
            let mut mla = mla_mtx.lock().unwrap_or_else(|e| e.into_inner());
            if mla.page_table(sid).is_ok() {
                if new_kv_len == 0 {
                    let _ = mla.remove_sequence(sid);
                } else {
                    let _ = mla.rollback(sid, new_kv_len);
                }
            }
        }
        if let Some(ring_mtx) = &self.ssm_ring {
            let mut ring = ring_mtx.lock().unwrap_or_else(|e| e.into_inner());
            if ring.active_slot(sid).is_ok() {
                if new_kv_len == 0 {
                    let _ = ring.remove_sequence(sid);
                } else {
                    let _ = ring.rollback(sid, new_kv_len);
                }
            }
        }
        {
            let mut ple_hist = self
                .ple_conv_history
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if new_kv_len == 0 {
                ple_hist.remove(&seq_id);
            } else if let Some((base_pos, ring)) = ple_hist.get_mut(&seq_id) {
                if new_kv_len <= *base_pos {
                    ring.clear();
                    *base_pos = new_kv_len;
                } else {
                    ring.truncate(new_kv_len - *base_pos);
                }
            }
        }
        self.seq_kv_len
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(seq_id, new_kv_len);
        Ok(())
    }

    fn live_wddm_nonlocal_spill_bytes(&self) -> u64 {
        self.cuda
            .as_ref()
            .map(|c| c.live_wddm_nonlocal_spill_bytes())
            .unwrap_or(0)
    }
}

/// Unified Oflo v8 inference engine holding compiled plan, tokenizer, telemetry, and backend.
pub struct OfloEngine {
    pub plan: CompiledExecutionPlan,
    pub backend: Arc<dyn LayerComputeBackend>,
    pub telemetry: Arc<EngineTelemetry>,
    pub startup: Arc<StartupProgress>,
    pub vocab_tokens: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub gguf_tokenizer: Option<GgufTokenizer>,
    pub chat_template: ChatTemplateKind,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub tokenizer_sha256: String,
    pub mtp_controller: Mutex<AdaptiveMtpController>,
    pub ngram_drafter: Mutex<NgramDrafter>,
    /// Per-sequence token history for exact bigram/trigram PLE & Engram n-gram hashing
    /// across chunked prefill and incremental single-token decode.
    seq_token_history: Mutex<HashMap<u32, Vec<u32>>>,
    remote_clients: Mutex<HashMap<u16, OfloRpcClient>>,
}

impl OfloEngine {
    /// Loads a real GGUF model (single file or multi-shard directory), compiles its static
    /// execution plan, and marks the engine ready.
    pub fn load_from_gguf(
        model_path: &Path,
        budget: &HardwareBudgetSpec,
        remote_peers: &[RemoteStagePeer],
    ) -> Result<Self, String> {
        let startup = Arc::new(StartupProgress::new());
        startup.set(LoadPhase::ValidatingGguf);
        let discovered = discover_and_parse_gguf(model_path, true)?;
        Self::from_discovered(discovered, budget, remote_peers, startup)
    }

    pub fn from_discovered(
        discovered: DiscoveredGgufModel,
        budget: &HardwareBudgetSpec,
        remote_peers: &[RemoteStagePeer],
        startup: Arc<StartupProgress>,
    ) -> Result<Self, String> {
        startup.set(LoadPhase::AllocatingVram);
        let mut adj_budget = budget.clone();
        let cpu_feat = detect_cpu_features();
        adj_budget.has_avx512 = cpu_feat.has_avx512_tile128();
        let plan = compile_execution_plan(discovered.hyper.clone(), &adj_budget, remote_peers);
        // Use the real quantized GGUF weight backend whenever the model file contains real
        // embedding & layer weight bytes (test fixtures without weight payloads fall back cleanly).
        let has_real_weights = discovered.tensor_index.contains_key("token_embd.weight")
            && discovered
                .shards
                .first()
                .is_some_and(|s| s.byte_len > s.data_offset);
        let backend: Arc<dyn LayerComputeBackend> = if has_real_weights {
            Arc::new(GgufCpuHybridBackend::new(&discovered, plan.clone())?)
        } else {
            Arc::new(ReferenceCpuBackend::from_plan(&plan))
        };
        let mut engine = Self::with_backend(
            plan,
            backend,
            discovered.vocab_tokens,
            discovered.bos_token_id,
            discovered.eos_token_id,
            startup,
        );
        if let Some(tok) = discovered.tokenizer {
            engine.tokenizer_sha256 = tok.tokenizer_sha256.clone();
            engine.gguf_tokenizer = Some(tok);
        }
        engine.chat_template = discovered.chat_template;
        engine.startup.set(LoadPhase::Ready);
        Ok(engine)
    }

    pub fn with_backend(
        plan: CompiledExecutionPlan,
        backend: Arc<dyn LayerComputeBackend>,
        vocab_tokens: Vec<String>,
        bos_token_id: u32,
        eos_token_id: u32,
        startup: Arc<StartupProgress>,
    ) -> Self {
        let mut token_to_id = HashMap::with_capacity(vocab_tokens.len());
        for (id, piece) in vocab_tokens.iter().enumerate() {
            token_to_id.entry(piece.clone()).or_insert(id as u32);
        }
        let tokenizer_sha256 =
            compute_tokenizer_sha256(plan.hyper.vocab_size, eos_token_id as i32, &vocab_tokens);
        let mtp_cfg = MtpConfig {
            enabled: plan.mtp_enabled,
            ..MtpConfig::default()
        };
        Self {
            plan,
            backend,
            telemetry: Arc::new(EngineTelemetry::default()),
            startup,
            vocab_tokens,
            token_to_id,
            gguf_tokenizer: None,
            chat_template: ChatTemplateKind::ChatMl,
            bos_token_id,
            eos_token_id,
            tokenizer_sha256,
            mtp_controller: Mutex::new(AdaptiveMtpController::new(mtp_cfg)),
            ngram_drafter: Mutex::new(NgramDrafter::new(NgramConfig::default())),
            seq_token_history: Mutex::new(HashMap::new()),
            remote_clients: Mutex::new(HashMap::new()),
        }
    }

    /// Queries live Windows DXGI WDDM non-local (Shared GPU Memory) spill delta in bytes.
    pub fn live_wddm_nonlocal_spill_bytes(&self) -> u64 {
        self.backend.live_wddm_nonlocal_spill_bytes()
    }

    /// Resets/rolls back sequence state AND its PLE/Engram n-gram token history.
    pub fn rollback_sequence(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String> {
        {
            let mut hist = self
                .seq_token_history
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if new_kv_len == 0 {
                hist.remove(&seq_id);
            } else if let Some(h) = hist.get_mut(&seq_id) {
                h.truncate(new_kv_len);
            }
        }
        self.backend
            .rollback_seq(seq_id, new_kv_len, checkpoint_slot)
    }

    /// Updates per-sequence token history at `start_pos` and computes exact PLE/Engram row
    /// indices for positions `start_pos .. start_pos + tokens.len()`.
    fn record_and_compute_ple_rows(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Option<Vec<Vec<u64>>> {
        let mut hist = self
            .seq_token_history
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let seq = hist.entry(seq_id).or_default();
        if seq.len() > start_pos {
            seq.truncate(start_pos);
        }
        let pad_tok = self
            .plan
            .hyper
            .ple
            .as_ref()
            .map(|p| p.eos_token_id)
            .unwrap_or(self.eos_token_id);
        while seq.len() < start_pos {
            seq.push(pad_tok);
        }
        seq.extend_from_slice(tokens);

        if let Some(ple) = &self.plan.hyper.ple {
            let mut rows = Vec::with_capacity(tokens.len());
            for pos in start_pos..start_pos + tokens.len() {
                rows.push(qwen4exp::compute_ple_ngram_row_indices(ple, seq, pos));
            }
            return Some(rows);
        }
        if let Some(engram) = &self.plan.hyper.engram {
            let mut rows = Vec::with_capacity(tokens.len());
            for pos in start_pos..start_pos + tokens.len() {
                rows.push(deepseek::compute_engram_row_indices(engram, seq, pos));
            }
            return Some(rows);
        }
        None
    }

    /// Pre-Layer-0 batch PLE / Engram row index computation for async `IoRing` prefetch.
    pub fn compute_pre_layer0_prefetch_rows(&self, tokens: &[u32]) -> Option<Vec<Vec<u64>>> {
        if let Some(ple) = &self.plan.hyper.ple {
            let mut rows = Vec::with_capacity(tokens.len());
            for pos in 0..tokens.len() {
                rows.push(qwen4exp::compute_ple_ngram_row_indices(ple, tokens, pos));
            }
            return Some(rows);
        }
        if let Some(engram) = &self.plan.hyper.engram {
            let mut rows = Vec::with_capacity(tokens.len());
            for pos in 0..tokens.len() {
                rows.push(deepseek::compute_engram_row_indices(engram, tokens, pos));
            }
            return Some(rows);
        }
        None
    }

    /// Runs a forward pass over `tokens` using 1-sweep layer-pipelined chunking (`ubatch 2048..4096`)
    /// across all local stages, returning `[tokens.len(), vocab_size]` FP32 logits.
    pub fn forward_tokens_local(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let stream_w = self.plan.hyper.stream_width();
        let vocab = self.plan.hyper.vocab_size;
        let ubatch = self.plan.prefill_ubatch_tokens.max(1);
        let all_ple = self.record_and_compute_ple_rows(seq_id, start_pos, tokens);
        let mut all_logits = Vec::with_capacity(tokens.len() * vocab);

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_end = (offset + ubatch).min(tokens.len());
            let chunk = &tokens[offset..chunk_end];
            let chunk_pos = start_pos + offset;
            let ple_slice = all_ple.as_ref().map(|r| &r[offset..chunk_end]);

            let mut hidden = self.backend.embed_tokens(chunk, stream_w)?;
            for layer in &self.plan.layers {
                if layer.is_mtp_layer {
                    continue;
                }
                self.backend.forward_layer(
                    seq_id,
                    layer,
                    chunk_pos,
                    chunk.len(),
                    &mut hidden,
                    ple_slice,
                    self.plan.vram_cache_fraction,
                    &self.telemetry,
                )?;
            }
            let chunk_logits =
                self.backend
                    .lm_head_logits(&hidden, chunk.len(), stream_w, vocab)?;
            all_logits.extend_from_slice(&chunk_logits);
            offset = chunk_end;
        }
        Ok(all_logits)
    }

    /// Runs a forward pass over `tokens` computing the LM head ONLY for the final token's
    /// hidden state (avoids `[prompt_len, 248320]` useless vocab projections during prefill!).
    pub fn forward_tokens_last_logits_local(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let stream_w = self.plan.hyper.stream_width();
        let vocab = self.plan.hyper.vocab_size;
        let ubatch = self.plan.prefill_ubatch_tokens.max(1);
        let all_ple = self.record_and_compute_ple_rows(seq_id, start_pos, tokens);
        let mut last_hidden = vec![0.0_f32; stream_w];

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_end = (offset + ubatch).min(tokens.len());
            let chunk = &tokens[offset..chunk_end];
            let chunk_pos = start_pos + offset;
            let ple_slice = all_ple.as_ref().map(|r| &r[offset..chunk_end]);

            let mut hidden = self.backend.embed_tokens(chunk, stream_w)?;
            for layer in &self.plan.layers {
                if layer.is_mtp_layer {
                    continue;
                }
                self.backend.forward_layer(
                    seq_id,
                    layer,
                    chunk_pos,
                    chunk.len(),
                    &mut hidden,
                    ple_slice,
                    self.plan.vram_cache_fraction,
                    &self.telemetry,
                )?;
            }
            if chunk_end == tokens.len() {
                let last_off = (chunk.len() - 1) * stream_w;
                last_hidden.copy_from_slice(&hidden[last_off..last_off + stream_w]);
            }
            offset = chunk_end;
        }
        self.backend.lm_head_logits(&last_hidden, 1, stream_w, vocab)
    }

    /// Runs a forward pass executing BOTH local stages AND any remote `oflo-rpc` (`OFRP`) stages
    /// over real TCP frames! Used in production clusters and `oflo-bench --mode rpc-parity`.
    pub async fn forward_tokens_distributed(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let has_remote = self
            .plan
            .stages
            .iter()
            .any(|s| matches!(s, StagePlacement::RemoteRpc { .. }));
        if !has_remote {
            return self.forward_tokens_local(seq_id, start_pos, tokens);
        }

        let stream_w = self.plan.hyper.stream_width();
        let vocab = self.plan.hyper.vocab_size;
        let ple_rows = self.compute_pre_layer0_prefetch_rows(tokens);
        let mut hidden = self.backend.embed_tokens(tokens, stream_w)?;

        for stage in &self.plan.stages {
            match stage {
                StagePlacement::LocalGpu { layer_range, .. }
                | StagePlacement::LocalHybridTiered { layer_range, .. }
                | StagePlacement::LocalCpu { layer_range } => {
                    for l in layer_range.clone() {
                        if let Some(layer) = self.plan.layers.get(l) {
                            if layer.is_mtp_layer {
                                continue;
                            }
                            self.backend.forward_layer(
                                seq_id,
                                layer,
                                start_pos,
                                tokens.len(),
                                &mut hidden,
                                ple_rows.as_deref(),
                                self.plan.vram_cache_fraction,
                                &self.telemetry,
                            )?;
                        }
                    }
                }
                StagePlacement::RemoteRpc {
                    stage_id,
                    endpoint,
                    wire_dtype,
                    cluster_epoch,
                    ..
                } => {
                    let mut client = {
                        let mut guard = self
                            .remote_clients
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        guard.remove(stage_id)
                    };
                    if client.is_none() {
                        client = Some(
                            OfloRpcClient::connect(*endpoint, *cluster_epoch)
                                .await
                                .map_err(|e| format!("connect oflo-rpc {endpoint}: {e}"))?,
                        );
                    }
                    let mut c = client.unwrap();
                    let mut next_hidden = Vec::with_capacity(hidden.len());
                    c.forward_stage_f32(
                        *stage_id,
                        seq_id,
                        start_pos as u32,
                        tokens.len() as u16,
                        stream_w as u16,
                        *wire_dtype,
                        flags::CAPTURE_SSM_CKPT,
                        &hidden,
                        &mut next_hidden,
                    )
                    .await
                    .map_err(|e| format!("oflo-rpc ForwardStage {stage_id}: {e}"))?;
                    hidden = next_hidden;
                    self.remote_clients
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(*stage_id, c);
                }
            }
        }

        self.backend
            .lm_head_logits(&hidden, tokens.len(), stream_w, vocab)
    }

    /// Generates `max_new_tokens` deterministically (greedy or sampled) from `prompt_tokens`,
    /// returning `(generated_tokens, last_step_logits, prompt_ms, decode_ms)`.
    pub fn generate_tokens_sync(
        &self,
        seq_id: u32,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler_cfg: &SamplerConfig,
    ) -> Result<(Vec<u32>, Vec<f32>, f64, f64), String> {
        if prompt_tokens.is_empty() {
            return Err("prompt_tokens cannot be empty".to_string());
        }
        self.rollback_sequence(seq_id, 0, None)?;
        let vocab = self.plan.hyper.vocab_size;
        let mut scratch = SamplerScratch::with_vocab(vocab);
        let mut state = ActiveSamplerState::new(
            sampler_cfg.repeat_last_n,
            prompt_tokens,
            &sampler_cfg.stop_sequences,
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(sampler_cfg.seed);

        let t_pre = Instant::now();
        let last_row = self.forward_tokens_last_logits_local(seq_id, 0, prompt_tokens)?;
        let prefill_us = t_pre.elapsed().as_micros() as u64;
        self.telemetry
            .record_prefill(prompt_tokens.len() as u64, prefill_us, 0);

        let mut last_logits = last_row;
        let mut generated = Vec::with_capacity(max_new_tokens);

        let first = if sampler_cfg.is_greedy() && !sampler_cfg.has_penalties() {
            greedy_argmax(&last_logits)
        } else {
            sample_token_with_scratch(&last_logits, &state, sampler_cfg, &mut rng, &mut scratch)
        };
        generated.push(first);
        state.push_token(first);
        if first == self.eos_token_id || state.check_stop_after_push(sampler_cfg, first) {
            return Ok((generated, last_logits, prefill_us as f64 / 1000.0, 0.0));
        }

        let t_dec = Instant::now();
        let mut kv_pos = prompt_tokens.len();
        while generated.len() < max_new_tokens {
            let cur = *generated.last().unwrap();
            let step_logits = self.forward_tokens_last_logits_local(seq_id, kv_pos, &[cur])?;
            kv_pos += 1;
            let next = if sampler_cfg.is_greedy() && !sampler_cfg.has_penalties() {
                greedy_argmax(&step_logits)
            } else {
                sample_token_with_scratch(&step_logits, &state, sampler_cfg, &mut rng, &mut scratch)
            };
            last_logits = step_logits;
            generated.push(next);
            state.push_token(next);
            if next == self.eos_token_id || state.check_stop_after_push(sampler_cfg, next) {
                break;
            }
        }
        let dec_us = t_dec.elapsed().as_micros() as u64;
        self.telemetry
            .record_decode(generated.len() as u64, dec_us);

        Ok((
            generated,
            last_logits,
            prefill_us as f64 / 1000.0,
            dec_us as f64 / 1000.0,
        ))
    }

    /// Encodes `text` using `oflo-gguf`'s real BPE / SentencePiece tokenizer when loaded,
    /// falling back cleanly to longest-match / byte tokens for minimal synthetic fixtures.
    pub fn tokenize_text(&self, text: &str, add_special: bool) -> Vec<u32> {
        if let Some(ref tok) = self.gguf_tokenizer {
            return tok
                .encode(text, add_special)
                .into_iter()
                .filter_map(|id| u32::try_from(id).ok())
                .collect();
        }
        let mut out = Vec::new();
        if add_special && self.bos_token_id < self.plan.hyper.vocab_size as u32 {
            out.push(self.bos_token_id);
        }
        if self.token_to_id.is_empty() {
            for b in text.bytes() {
                out.push((b as u32) % (self.plan.hyper.vocab_size.max(1) as u32));
            }
            return out;
        }
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let mut matched = None;
            let max_end = (i + 32).min(bytes.len());
            for end in (i + 1..=max_end).rev() {
                if let Ok(slice) = std::str::from_utf8(&bytes[i..end]) {
                    if let Some(&id) = self.token_to_id.get(slice) {
                        matched = Some((id, end));
                        break;
                    }
                    let sp_form = slice.replace(' ', "\u{2581}");
                    if let Some(&id) = self.token_to_id.get(&sp_form) {
                        matched = Some((id, end));
                        break;
                    }
                }
            }
            if let Some((id, next_i)) = matched {
                out.push(id);
                i = next_i;
            } else {
                out.push((bytes[i] as u32) % (self.plan.hyper.vocab_size.max(1) as u32));
                i += 1;
            }
        }
        out
    }

    pub fn detokenize_ids(&self, tokens: &[u32]) -> String {
        if let Some(ref tok) = self.gguf_tokenizer {
            let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            return tok.decode(&ids);
        }
        if self.vocab_tokens.is_empty() {
            return tokens
                .iter()
                .map(|t| format!("<{t}>"))
                .collect::<Vec<_>>()
                .join("");
        }
        let mut out = String::new();
        for &id in tokens {
            if let Some(piece) = self.vocab_tokens.get(id as usize) {
                out.push_str(&piece.replace(['\u{2581}', '\u{0120}'], " "));
            }
        }
        out
    }
}

/// Real `oflo-rpc` [`StageExecutor`] wrapping an [`OfloEngine`] layer range (`layer_start..layer_end`).
///
/// Enables true 2-stage loopback & multi-PC cluster parity (`oflo-bench --mode rpc-parity`).
pub struct EngineStageRpcExecutor {
    pub engine: Arc<OfloEngine>,
    pub stage_id: u16,
    pub layer_start: usize,
    pub layer_end: usize,
    active_ckpts: Mutex<HashMap<u32, u16>>,
}

impl EngineStageRpcExecutor {
    pub fn new(engine: Arc<OfloEngine>, stage_id: u16, layer_start: usize, layer_end: usize) -> Self {
        Self {
            engine,
            stage_id,
            layer_start,
            layer_end,
            active_ckpts: Mutex::new(HashMap::new()),
        }
    }
}

impl StageExecutor for EngineStageRpcExecutor {
    fn device_name(&self) -> String {
        self.engine.backend.backend_label()
    }

    fn load_plan(&self, plan: &LoadPlanRequest) -> Result<LoadPlanResponse, (RpcErrorCode, String)> {
        Ok(LoadPlanResponse {
            stage_id: plan.stage_id,
            layer_start: self.layer_start as u16,
            layer_end: self.layer_end as u16,
            hidden_dim: self.engine.plan.hyper.stream_width() as u32,
            vocab_size: self.engine.plan.hyper.vocab_size as u32,
            arch_name: self.engine.plan.hyper.raw_arch_name.clone(),
            device_name: self.device_name(),
            ready: true,
        })
    }

    fn forward_stage(
        &self,
        header: &RpcStageFrameHeader,
        input_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
        let mut hidden = Vec::new();
        decode_activations(input_payload, header.wire_dtype, &mut hidden)
            .map_err(|e| (RpcErrorCode::ShapeMismatch, e.to_string()))?;

        let expected = (header.batch_tokens as usize) * (header.hidden_dim as usize);
        if hidden.len() != expected {
            return Err((
                RpcErrorCode::ShapeMismatch,
                format!("decoded {} floats, expected {}", hidden.len(), expected),
            ));
        }

        for l in self.layer_start..self.layer_end.min(self.engine.plan.layers.len()) {
            let layer = &self.engine.plan.layers[l];
            if layer.is_mtp_layer {
                continue;
            }
            self.engine
                .backend
                .forward_layer(
                    header.seq_id,
                    layer,
                    header.start_pos as usize,
                    header.batch_tokens as usize,
                    &mut hidden,
                    None,
                    self.engine.plan.vram_cache_fraction,
                    &self.engine.telemetry,
                )
                .map_err(|e| (RpcErrorCode::ExecutionFailed, e))?;
        }

        encode_activations(&hidden, header.wire_dtype, out_payload);
        let mut resp = *header;
        resp.op_kind = OpKind::ResponseOk;
        resp.flags |= flags::IS_RESPONSE;
        resp.payload_bytes = out_payload.len() as u32;
        Ok(resp)
    }

    fn kv_rollback(
        &self,
        seq_id: u32,
        payload: KvRollbackPayload,
    ) -> Result<(), (RpcErrorCode, String)> {
        let ckpt = if payload.ssm_snapshot_slot > 0 {
            Some(payload.ssm_snapshot_slot)
        } else {
            self.active_ckpts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&seq_id)
                .copied()
        };
        self.engine
            .backend
            .rollback_seq(seq_id, payload.new_kv_len as usize, ckpt)
            .map_err(|e| (RpcErrorCode::RollbackFailed, e))
    }

    fn checkpoint_ssm(
        &self,
        seq_id: u32,
        payload: CheckpointSsmPayload,
    ) -> Result<u16, (RpcErrorCode, String)> {
        if payload.restore == 0 {
            let slot = self
                .engine
                .backend
                .checkpoint_seq(seq_id)
                .map_err(|e| (RpcErrorCode::ExecutionFailed, e))?;
            self.active_ckpts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(seq_id, slot);
            Ok(slot)
        } else {
            Ok(payload.snapshot_slot)
        }
    }
}

impl EngineVerifyTarget for OfloEngine {
    fn vocab_size(&self) -> usize {
        self.plan.hyper.vocab_size
    }

    fn eog_tokens(&self) -> Vec<u32> {
        vec![self.eos_token_id]
    }

    fn tokenizer_fingerprint(&self) -> VerifyTokenizerFingerprint {
        VerifyTokenizerFingerprint {
            tokenizer_sha256: self.tokenizer_sha256.clone(),
            vocab_size: self.plan.hyper.vocab_size,
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(self.tokenize_text(text, false))
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(self.detokenize_ids(tokens))
    }

    fn eval_batch_logits(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        self.forward_tokens_local(seq_id, start_pos, tokens)
    }

    fn checkpoint_state(&self, seq_id: u32) -> Result<u16, String> {
        self.backend.checkpoint_seq(seq_id)
    }

    fn rollback_state(
        &self,
        seq_id: u32,
        new_kv_len: usize,
        checkpoint_slot: Option<u16>,
    ) -> Result<(), String> {
        self.rollback_sequence(seq_id, new_kv_len, checkpoint_slot)
    }
}

impl HttpEngineBackend for OfloEngine {
    fn model_id(&self) -> String {
        self.plan.hyper.model_name.clone()
    }

    fn is_ready(&self) -> bool {
        self.startup.is_ready()
    }

    fn telemetry(&self) -> Arc<EngineTelemetry> {
        Arc::clone(&self.telemetry)
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<u32>, String> {
        Ok(self.tokenize_text(text, add_special))
    }

    fn detokenize(&self, tokens: &[u32]) -> Result<String, String> {
        Ok(self.detokenize_ids(tokens))
    }

    fn format_chat(&self, messages: &[ChatMessage]) -> String {
        let gguf_msgs: Vec<GgufChatMessage> = messages
            .iter()
            .map(|m| GgufChatMessage {
                role: m.role.clone(),
                content: m.text_content(),
            })
            .collect();
        format_chat_prompt(self.chat_template, &gguf_msgs, true)
    }

    fn start_generation(&self, req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
        let (tx, rx) = mpsc::channel(64);
        let prompt_tokens = self.tokenize_text(&req.prompt, true);
        let prompt_len = prompt_tokens.len();
        let res = self.generate_tokens_sync(1, &prompt_tokens, req.max_tokens, &req.sampler);
        let pieces: Vec<(u32, String)> = match &res {
            Ok((toks, _, _, _)) => {
                if let Some(ref tok) = self.gguf_tokenizer {
                    let mut detok = StreamingUtf8Detokenizer::new();
                    let mut out = Vec::with_capacity(toks.len());
                    for &id in toks {
                        let s = detok.push_token(tok, id as i32);
                        out.push((id, s));
                    }
                    let tail = detok.flush_lossy();
                    if !tail.is_empty() {
                        if let Some(last) = out.last_mut() {
                            last.1.push_str(&tail);
                        }
                    }
                    out
                } else {
                    toks.iter()
                        .map(|&id| (id, self.detokenize_ids(&[id])))
                        .collect()
                }
            }
            Err(_) => Vec::new(),
        };
        tokio::spawn(async move {
            match res {
                Ok((toks, _, prompt_ms, predicted_ms)) => {
                    for (token_id, text) in pieces {
                        if tx
                            .send(GenerationEvent::Token { token_id, text })
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                    let _ = tx
                        .send(GenerationEvent::Done {
                            finish_reason: "stop".to_string(),
                            prompt_tokens: prompt_len,
                            cached_prompt_tokens: 0,
                            completion_tokens: toks.len(),
                            prompt_ms,
                            predicted_ms,
                        })
                        .await;
                }
                Err(e) => {
                    let _ = tx.send(GenerationEvent::Error(e)).await;
                }
            }
        });
        rx
    }
}

/// Computes `(l_inf_max_abs_diff, cosine_similarity)` between two full-vocabulary FP32 logit
/// vectors for strict lossless parity gates (`L_inf <= 1e-2`, `cos >= 0.9999`).
pub fn compare_logits_parity(a: &[f32], b: &[f32]) -> (f32, f64) {
    let n = a.len().min(b.len());
    if n == 0 {
        return (0.0, 1.0);
    }
    let mut max_diff = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for i in 0..n {
        let diff = (a[i] - b[i]).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        let fa = a[i] as f64;
        let fb = b[i] as f64;
        dot += fa * fb;
        norm_a += fa * fa;
        norm_b += fb * fb;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cos = if denom > 0.0 { dot / denom } else { 1.0 };
    (max_diff, cos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::{HyperConnSpec, ModelArchKind, ModelHyperParams};
    use oflo_rpc::{spawn_rpc_server, RpcServerConfig, WireDtype};
    use std::net::SocketAddr;

    fn tiny_qwen4_hyper() -> ModelHyperParams {
        ModelHyperParams {
            arch: ModelArchKind::Qwen4Exp,
            raw_arch_name: "qwen4exp".into(),
            model_name: "Qwen4-Test-Fixture".into(),
            vocab_size: 128,
            block_count: 8,
            backbone_blocks: 8,
            nextn_predict_layers: 0,
            context_length: 2048,
            embedding_length: 32,
            head_count: 4,
            head_count_kv: 2,
            key_length: 8,
            value_length: 8,
            feed_forward_length: 64,
            expert_count: 16,
            expert_used_count: 4,
            expert_ffn_length: 32,
            shared_ffn_length: 32,
            rope_dim: 8,
            rope_freq_base: 10_000.0,
            rope_sections: [4, 0, 0, 0],
            rms_eps: 1e-6,
            ssm_conv_kernel: 4,
            ssm_state_size: 8,
            ssm_group_count: 4,
            ssm_time_step_rank: 4,
            ssm_inner_size: 32,
            recurrent_layers: vec![true, true, true, false, true, true, true, false],
            full_attention_interval: 4,
            indexer_head_count: 2,
            indexer_key_length: 8,
            indexer_top_k: 64,
            compress_ratios: vec![0, 0, 0, 4, 0, 0, 0, 4],
            kv_lora_rank: 0,
            q_lora_rank: 0,
            leading_dense_blocks: 0,
            hyper_connection: Some(HyperConnSpec {
                count: 2,
                low_rank: 16,
            }),
            ple: None,
            engram: None,
        }
    }

    #[test]
    fn hybrid_split_determinism_100_60_20_zero_divergence() {
        let hp = tiny_qwen4_hyper();
        let prompt = [1u32, 7, 19, 42, 63];
        let mut results = Vec::new();
        for frac in [1.0_f32, 0.6_f32, 0.2_f32] {
            let budget = HardwareBudgetSpec {
                vram_cache_fraction: frac,
                ..HardwareBudgetSpec::default()
            };
            let plan = compile_execution_plan(hp.clone(), &budget, &[]);
            let backend: Arc<dyn LayerComputeBackend> =
                Arc::new(ReferenceCpuBackend::from_plan(&plan));
            let engine = OfloEngine::with_backend(
                plan,
                backend,
                Vec::new(),
                1,
                2,
                Arc::new(StartupProgress::new()),
            );
            let (toks, logits, _, _) = engine
                .generate_tokens_sync(1, &prompt, 8, &SamplerConfig::greedy())
                .expect("generate");
            results.push((frac, toks, logits));
        }

        let (_, ref base_toks, ref base_logits) = results[0];
        for (frac, toks, logits) in &results[1..] {
            assert_eq!(toks, base_toks, "token divergence at split {frac}");
            let (l_inf, cos) = compare_logits_parity(base_logits, logits);
            assert!(
                l_inf <= 1e-4 && cos >= 0.99999,
                "split {frac} drifted: l_inf={l_inf}, cos={cos}"
            );
        }
    }

    #[tokio::test]
    async fn loopback_two_stage_oflo_rpc_zero_divergence_parity() {
        let hp = tiny_qwen4_hyper();
        let budget = HardwareBudgetSpec::default();
        let prompt = [3u32, 11, 27, 51];

        // 1. Single-process reference run (all 8 layers locally).
        let single_plan = compile_execution_plan(hp.clone(), &budget, &[]);
        let single_backend: Arc<dyn LayerComputeBackend> =
            Arc::new(ReferenceCpuBackend::from_plan(&single_plan));
        let single_engine = Arc::new(OfloEngine::with_backend(
            single_plan,
            single_backend,
            Vec::new(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        ));
        let single_logits = single_engine
            .forward_tokens_local(7, 0, &prompt)
            .expect("single forward");

        // 2. Split 2-stage loopback run: layers 0..4 local, layers 4..8 over OFRP TCP!
        let remote_plan = compile_execution_plan(hp.clone(), &budget, &[]);
        let remote_backend: Arc<dyn LayerComputeBackend> =
            Arc::new(ReferenceCpuBackend::from_plan(&remote_plan));
        let remote_engine = Arc::new(OfloEngine::with_backend(
            remote_plan,
            remote_backend,
            Vec::new(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        ));
        let stage_exec = Arc::new(EngineStageRpcExecutor::new(remote_engine, 1, 4, 8));
        let srv = spawn_rpc_server(
            RpcServerConfig {
                bind_addr: SocketAddr::from(([127, 0, 0, 1], 0)),
                min_cluster_epoch: 1,
                ratchet_epoch: true,
                device_label: "LOOPBACK-STAGE1".into(),
                threads: 4,
                cache_dir: None,
            },
            stage_exec,
        )
        .await
        .expect("spawn loopback rpc");

        let peer = RemoteStagePeer {
            stage_id: 1,
            endpoint: srv.local_addr,
            layer_range: 4..8,
            wire_dtype: WireDtype::F32,
            cluster_epoch: 1,
        };
        let split_plan = compile_execution_plan(hp, &budget, &[peer]);
        let split_backend: Arc<dyn LayerComputeBackend> =
            Arc::new(ReferenceCpuBackend::from_plan(&split_plan));
        let split_engine = OfloEngine::with_backend(
            split_plan,
            split_backend,
            Vec::new(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        );
        let split_logits = split_engine
            .forward_tokens_distributed(7, 0, &prompt)
            .await
            .expect("distributed forward");

        let (l_inf, cos) = compare_logits_parity(&single_logits, &split_logits);
        assert!(l_inf <= 1e-5, "loopback rpc parity l_inf={l_inf}");
        assert!(cos >= 0.999999, "loopback rpc parity cos={cos}");
        let vocab = split_engine.plan.hyper.vocab_size;
        let last_start = (prompt.len() - 1) * vocab;
        assert_eq!(
            greedy_argmax(&single_logits[last_start..]),
            greedy_argmax(&split_logits[last_start..]),
            "loopback 2-stage rpc greedy token mismatch"
        );

        srv.shutdown().await;
    }

    #[test]
    fn dequant_row_f32_matches_oflo_cpu_dot_raw_row_across_quants() {
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.05).sin() * 0.5).collect();
        let tier = detect_cpu_features().tier;

        for quant in [
            QuantFormat::F32,
            QuantFormat::F16,
            QuantFormat::BF16,
            QuantFormat::FP8E4M3,
            QuantFormat::Q8_0,
            QuantFormat::IQ4NL,
            QuantFormat::MXFP4,
            QuantFormat::Q4K,
            QuantFormat::Q5K,
            QuantFormat::Q6K,
            QuantFormat::IQ4XS,
        ] {
            let blocks = cols / quant.block_elems();
            let bbytes = quant.raw_block_bytes();
            let mut raw = vec![0u8; blocks * bbytes];
            for b in 0..blocks {
                let blk = &mut raw[b * bbytes..(b + 1) * bbytes];
                match quant {
                    QuantFormat::F32 => {
                        let v = ((b % 17) as f32 - 8.0) * 0.05;
                        blk.copy_from_slice(&v.to_le_bytes());
                    }
                    QuantFormat::F16 => {
                        let v = ((b % 17) as f32 - 8.0) * 0.05;
                        blk.copy_from_slice(&oflo_cpu::f32_to_f16(v).to_le_bytes());
                    }
                    QuantFormat::BF16 => {
                        let v = ((b % 17) as f32 - 8.0) * 0.05;
                        blk.copy_from_slice(&oflo_cpu::f32_to_bf16(v).to_le_bytes());
                    }
                    QuantFormat::FP8E4M3 => blk[0] = ((b as u8) % 9) << 3,
                    QuantFormat::Q8_0 => {
                        blk[0..2].copy_from_slice(&oflo_cpu::f32_to_f16(0.01).to_le_bytes());
                        for (i, byte) in blk[2..34].iter_mut().enumerate() {
                            *byte = ((i as i8) - 16) as u8;
                        }
                    }
                    QuantFormat::IQ4NL => {
                        blk[0..2].copy_from_slice(&oflo_cpu::f32_to_f16(0.01).to_le_bytes());
                        for (i, byte) in blk[2..18].iter_mut().enumerate() {
                            *byte = (i as u8).wrapping_mul(17);
                        }
                    }
                    QuantFormat::MXFP4 => {
                        blk[0] = 124;
                        for (i, byte) in blk[1..17].iter_mut().enumerate() {
                            *byte = (i as u8).wrapping_mul(19);
                        }
                    }
                    QuantFormat::Q4K => {
                        blk[0..2].copy_from_slice(&oflo_cpu::f32_to_f16(0.002).to_le_bytes());
                        blk[2..4].copy_from_slice(&oflo_cpu::f32_to_f16(0.001).to_le_bytes());
                        for (i, byte) in blk[4..144].iter_mut().enumerate() {
                            *byte = ((i as u8).wrapping_mul(13)) & 0x3f;
                        }
                    }
                    QuantFormat::Q5K => {
                        blk[0..2].copy_from_slice(&oflo_cpu::f32_to_f16(0.002).to_le_bytes());
                        blk[2..4].copy_from_slice(&oflo_cpu::f32_to_f16(0.001).to_le_bytes());
                        for (i, byte) in blk[4..176].iter_mut().enumerate() {
                            *byte = ((i as u8).wrapping_mul(29)) & 0x3f;
                        }
                    }
                    QuantFormat::Q6K => {
                        for (i, byte) in blk[0..208].iter_mut().enumerate() {
                            *byte = ((i as u8).wrapping_mul(7)) & 0x3f;
                        }
                        blk[208..210].copy_from_slice(&oflo_cpu::f32_to_f16(0.002).to_le_bytes());
                    }
                    QuantFormat::IQ4XS => {
                        blk[0..2].copy_from_slice(&oflo_cpu::f32_to_f16(0.003).to_le_bytes());
                        for (i, byte) in blk[2..136].iter_mut().enumerate() {
                            *byte = (i as u8).wrapping_mul(23);
                        }
                    }
                    _ => unreachable!(),
                }
            }

            let mut deq = vec![0.0_f32; cols];
            dequant_row_f32(&raw, cols, quant, &mut deq).expect("dequant_row_f32");
            let dot_deq: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let dot_cpu = oflo_cpu::dot_raw_row(&raw, &x, quant, tier);
            assert!(
                (dot_deq - dot_cpu).abs() <= 1e-4,
                "{quant:?}: dequant dot {dot_deq} != oflo-cpu dot {dot_cpu}"
            );
        }
    }

    #[test]
    fn real_gguf_dense_llama_file_executes_end_to_end_via_oflo_cpu_and_oflo_kv() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!(
            "oflo-engine-real-dense-{}.gguf",
            std::process::id()
        ));
        let d = 32usize;
        let ffn = 64usize;
        let vocab = 16usize;

        let mut hdr = Vec::new();
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let w_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            w_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let w_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            w_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            w_str(b, v);
        };

        // 11 tensors: token_embd, output_norm, output, blk.0.{attn_norm,attn_q,attn_k,attn_v,attn_output,ffn_norm,ffn_gate,ffn_up,ffn_down} -> 12 tensors
        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            ("token_embd.weight", vec![d as u64, vocab as u64], (0..d * vocab).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect()),
            ("output_norm.weight", vec![d as u64], vec![1.0_f32; d]),
            ("output.weight", vec![d as u64, vocab as u64], (0..d * vocab).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect()),
            ("blk.0.attn_norm.weight", vec![d as u64], vec![1.0_f32; d]),
            ("blk.0.attn_q.weight", vec![d as u64, d as u64], (0..d * d).map(|i| if i % (d + 1) == 0 { 0.5 } else { 0.01 }).collect()),
            ("blk.0.attn_k.weight", vec![d as u64, d as u64], (0..d * d).map(|i| if i % (d + 1) == 0 { 0.5 } else { -0.01 }).collect()),
            ("blk.0.attn_v.weight", vec![d as u64, d as u64], (0..d * d).map(|i| if i % (d + 1) == 0 { 0.5 } else { 0.02 }).collect()),
            ("blk.0.attn_output.weight", vec![d as u64, d as u64], (0..d * d).map(|i| if i % (d + 1) == 0 { 0.5 } else { 0.0 }).collect()),
            ("blk.0.ffn_norm.weight", vec![d as u64], vec![1.0_f32; d]),
            ("blk.0.ffn_gate.weight", vec![d as u64, ffn as u64], (0..d * ffn).map(|i| ((i % 7) as f32 - 3.0) * 0.03).collect()),
            ("blk.0.ffn_up.weight", vec![d as u64, ffn as u64], (0..d * ffn).map(|i| ((i % 5) as f32 - 2.0) * 0.03).collect()),
            ("blk.0.ffn_down.weight", vec![ffn as u64, d as u64], (0..ffn * d).map(|i| ((i % 9) as f32 - 4.0) * 0.03).collect()),
        ];

        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&8u64.to_le_bytes()); // 8 KVs

        w_kv_str(&mut hdr, "general.architecture", "llama");
        w_kv_str(&mut hdr, "general.name", "Llama-RealWeight-Test");
        w_kv_u32(&mut hdr, "llama.block_count", 1);
        w_kv_u32(&mut hdr, "llama.embedding_length", d as u32);
        w_kv_u32(&mut hdr, "llama.feed_forward_length", ffn as u32);
        w_kv_u32(&mut hdr, "llama.attention.head_count", 4);
        w_kv_u32(&mut hdr, "llama.attention.head_count_kv", 4);
        w_kv_u32(&mut hdr, "llama.context_length", 256);

        let mut data_blob = Vec::new();
        for (name, dims, vals) in &tensors {
            while !data_blob.len().is_multiple_of(32) {
                data_blob.push(0);
            }
            let rel_off = data_blob.len() as u64;
            w_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                hdr.extend_from_slice(&dim.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
            hdr.extend_from_slice(&rel_off.to_le_bytes());
            for &v in vals {
                data_blob.extend_from_slice(&v.to_le_bytes());
            }
        }
        while !hdr.len().is_multiple_of(32) {
            hdr.push(0);
        }
        let mut f = File::create(&path).expect("create gguf");
        f.write_all(&hdr).expect("write hdr");
        f.write_all(&data_blob).expect("write data");
        drop(f);

        let engine = OfloEngine::load_from_gguf(&path, &HardwareBudgetSpec::default(), &[])
            .expect("load real GGUF");
        assert!(engine.backend.backend_label().starts_with("oflo-gguf-"));

        // Run greedy decode twice and assert bit-exact repeatability after PagedKvPool rollback!
        let (toks1, logits1, _, _) = engine
            .generate_tokens_sync(1, &[1, 3, 5], 6, &SamplerConfig::greedy())
            .expect("gen 1");
        let (toks2, logits2, _, _) = engine
            .generate_tokens_sync(1, &[1, 3, 5], 6, &SamplerConfig::greedy())
            .expect("gen 2");
        assert_eq!(toks1, toks2);
        let (l_inf, cos) = compare_logits_parity(&logits1, &logits2);
        assert_eq!(l_inf, 0.0);
        assert!((cos - 1.0).abs() < 1e-12);
        assert!(logits1.iter().all(|v| v.is_finite()));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn live_rtx5080_cuda_kv_device_backend_and_hardware_detect() {
        let hw = HardwareBudgetSpec::detect_local();
        if !hw.has_cuda {
            return;
        }
        assert!(hw.total_vram_bytes >= 1024 * 1024 * 1024);
        let ctx = CudaContext::new(0).expect("CudaContext::new(0)");
        let kv_dev = Arc::new(CudaKvDeviceBackend::new(ctx));
        let cfg = PagedKvConfig {
            num_attn_layers: 2,
            n_kv_heads: 2,
            head_dim: 64,
            dtype: KvDtype::Fp16,
            max_pages: 4,
        };
        let mut pool = PagedKvPool::new(kv_dev, cfg).expect("GPU PagedKvPool alloc");
        let sid = SeqId(7);
        pool.create_sequence(sid).expect("create_sequence");
        pool.reserve_for_tokens(sid, 4, StreamHandle::DEFAULT)
            .expect("reserve");
        let k: Vec<f32> = (0..128).map(|i| (i as f32) * 0.01).collect();
        let v: Vec<f32> = (0..128).map(|i| -(i as f32) * 0.01).collect();
        pool.write_token_kv(sid, 0, 0, &k, &v, StreamHandle::DEFAULT)
            .expect("GPU write_token_kv");
        let (rk, rv) = pool.read_token_kv(sid, 0, 0).expect("GPU read_token_kv");
        for (a, b) in k.iter().zip(rk.iter()) {
            assert!((a - b).abs() <= 1e-2);
        }
        for (a, b) in v.iter().zip(rv.iter()) {
            assert!((a - b).abs() <= 1e-2);
        }

        // Verify live RTX 5080 sm_120a GEMV & batched GEMM match Zen 5 AVX-512 CPU bit-closely!
        if let Some(gpu) = CudaGpuRuntime::try_init(0, 256, 0) {
            if gpu.has_loaded_kernels() {
                let rows = 64usize;
                let cols = 256usize;
                let w_f32: Vec<f32> = (0..rows * cols)
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
                    .collect();
                let mut w_bytes = Vec::with_capacity(rows * cols * 4);
                for &val in &w_f32 {
                    w_bytes.extend_from_slice(&val.to_le_bytes());
                }
                let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).cos() * 0.5).collect();
                let mut y_gpu = vec![0.0_f32; rows];
                let mut y_cpu = vec![0.0_f32; rows];
                let ran_gpu = gpu
                    .try_gpu_gemv(
                        "test_gemv_w",
                        &w_bytes,
                        &x,
                        &mut y_gpu,
                        rows,
                        cols,
                        QuantFormat::F32,
                        WeightLayout::RawGguf,
                    )
                    .expect("try_gpu_gemv");
                assert!(ran_gpu, "expected live RTX 5080 fatbin GEMV execution");
                gemv_matrix(None, &w_bytes, &x, &mut y_cpu, rows, cols, QuantFormat::F32, WeightLayout::RawGguf);
                let (l_inf, cos) = compare_logits_parity(&y_gpu, &y_cpu);
                assert!(l_inf <= 1e-4 && cos >= 0.999999, "RTX 5080 vs Zen5 GEMV drift: l_inf={l_inf} cos={cos}");

                // Batched GEMM (M=4) parity check on RTX 5080
                let m = 4usize;
                let a: Vec<f32> = (0..m * cols).map(|i| ((i as f32) * 0.03).sin() * 0.4).collect();
                let mut c_gpu = vec![0.0_f32; m * rows];
                let ran_gemm = gpu
                    .try_gpu_gemm_batch(
                        "test_gemv_w",
                        &w_bytes,
                        &a,
                        &mut c_gpu,
                        m,
                        rows,
                        cols,
                        QuantFormat::F32,
                        WeightLayout::RawGguf,
                    )
                    .expect("try_gpu_gemm_batch");
                assert!(ran_gemm, "expected live RTX 5080 batched GEMM execution");
                for row_t in 0..m {
                    let mut c_cpu = vec![0.0_f32; rows];
                    gemv_matrix(
                        None,
                        &w_bytes,
                        &a[row_t * cols..(row_t + 1) * cols],
                        &mut c_cpu,
                        rows,
                        cols,
                        QuantFormat::F32,
                        WeightLayout::RawGguf,
                    );
                    let (li, cs) = compare_logits_parity(&c_gpu[row_t * rows..(row_t + 1) * rows], &c_cpu);
                    assert!(li <= 1e-4 && cs >= 0.999999, "batched GEMM row {row_t} drift: {li}");
                }
            }
        }
    }

    #[test]
    fn avx512_sigmoid_matches_exact_f32_within_1e6() {
        let xs: Vec<f32> = (-2000..=2000).map(|i| (i as f32) * 0.05).collect();
        let mut fast = vec![1.0_f32; xs.len()];
        mul_sigmoid_inplace_fast(&mut fast, &xs);
        let mut max_err = 0.0_f32;
        for (&x, &got) in xs.iter().zip(fast.iter()) {
            assert!(got.is_finite(), "non-finite sigmoid at x={x}: {got}");
            let exact = sigmoid_f32(x);
            max_err = max_err.max((got - exact).abs());
        }
        assert!(max_err < 1e-6, "AVX-512 sigmoid max_err={max_err} >= 1e-6");
    }

    #[test]
    fn host_ram_query_returns_sane_bytes() {
        let avail = query_host_available_ram_bytes();
        assert!(avail >= 256 * 1024 * 1024, "expected >= 256 MiB available RAM, got {avail}");
    }

    #[test]
    fn bounded_ple_conv_ring_matches_unbounded_dilated_conv1d() {
        let d = 16usize;
        let k_sz = 4usize;
        let dilation = 3usize;
        let max_keep = (k_sz - 1) * dilation + 1; // 10 frames
        let mut ring: (usize, VecDeque<Vec<f32>>) = (0, VecDeque::with_capacity(max_keep + 2));
        let mut full: Vec<Vec<f32>> = Vec::new();
        let w: Vec<f32> = (0..d * k_sz).map(|i| ((i as f32) * 0.13).sin()).collect();

        for pos in 0..80usize {
            let cur: Vec<f32> = (0..d).map(|c| ((pos * d + c) as f32 * 0.07).cos()).collect();
            full.push(cur.clone());
            // Bounded ring maintenance matching `forward_layers_batch`
            if pos < ring.0 {
                ring.0 = pos;
                ring.1.clear();
            } else if pos <= ring.0 + ring.1.len() {
                ring.1.truncate(pos - ring.0);
            } else {
                ring.0 = pos;
                ring.1.clear();
            }
            ring.1.push_back(cur);
            while ring.1.len() > max_keep {
                ring.1.pop_front();
                ring.0 += 1;
            }
            assert!(ring.1.len() <= max_keep);

            for c in 0..d {
                let mut acc_ring = 0.0_f32;
                let mut acc_full = 0.0_f32;
                for k in 0..k_sz {
                    let lag = (k_sz - 1 - k) * dilation;
                    if let Some(src_pos) = pos.checked_sub(lag) {
                        acc_full += full[src_pos][c] * w[c * k_sz + k];
                        if src_pos >= ring.0 && src_pos < ring.0 + ring.1.len() {
                            acc_ring += ring.1[src_pos - ring.0][c] * w[c * k_sz + k];
                        }
                    }
                }
                assert!(
                    (acc_ring - acc_full).abs() == 0.0,
                    "ring vs full dilated conv mismatch at pos={pos}, c={c}: {acc_ring} vs {acc_full}"
                );
            }
        }
    }
}
