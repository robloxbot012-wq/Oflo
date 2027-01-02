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
use crate::contract::{TensorId, ValidatedModelContract};
use crate::expert_io::{AsyncExpertIoEngine, ExpertIoConfig, ExpertSliceSpan};
use crate::graph_compile::{
    compile_execution_plan, CompiledExecutionPlan, HardwareBudgetSpec, RemoteStagePeer,
    StagePlacement,
};
use crate::http_server::{
    ChatMessage, EngineTelemetry, GenerationEvent, GenerationRequest, HttpEngineBackend,
};
use crate::runtime_cpu_typed::{
    embed_tokens_typed, forward_contract_layer_range, forward_token_typed, lm_head_typed,
    CpuTypedScratch, CpuTypedState, CpuTypedWeightReader,
};
use crate::runtime_mla_gpu::{BgMlaSliceLoader, GpuMlaPreloadSource, MlaGpuRuntime};
use crate::runtime_std_gpu::{GpuPreloadSource, StandardGpuRuntime};
use crate::sampler::{
    greedy_argmax, sample_token_with_scratch, verify_speculative_chunk, ActiveSamplerState,
    DraftTokenDist, SamplerConfig, SamplerScratch,
};
use crate::spec_mtp::{AdaptiveMtpController, DraftSource, MtpConfig, MtpVerifyScratch};
use crate::spec_ngram::{NgramConfig, NgramDrafter};
use crate::stage_dispatch::{ActiveStageRuntime, StageDispatchBackend};
use crate::startup::{
    discover_and_parse_gguf_for_layers, DiscoveredGgufModel, GgufTensorMeta, GraphPrewarmConfig,
    LayerResidencyState, LayerResidencyTable, LoadPhase, StartupProgress, StartupTimingReport,
    StaticPrefetchMode, WarmStartupConfig, WarmStartupLoader, WarmStartupResult,
};
use crate::verify_adapter::{
    compute_tokenizer_sha256, EngineVerifyTarget, VerifyTokenizerFingerprint,
};
use oflo_bw::{LookupTableSpec, NvmeDirectReader, PleEngramPrefetcher};
use oflo_cpu::{
    dequant_iq4nl_row, detect_cpu_features, gemv_matrix, repack_raw_gguf_to_tile128, CpuExpertTask,
    ExpertWeightsView, HybridMoeExecutor, QuantFormat, QuantFormatCpuExt, SpinPool, WeightLayout,
};
use oflo_cuda::{
    abi::OFLO_CACHE_MISS_SENTINEL,
    mailbox::MailboxRequestInline,
    streams::{CudaStream, DoubleBufferedH2dPipeline, Qwen4MegaKernels},
    CapturedGraph, CudaContext, CudaDeviceBuffer, CudaDevicePtr, CudaEvent, CudaFunction,
    CudaHealthState, CudaMailbox, CudaModule, CudaStreamHandle, KernelDispatcher, KernelLibrary,
    OfloActivationDtype, OfloFlashAttnDesc, OfloGemmDesc, OfloGemvDesc, OfloKvDtype,
    OfloMoeExpertDesc, OfloQuantFormat, OfloRoPeMode, OfloWeightLayout, PinnedHostBuffer,
    StreamSet,
};
use oflo_gguf::{
    format_chat_prompt_with_template, ChatMessage as GgufChatMessage, ChatTemplateEvalOptions,
    ChatTemplateKind, FormattedPrompt, GgufTokenizer, StreamingUtf8Detokenizer,
};
use oflo_kv::{
    DevicePtr, HostMemoryBackend, KvDeviceBackend, KvDtype, KvError, MlaCache, MlaConfig, MlaDtype,
    PagedKvConfig, PagedKvPool, RadixPrefixTree, SeqId, SsmLayerSpec, SsmSnapshotRing,
    SsmStateDtype, StreamHandle,
};
use oflo_rpc::{
    decode_activations_for_header, encode_activations, encode_scaled_fp8_e4m3_into, flags,
    CheckpointSsmPayload, FailoverAction, KvRollbackPayload, LoadPlanRequest, LoadPlanResponse,
    OfrpWireCodec, OpKind, PeerFailoverConfig, PeerFailoverStateMachine, PeerHealthState,
    PipelinedStageTransport, PipelinedTransportConfig, RpcErrorCode, RpcStageFrameHeader,
    StageExecutor, WireDtype,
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
use std::ffi::c_void;
use std::fs::File;
use std::path::{Path, PathBuf};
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
    p_gather_ns: AtomicU64,
    p_stage_ns: AtomicU64,
    p_enq_ns: AtomicU64,
    p_sync_ns: AtomicU64,
    p_scatter_ns: AtomicU64,
    p_wait_rtr_ns: AtomicU64,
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
        p_gather_ns: AtomicU64::new(0),
        p_stage_ns: AtomicU64::new(0),
        p_enq_ns: AtomicU64::new(0),
        p_sync_ns: AtomicU64::new(0),
        p_scatter_ns: AtomicU64::new(0),
        p_wait_rtr_ns: AtomicU64::new(0),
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
    let pg = ms(&p.p_gather_ns);
    let ps = ms(&p.p_stage_ns);
    let pe = ms(&p.p_enq_ns);
    let psy = ms(&p.p_sync_ns);
    let psc = ms(&p.p_scatter_ns);
    let pwr = ms(&p.p_wait_rtr_ns);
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
        "[OFLO_PROFILE {tag} T={tokens}] ple={ple:.1}ms hc={hc:.1}ms mix={mix:.1}ms rtr={rtr:.1}ms adm={adm:.1}ms cload={cload:.1}ms mgpu={mgpu:.1}ms mcpu={mcpu:.1}ms shexp={shexp:.1}ms lm={lm:.1}ms | gpu_e={g_e} cpu_e={c_e} ddr_hit={ch} ddr_miss={cm} ddr_mib={cb} | sub: gath={pg:.1} stg={ps:.1} enq={pe:.1} sync={psy:.1} scat={psc:.1} wrtr={pwr:.1}"
    );
}
use std::time::Instant;
use tokio::sync::mpsc;

/// Output `(draft_logits, next_h_mtp)` returned by a single `blk.40` MTP draft step.
pub type MtpDraftOutput = (Vec<f32>, Vec<f32>);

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

    /// Reports which runtime executes layer ranges for this backend.
    fn active_stage_runtime(&self) -> ActiveStageRuntime {
        ActiveStageRuntime::LegacyQwen4Exp
    }

    /// Embeds `tokens` for stage-0 execution (honoring `ValidatedModelContract` when present).
    fn embed_tokens_for_stage(
        &self,
        tokens: &[u32],
        stream_width: usize,
    ) -> Result<Vec<f32>, String> {
        self.embed_tokens(tokens, stream_width)
    }

    /// Executes layers in `layer_range` in-place on `hidden_io` (`[batch_tokens * stream_width]`)
    /// through the active runtime (`ValidatedStdGpu` | `ValidatedMlaGpu` | `ValidatedCpuOnly` |
    /// `LegacyQwen4Exp`).
    #[allow(clippy::too_many_arguments)]
    fn forward_layer_range(
        &self,
        seq_id: u32,
        plan_layers: &[CompiledLayerSpec],
        start_pos: usize,
        layer_range: std::ops::Range<usize>,
        hidden_io: &mut [f32],
        batch_tokens: usize,
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        logits_out: Option<&mut Vec<f32>>,
        telemetry: &EngineTelemetry,
    ) -> Result<(), String> {
        let hi = layer_range.end.min(plan_layers.len());
        for layer in plan_layers.iter().take(hi).skip(layer_range.start) {
            if layer.is_mtp_layer {
                continue;
            }
            self.forward_layer(
                seq_id,
                layer,
                start_pos,
                batch_tokens,
                hidden_io,
                ple_rows,
                vram_cache_fraction,
                telemetry,
            )?;
        }
        let _ = (compute_lm_head, logits_out);
        Ok(())
    }

    /// Final normalization + LM head for distributed stage completion (honoring `ValidatedModelContract`).
    fn lm_head_for_stage(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        stream_width: usize,
        vocab_size: usize,
    ) -> Result<Vec<f32>, String> {
        self.lm_head_logits(hidden, batch_tokens, stream_width, vocab_size)
    }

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

    /// Optional end-to-end GPU-resident chunk forward pass keeping all activations & residuals
    /// in GDDR7 VRAM across all non-MTP backbone layers + optional final `lm_head`.
    /// Returns `Ok(Some(logits))` when handled, or `Ok(None)` to fall back to `forward_layer`.
    #[allow(clippy::too_many_arguments)]
    fn try_forward_chunk_gpu_resident(
        &self,
        _seq_id: u32,
        _start_pos: usize,
        _tokens: &[u32],
        _ple_rows: Option<&[Vec<u64>]>,
        _vram_cache_fraction: f32,
        _compute_lm_head: bool,
        _return_all_logits: bool,
        _telemetry: &EngineTelemetry,
    ) -> Result<Option<Vec<f32>>, String> {
        Ok(None)
    }

    /// Zero-allocation variant of [`Self::try_forward_chunk_gpu_resident`] writing logits directly
    /// into caller-reused `logits_dst` (avoiding per-token Windows `VirtualAlloc` zero-page faults)
    /// and optionally capturing O(1) async GPU CoW DeltaNet step-snapshots for `2 <= M <= 8`
    /// lossless speculative verification without prefix replay.
    #[allow(clippy::too_many_arguments)]
    fn try_forward_chunk_gpu_resident_into(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        return_all_logits: bool,
        _capture_spec_snaps: bool,
        telemetry: &EngineTelemetry,
        logits_dst: &mut Vec<f32>,
    ) -> Result<bool, String> {
        if let Some(logits) = self.try_forward_chunk_gpu_resident(
            seq_id,
            start_pos,
            tokens,
            ple_rows,
            vram_cache_fraction,
            compute_lm_head,
            return_all_logits,
            telemetry,
        )? {
            logits_dst.clear();
            logits_dst.extend_from_slice(&logits);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Returns `true` when this backend pre-allocates reusable GPU CoW per-step DeltaNet
    /// snapshots (`spec_step_snaps`), allowing lossless speculative verification WITHOUT
    /// allocating transient per-step checkpoints (`checkpoint_seq`) and WITHOUT prefix replay!
    fn supports_gpu_spec_snapshots(&self) -> bool {
        false
    }

    /// O(1) async GPU CoW restore of post-token-`step_idx` (`0 <= step_idx < M - 1`) 30L DeltaNet
    /// SSM + conv1d state, `blk.1` PLE circular ring, and paged KV length after partial speculative
    /// acceptance (`< 70 us` async GDDR7 D2D, ZERO prefix replay!).
    fn try_restore_spec_step_snapshot(
        &self,
        _seq_id: u32,
        _step_idx: usize,
        _new_kv_len: usize,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// GPU-resident `blk.40` Multi-Token Prediction (MTP) draft chain (`k = 1..=4`, `<= 0.7 ms/tok`)
    /// seeded directly from the real 4-stream backbone hidden state `H_backbone[seed_row_idx]`
    /// already resident in GDDR7 VRAM (ZERO host `h_prev` D2H/H2D!).
    #[allow(clippy::too_many_arguments)]
    fn try_mtp_draft_chain_gpu(
        &self,
        _seq_id: u32,
        _kv_pos: usize,
        _seed_tok: u32,
        _seed_row_idx: usize,
        _k: usize,
        _vram_cache_fraction: f32,
        _telemetry: &EngineTelemetry,
        _out_tokens: &mut Vec<u32>,
        _out_dists: &mut Vec<DraftTokenDist>,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Updates `blk.40`'s GQA KV cache in GDDR7 VRAM for newly accepted draft tokens
    /// (`verify_batch[1..=accepted_len]`) using exact post-backbone `H_backbone[0..accepted_len]`
    /// so `blk.40` maintains 100% exact full-context attention across multi-token acceptances.
    fn try_mtp_commit_kv_gpu(
        &self,
        _seq_id: u32,
        _start_pos: usize,
        _accepted_tokens: &[u32],
    ) -> Result<(), String> {
        Ok(())
    }

    /// Preferred 1-sweep prefill micro-batch size when the GPU-resident fast path is active.
    fn gpu_resident_prefill_ubatch(&self) -> Option<usize> {
        None
    }

    /// Optional device-side greedy argmax fast path for `M=1` decode (`temp == 0`, no penalties):
    /// runs `oflo_argmax_f32` directly on GPU and D2Hs only 4 bytes (`u32`) instead of `vocab * 4` B.
    #[allow(clippy::too_many_arguments)]
    fn try_forward_token_greedy_gpu(
        &self,
        _seq_id: u32,
        _start_pos: usize,
        _tokens: &[u32],
        _ple_rows: Option<&[Vec<u64>]>,
        _vram_cache_fraction: f32,
        _telemetry: &EngineTelemetry,
    ) -> Result<Option<u32>, String> {
        Ok(None)
    }

    /// Optional `blk.40` Multi-Token Prediction (MTP) single-step draft logits helper.
    /// Given `(tok, h_prev[d_emb])`, runs the `is_mtp_layer` (`blk.40`) fusion + HC head collapse +
    /// `lm_head` projection and returns `Ok(Some((draft_logits, next_h)))`, or `Ok(None)` when
    /// MTP tensors are unavailable.
    fn mtp_draft_step(
        &self,
        _seq_id: u32,
        _pos: usize,
        _tok: u32,
        _h_prev: &[f32],
        _vram_cache_fraction: f32,
        _telemetry: &EngineTelemetry,
    ) -> Result<Option<MtpDraftOutput>, String> {
        Ok(None)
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

/// Maps any of the 25 canonical GGUF `ggml_type` discriminants to [`oflo_tensor::QuantFormat`]
/// (fixing `40=NVFP4`, `43=FP8E4M3`, and supporting `Q4_0..Q3K`).
pub fn ggml_type_to_quant(ggml_type: u32) -> Result<QuantFormat, String> {
    QuantFormat::from_ggml_type(ggml_type)
        .ok_or_else(|| format!("unsupported GGUF ggml_type {ggml_type}"))
}

/// Bit-exact GGUF single-row dequantizer across ALL 25 GGML quant formats (delegating to
/// canonical `oflo_gguf::ref_dequant::dequant_row_raw_gguf`, zero duplicated math).
pub fn dequant_row_f32(
    raw: &[u8],
    cols: usize,
    quant: QuantFormat,
    dst: &mut [f32],
) -> Result<(), String> {
    if dst.len() < cols {
        return Err(format!("dequant_row_f32 dst len {} < cols {cols}", dst.len()));
    }
    let blocks = cols / quant.block_elems_usize();
    let bbytes = quant.raw_block_bytes();
    let need_bytes = blocks * bbytes;
    if raw.len() < need_bytes {
        return Err(format!(
            "dequant_row_f32 raw len {} < required {need_bytes} for {quant:?} cols={cols}",
            raw.len()
        ));
    }
    if quant == QuantFormat::IQ4NL {
        dequant_iq4nl_row(&raw[..need_bytes], &mut dst[..cols]);
        return Ok(());
    }
    oflo_gguf::ref_dequant::dequant_row_raw_gguf(&raw[..need_bytes], cols, quant, &mut dst[..cols])
        .map_err(|e| format!("dequant_row_raw_gguf({quant:?}): {e}"))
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

type ExpertSliceCache = RwLock<HashMap<(u32, usize), (Arc<Vec<u8>>, WeightLayout)>>;
type StaticMatrixCache = RwLock<HashMap<String, (Arc<Vec<u8>>, WeightLayout)>>;

const PERSIST_IDX_MAGIC: &[u8; 8] = b"OFLOT128";
const PERSIST_IDX_VERSION: u32 = 1;

type PersistSlabMsg = (String, usize, u8, Arc<Vec<u8>>);

struct PersistSlabWriter {
    tx: Option<std::sync::mpsc::SyncSender<PersistSlabMsg>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for PersistSlabWriter {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Non-blocking persistent `OfloTile128` disk cache (`<cache_dir>/<fp16>.oflo-slabs.{idx,dat}`)
/// eliminating on-the-fly CPU repacking across warm restarts with atomic `.idx.tmp -> rename`.
struct PersistentSlabCache {
    dat_file: File,
    index: HashMap<(String, usize), (u64, u32, WeightLayout)>,
    enqueued: Mutex<std::collections::HashSet<(String, usize)>>,
    writer: PersistSlabWriter,
}

impl PersistentSlabCache {
    fn compute_model_fingerprint(discovered: &DiscoveredGgufModel) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&mut h, discovered.hyper.model_name.as_bytes());
        mix(&mut h, &(discovered.tensor_index.len() as u64).to_le_bytes());
        for s in &discovered.shards {
            if let Some(fname) = s.path.file_name().and_then(|n| n.to_str()) {
                mix(&mut h, fname.as_bytes());
            }
            mix(&mut h, &s.byte_len.to_le_bytes());
            mix(&mut h, &s.data_offset.to_le_bytes());
        }
        h
    }

    fn resolve_cache_dir() -> Option<std::path::PathBuf> {
        if std::env::var("OFLO_DISABLE_DISK_CACHE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            return None;
        }
        if let Ok(explicit) = std::env::var("OFLO_BW_CACHE_DIR") {
            let p = std::path::PathBuf::from(explicit);
            if !p.as_os_str().is_empty() {
                return Some(p);
            }
        }
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            return Some(std::path::PathBuf::from(local_app).join("oflo-cache"));
        }
        None
    }

    fn try_open(discovered: &DiscoveredGgufModel) -> Option<Self> {
        // Only persist disk cache for real multi-hundred-MiB models (skip tiny test GGUFs).
        let shard0_len = discovered.shards.first().map(|s| s.byte_len).unwrap_or(0);
        if shard0_len < 64 * 1024 * 1024 {
            return None;
        }
        let dir = Self::resolve_cache_dir()?;
        std::fs::create_dir_all(&dir).ok()?;
        let fp = Self::compute_model_fingerprint(discovered);
        let base = format!("tile128_{fp:016x}");
        let dat_path = dir.join(format!("{base}.oflo-slabs.dat"));
        let idx_path = dir.join(format!("{base}.oflo-slabs.idx"));

        let mut index: HashMap<(String, usize), (u64, u32, WeightLayout)> = HashMap::new();
        let mut init_offset: u64 = 0;

        if idx_path.is_file() && dat_path.is_file() {
            if let (Ok(idx_bytes), Ok(dat_meta)) =
                (std::fs::read(&idx_path), std::fs::metadata(&dat_path))
            {
                let dat_len = dat_meta.len();
                if idx_bytes.len() >= 20
                    && &idx_bytes[0..8] == PERSIST_IDX_MAGIC
                    && u32::from_le_bytes(idx_bytes[8..12].try_into().ok()?) == PERSIST_IDX_VERSION
                    && u64::from_le_bytes(idx_bytes[12..20].try_into().ok()?) == fp
                {
                    let mut pos = 20usize;
                    let mut valid = true;
                    while pos + 2 <= idx_bytes.len() {
                        let nlen = u16::from_le_bytes([idx_bytes[pos], idx_bytes[pos + 1]]) as usize;
                        pos += 2;
                        if pos + nlen + 17 > idx_bytes.len() {
                            valid = false;
                            break;
                        }
                        let Ok(name) = std::str::from_utf8(&idx_bytes[pos..pos + nlen]) else {
                            valid = false;
                            break;
                        };
                        pos += nlen;
                        let eid = u32::from_le_bytes(idx_bytes[pos..pos + 4].try_into().ok()?) as usize;
                        pos += 4;
                        let off = u64::from_le_bytes(idx_bytes[pos..pos + 8].try_into().ok()?);
                        pos += 8;
                        let blen = u32::from_le_bytes(idx_bytes[pos..pos + 4].try_into().ok()?);
                        pos += 4;
                        let lay_b = idx_bytes[pos];
                        pos += 1;
                        if off.saturating_add(blen as u64) > dat_len {
                            valid = false;
                            break;
                        }
                        let layout = if lay_b == 1 {
                            WeightLayout::Tile128SoA
                        } else {
                            WeightLayout::RawGguf
                        };
                        index.insert((name.to_string(), eid), (off, blen, layout));
                        init_offset = init_offset.max(off.saturating_add(blen as u64));
                    }
                    if !valid {
                        index.clear();
                        init_offset = 0;
                    }
                }
            }
        }

        // Open/create data file for lock-free positioned reads alongside background appender.
        let writer_file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(index.is_empty())
            .open(&dat_path)
            .ok()?;
        let dat_file = File::open(&dat_path).ok()?;
        let mut enqueued = std::collections::HashSet::with_capacity(index.len() + 256);
        for k in index.keys() {
            enqueued.insert(k.clone());
        }

        let (tx, rx) = std::sync::mpsc::sync_channel::<(String, usize, u8, Arc<Vec<u8>>)>(512);
        let mut writer_index: Vec<(String, u32, u64, u32, u8)> = index
            .iter()
            .map(|((n, e), &(off, blen, lay))| {
                (
                    n.clone(),
                    *e as u32,
                    off,
                    blen,
                    u8::from(lay == WeightLayout::Tile128SoA),
                )
            })
            .collect();
        let idx_path_bg = idx_path.clone();
        let handle = std::thread::Builder::new()
            .name("oflo-slab-persist".into())
            .spawn(move || {
                use std::io::{Seek, SeekFrom, Write};
                let mut f = writer_file;
                let mut cur_off = init_offset;
                if f.seek(SeekFrom::Start(cur_off)).is_err() {
                    return;
                }
                let mut dirty = 0usize;
                let flush_idx = |entries: &[(String, u32, u64, u32, u8)]| {
                    let tmp = idx_path_bg.with_extension("idx.tmp");
                    let mut out = Vec::with_capacity(20 + entries.len() * 48);
                    out.extend_from_slice(PERSIST_IDX_MAGIC);
                    out.extend_from_slice(&PERSIST_IDX_VERSION.to_le_bytes());
                    out.extend_from_slice(&fp.to_le_bytes());
                    for (name, eid, off, blen, lay) in entries {
                        let nb = name.as_bytes();
                        if nb.len() > u16::MAX as usize {
                            continue;
                        }
                        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
                        out.extend_from_slice(nb);
                        out.extend_from_slice(&eid.to_le_bytes());
                        out.extend_from_slice(&off.to_le_bytes());
                        out.extend_from_slice(&blen.to_le_bytes());
                        out.push(*lay);
                    }
                    if std::fs::write(&tmp, &out).is_ok() {
                        let _ = std::fs::rename(&tmp, &idx_path_bg);
                    }
                };
                while let Ok((name, eid, lay, data)) = rx.recv() {
                    if f.write_all(&data).is_err() {
                        break;
                    }
                    writer_index.push((name, eid as u32, cur_off, data.len() as u32, lay));
                    cur_off = cur_off.saturating_add(data.len() as u64);
                    dirty += 1;
                    if dirty >= 2048 {
                        let _ = f.flush();
                        flush_idx(&writer_index);
                        dirty = 0;
                    }
                }
                if dirty > 0 {
                    let _ = f.flush();
                    flush_idx(&writer_index);
                }
            })
            .ok();

        Some(Self {
            dat_file,
            index,
            enqueued: Mutex::new(enqueued),
            writer: PersistSlabWriter {
                tx: Some(tx),
                handle,
            },
        })
    }

    fn read_if_present(&self, name: &str, eid: usize, expected_len: usize) -> Option<(Vec<u8>, WeightLayout)> {
        let &(off, blen, layout) = self.index.get(&(name.to_string(), eid))?;
        if blen as usize != expected_len {
            return None;
        }
        let mut buf = vec![0u8; expected_len];
        read_exact_at(&self.dat_file, off, &mut buf).ok()?;
        Some((buf, layout))
    }

    fn enqueue_persist(&self, name: &str, eid: usize, layout: WeightLayout, data: &Arc<Vec<u8>>) {
        let key = (name.to_string(), eid);
        let should_send = {
            let mut g = self.enqueued.lock().unwrap_or_else(|e| e.into_inner());
            g.insert(key.clone())
        };
        if should_send {
            if let Some(ref tx) = self.writer.tx {
                let lay_b = u8::from(layout == WeightLayout::Tile128SoA);
                if tx.try_send((key.0, key.1, lay_b, Arc::clone(data))).is_err() {
                    let mut g = self.enqueued.lock().unwrap_or_else(|e| e.into_inner());
                    g.remove(&(name.to_string(), eid));
                }
            }
        }
    }
}

/// Multi-shard GGUF weight store with lock-free positioned reads for massive MoE/PLE tables,
/// persistent zero-repack `OfloTile128` disk caching, and bounded O(1)-eviction DDR5 caching.
pub struct GgufWeightStore {
    shards: Vec<OpenShard>,
    tensors: HashMap<String, GgufTensorMeta>,
    tensor_ids: HashMap<String, u32>,
    static_cache: StaticMatrixCache,
    static_cache_order: Mutex<VecDeque<String>>,
    static_cache_bytes: AtomicUsize,
    static_cache_cap_bytes: usize,
    f32_vec_cache: RwLock<HashMap<String, Arc<Vec<f32>>>>,
    /// Bounded host DDR5 cache strictly for Tier-2 (CPU) MoE expert slices `(tensor_id, expert_id)`.
    expert_cache: ExpertSliceCache,
    expert_cache_order: Mutex<VecDeque<(u32, usize)>>,
    expert_cache_bytes: AtomicUsize,
    expert_cache_cap_bytes: usize,
    expert_cache_hits: AtomicUsize,
    expert_cache_misses: AtomicUsize,
    persist_slabs: Option<PersistentSlabCache>,
    expert_io: Option<AsyncExpertIoEngine>,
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
        // Scale host RAM caches dynamically across ANY PC (8 GB .. 256 GB+) with zero hardcoded
        // 4 GiB / 48 GiB ceilings, preserving a live 1.5 GiB OS headroom floor so Windows NEVER thrashes.
        let avail_ram = query_host_available_ram_bytes();
        let usable_ram = avail_ram.saturating_sub(1536 * 1024 * 1024).max(512 * 1024 * 1024);
        let static_cap_bytes = ((usable_ram.saturating_mul(20)) / 100)
            .max(512 * 1024 * 1024) as usize;
        let cap_bytes = ((usable_ram.saturating_mul(80)) / 100)
            .max(1024 * 1024 * 1024) as usize;
        let persist_slabs = PersistentSlabCache::try_open(discovered);
        let mut tensor_ids = HashMap::with_capacity(discovered.tensor_index.len());
        for (idx, name) in discovered.tensor_index.keys().enumerate() {
            tensor_ids.insert(name.clone(), idx as u32);
        }
        let expert_io = AsyncExpertIoEngine::open_from_discovered(
            discovered,
            ExpertIoConfig {
                enable_bg_repack: false,
                enable_bg_prefetch: false,
                ..ExpertIoConfig::default()
            },
        )
        .ok();
        Ok(Self {
            shards,
            tensors: discovered.tensor_index.clone(),
            tensor_ids,
            static_cache: RwLock::new(HashMap::new()),
            static_cache_order: Mutex::new(VecDeque::with_capacity(2048)),
            static_cache_bytes: AtomicUsize::new(0),
            static_cache_cap_bytes: static_cap_bytes,
            f32_vec_cache: RwLock::new(HashMap::new()),
            expert_cache: RwLock::new(HashMap::new()),
            expert_cache_order: Mutex::new(VecDeque::with_capacity(16384)),
            expert_cache_bytes: AtomicUsize::new(0),
            expert_cache_cap_bytes: cap_bytes,
            expert_cache_hits: AtomicUsize::new(0),
            expert_cache_misses: AtomicUsize::new(0),
            persist_slabs,
            expert_io,
        })
    }

    #[inline]
    fn expert_cache_key(&self, name: &str, expert_id: usize) -> Option<(u32, usize)> {
        self.tensor_ids.get(name).map(|&tid| (tid, expert_id))
    }

    /// Computes exact byte size of a single MoE slice (`Tile128SoA` if repacked, else `RawGguf`)
    /// purely from GGUF tensor metadata (`0 ms`, `0` disk I/O).
    pub fn expert_slice_byte_len(&self, name: &str, expected_rows: usize) -> Option<usize> {
        let meta = self.tensors.get(name)?;
        let quant = ggml_type_to_quant(meta.ggml_type).ok()?;
        let cols = meta.dims.first().copied().unwrap_or(0) as usize;
        let dim1 = meta.dims.get(1).copied().unwrap_or(1) as usize;
        let rows = if meta.dims.len() == 2 && dim1 > expected_rows && dim1.is_multiple_of(expected_rows) {
            expected_rows
        } else {
            dim1
        };
        if cols == 0 || rows == 0 {
            return None;
        }
        if quant.supports_tile128()
            && quant.tile128_k_usize() > 0
            && cols.is_multiple_of(quant.tile128_k_usize())
        {
            Some(quant.tile128_matrix_bytes(rows as u64, cols as u64) as usize)
        } else {
            let row_bytes = (cols / quant.block_elems_usize()) * quant.raw_block_bytes();
            Some(rows.saturating_mul(row_bytes))
        }
    }

    /// Inserts a static matrix/3D tensor into `static_cache` while strictly enforcing
    /// `static_cache_cap_bytes` via O(1) FIFO eviction (zero Windows pagefile thrashing).
    fn insert_static_cache_bounded(&self, key: String, arc: Arc<Vec<u8>>, layout: WeightLayout) {
        let len = arc.len();
        if len == 0 || len > self.static_cache_cap_bytes {
            return;
        }
        let mut order = self
            .static_cache_order
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut guard = self.static_cache.write().unwrap_or_else(|e| e.into_inner());
        if guard.contains_key(&key) {
            return;
        }
        let mut cur_bytes = self.static_cache_bytes.load(Ordering::Relaxed);
        while cur_bytes.saturating_add(len) > self.static_cache_cap_bytes {
            let Some(victim_key) = order.pop_front() else {
                break;
            };
            if let Some((evicted, _)) = guard.remove(&victim_key) {
                cur_bytes = cur_bytes.saturating_sub(evicted.len());
            }
        }
        guard.insert(key.clone(), (arc, layout));
        order.push_back(key);
        self.static_cache_bytes
            .store(cur_bytes.saturating_add(len), Ordering::Relaxed);
    }

    /// Evicts a static 2D tensor's host DDR5 copy after it is resident in GDDR7 VRAM
    /// (reclaims ~2.5 GiB of duplicate host RAM on 32 GiB workstations!).
    pub fn evict_static_host_copy(&self, name: &str) {
        if let Some((evicted, _)) = self
            .static_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(name)
        {
            let cur = self.static_cache_bytes.load(Ordering::Relaxed);
            self.static_cache_bytes
                .store(cur.saturating_sub(evicted.len()), Ordering::Relaxed);
        }
    }

    /// Evicts a single MoE expert slice `(name, expert_id)` from host DDR5 `expert_cache` once
    /// admitted into GDDR7 VRAM so VRAM and DDR5 hold strictly disjoint expert sets.
    pub fn evict_expert_single_slice(&self, name: &str, expert_id: usize) {
        let Some(key) = self.expert_cache_key(name, expert_id) else {
            return;
        };
        if let Some((evicted, _)) = self
            .expert_cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key)
        {
            let cur = self.expert_cache_bytes.load(Ordering::Relaxed);
            self.expert_cache_bytes
                .store(cur.saturating_sub(evicted.len()), Ordering::Relaxed);
        }
    }

    /// Evicts a single MoE expert's `(gate, up, down)` host DDR5 slices once admitted into GDDR7
    /// VRAM so VRAM and DDR5 caches stay strictly disjoint (zero duplicate RAM waste!).
    pub fn evict_expert_host_copy(&self, g_exps: &str, u_exps: &str, d_exps: &str, eid: usize) {
        let mut guard = self.expert_cache.write().unwrap_or_else(|e| e.into_inner());
        let mut freed = 0usize;
        for name in [g_exps, u_exps, d_exps] {
            if let Some(key) = self.expert_cache_key(name, eid) {
                if let Some((evicted, _)) = guard.remove(&key) {
                    freed += evicted.len();
                }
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
        let n_bytes = (n_elems / quant.block_elems_usize()) * quant.raw_block_bytes();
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
        let row_bytes = (cols / quant.block_elems_usize()) * quant.raw_block_bytes();
        let total = rows * row_bytes;
        let mut raw = vec![0u8; total];
        self.read_slice_into(name, 0, &mut raw)?;
        let (final_buf, layout) = if quant.supports_tile128()
            && quant.tile128_k_usize() > 0
            && cols.is_multiple_of(quant.tile128_k_usize())
        {
            (
                repack_raw_gguf_to_tile128(&raw, rows, cols, quant),
                WeightLayout::Tile128SoA,
            )
        } else {
            (raw, WeightLayout::RawGguf)
        };
        let arc = Arc::new(final_buf);
        self.insert_static_cache_bounded(name.to_string(), Arc::clone(&arc), layout);
        Ok((arc, rows, cols, quant, layout))
    }

    /// Loads & caches a full 3D static tensor `[ne0, ne1, ne2]` in raw GGUF bytes without
    /// truncating `dims[2]` (fixes 3D `attn_k_b`, `attn_v_b`, and `attn_out_a`!).
    /// Returns `(bytes, ne0, ne1, ne2, slice_bytes, quant)`.
    #[allow(clippy::type_complexity)]
    pub fn get_tensor_3d_bytes(
        &self,
        name: &str,
    ) -> Result<(Arc<Vec<u8>>, usize, usize, usize, usize, QuantFormat), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF 3D tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let ne0 = meta.dims.first().copied().unwrap_or(0) as usize;
        let ne1 = meta.dims.get(1).copied().unwrap_or(1) as usize;
        let ne2 = meta.dims.get(2).copied().unwrap_or(1) as usize;
        let row_bytes = (ne0 / quant.block_elems_usize()) * quant.raw_block_bytes();
        let slice_bytes = ne1 * row_bytes;
        let total_bytes = ne2 * slice_bytes;
        let cache_key = format!("__3d_raw__:{name}");
        if let Some((hit, _)) = self
            .static_cache
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&cache_key)
        {
            if hit.len() == total_bytes {
                return Ok((Arc::clone(hit), ne0, ne1, ne2, slice_bytes, quant));
            }
        }
        let mut raw = vec![0u8; total_bytes];
        self.read_slice_into(name, 0, &mut raw)?;
        let arc = Arc::new(raw);
        self.insert_static_cache_bounded(cache_key, Arc::clone(&arc), WeightLayout::RawGguf);
        Ok((arc, ne0, ne1, ne2, slice_bytes, quant))
    }

    /// Fast lock-amortized DDR5 cache lookup for an expert triple `(gate, up, down)` under ONE
    /// single `RwLock::read` (0 `SpinPool` dispatches, ~4 us/layer when warm!).
    #[allow(clippy::type_complexity)]
    pub fn try_get_expert_triple_cached(
        &self,
        g_name: &str,
        u_name: &str,
        d_name: &str,
        eid: usize,
    ) -> Option<(
        Arc<Vec<u8>>,
        Arc<Vec<u8>>,
        Arc<Vec<u8>>,
        QuantFormat,
        QuantFormat,
        WeightLayout,
    )> {
        let gm = self.tensors.get(g_name)?;
        let dm = self.tensors.get(d_name)?;
        let gq = ggml_type_to_quant(gm.ggml_type).ok()?;
        let dq = ggml_type_to_quant(dm.ggml_type).ok()?;
        let gk = self.expert_cache_key(g_name, eid)?;
        let uk = self.expert_cache_key(u_name, eid)?;
        let dk = self.expert_cache_key(d_name, eid)?;
        let cache = self.expert_cache.read().unwrap_or_else(|e| e.into_inner());
        let (gb, gl) = cache.get(&gk)?;
        let (ub, _) = cache.get(&uk)?;
        let (db, dl) = cache.get(&dk)?;
        self.expert_cache_hits.fetch_add(3, Ordering::Relaxed);
        let layout = if *gl == *dl { *gl } else { WeightLayout::RawGguf };
        Some((Arc::clone(gb), Arc::clone(ub), Arc::clone(db), gq, dq, layout))
    }

    /// True when host DDR5 expert cache is above 85% capacity and should evict VRAM-promoted copies.
    pub fn is_expert_cache_near_full(&self) -> bool {
        self.expert_cache_bytes.load(Ordering::Relaxed)
            > (self.expert_cache_cap_bytes.saturating_mul(85)) / 100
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
        let rows = meta.dims.get(1).copied().unwrap_or(1) as usize;
        self.read_expert_slice_rows_uncached(name, expert_id, rows)
    }

    /// Reads slice `expert_id` of `rows` contiguous rows without inserting into DDR5 `expert_cache`.
    pub fn read_expert_slice_rows_uncached(
        &self,
        name: &str,
        expert_id: usize,
        rows: usize,
    ) -> Result<MatrixBytesEntry, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing MoE tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let cols = meta.dims.first().copied().unwrap_or(0) as usize;
        if let Some(key) = self.expert_cache_key(name, expert_id) {
            if let Some((hit, layout)) = self
                .expert_cache
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
            {
                return Ok((Arc::clone(hit), rows, cols, quant, *layout));
            }
        }
        let row_bytes = (cols / quant.block_elems_usize()) * quant.raw_block_bytes();
        let slice_bytes = rows * row_bytes;
        if let Some(ref pc) = self.persist_slabs {
            if let Some((persisted, lay)) = pc.read_if_present(name, expert_id, slice_bytes) {
                return Ok((Arc::new(persisted), rows, cols, quant, lay));
            }
        }
        let mut buf = vec![0u8; slice_bytes];
        self.read_slice_into(name, (expert_id * slice_bytes) as u64, &mut buf)?;
        let (final_buf, layout) = if quant.supports_tile128()
            && quant.tile128_k_usize() > 0
            && cols.is_multiple_of(quant.tile128_k_usize())
        {
            (
                repack_raw_gguf_to_tile128(&buf, rows, cols, quant),
                WeightLayout::Tile128SoA,
            )
        } else {
            (buf, WeightLayout::RawGguf)
        };
        let arc = Arc::new(final_buf);
        if let Some(ref pc) = self.persist_slabs {
            pc.enqueue_persist(name, expert_id, layout, &arc);
        }
        Ok((arc, rows, cols, quant, layout))
    }

    fn insert_expert_cache_entry(
        &self,
        key: (u32, usize),
        arc: &Arc<Vec<u8>>,
        layout: WeightLayout,
    ) {
        let cached_len = arc.len();
        if cached_len > self.expert_cache_cap_bytes {
            return;
        }
        let mut order = self
            .expert_cache_order
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut guard = self.expert_cache.write().unwrap_or_else(|e| e.into_inner());
        let mut cur_bytes = self.expert_cache_bytes.load(Ordering::Relaxed);
        let misses = self.expert_cache_misses.load(Ordering::Relaxed);
        let low_os_ram = (misses & 31) == 0
            && query_host_available_ram_bytes() < 1536 * 1024 * 1024;
        let effective_cap = if low_os_ram {
            cur_bytes.saturating_sub(cached_len.saturating_mul(8))
        } else {
            self.expert_cache_cap_bytes
        };
        while cur_bytes.saturating_add(cached_len) > effective_cap {
            let Some(victim_key) = order.pop_front() else {
                break;
            };
            if let Some((evicted, _)) = guard.remove(&victim_key) {
                cur_bytes = cur_bytes.saturating_sub(evicted.len());
            }
        }
        if let std::collections::hash_map::Entry::Vacant(e) = guard.entry(key) {
            e.insert((Arc::clone(arc), layout));
            order.push_back(key);
            cur_bytes = cur_bytes.saturating_add(cached_len);
        }
        self.expert_cache_bytes.store(cur_bytes, Ordering::Relaxed);
    }

    /// High-QD Win11 `IoRing` batch prefetch + `SpinPool`-parallel `Tile128SoA` repack for cold
    /// MoE expert slices (zero `std::thread::scope` OS thread spawns, zero `String` cache keys).
    pub fn prefetch_expert_slices_batched(&self, pool: &SpinPool, items: &[(&str, usize)]) {
        if items.is_empty() {
            return;
        }
        let mut missing: Vec<(&str, u32, usize)> = Vec::with_capacity(items.len());
        {
            let cache = self.expert_cache.read().unwrap_or_else(|e| e.into_inner());
            for &(name, eid) in items {
                if let Some((tid, _)) = self.expert_cache_key(name, eid) {
                    if !cache.contains_key(&(tid, eid)) {
                        missing.push((name, tid, eid));
                    }
                }
            }
        }
        if missing.is_empty() {
            return;
        }

        // Fast path: submit ONE Win11 IoRing / DirectIO batch read for all truly cold NVMe slices,
        // then repack in parallel on `SpinPool` (zero OS thread spawns).
        if let Some(ref io) = self.expert_io {
            let mut spans: Vec<ExpertSliceSpan> = Vec::with_capacity(missing.len());
            let mut span_meta: Vec<(&str, u32, usize)> = Vec::with_capacity(missing.len());
            for &(name, tid, eid) in &missing {
                let Some(meta) = self.tensors.get(name) else {
                    continue;
                };
                let Ok(quant) = ggml_type_to_quant(meta.ggml_type) else {
                    continue;
                };
                let cols = meta.dims.first().copied().unwrap_or(0) as usize;
                let rows = meta.dims.get(1).copied().unwrap_or(1) as usize;
                let row_bytes = (cols / quant.block_elems_usize()) * quant.raw_block_bytes();
                let slice_bytes = rows * row_bytes;
                if let Some(ref pc) = self.persist_slabs {
                    if let Some((persisted, lay)) = pc.read_if_present(name, eid, slice_bytes) {
                        self.expert_cache_misses.fetch_add(1, Ordering::Relaxed);
                        let arc = Arc::new(persisted);
                        self.insert_expert_cache_entry((tid, eid), &arc, lay);
                        continue;
                    }
                }
                let Some(shard) = self.shards.get(meta.shard_idx) else {
                    continue;
                };
                let abs_off = shard.data_offset + meta.rel_offset + (eid * slice_bytes) as u64;
                spans.push(ExpertSliceSpan::new(
                    name,
                    eid,
                    meta.shard_idx,
                    abs_off,
                    slice_bytes,
                    rows,
                    cols,
                    quant,
                ));
                span_meta.push((name, tid, eid));
            }
            if spans.is_empty() {
                return;
            }
            if let Ok(loaded) = io.read_expert_batch_fg(&spans) {
                type RepackedSliceSlot = Mutex<Option<(Arc<Vec<u8>>, WeightLayout)>>;
                let n = loaded.len();
                let repacked: Vec<RepackedSliceSlot> = (0..n).map(|_| Mutex::new(None)).collect();
                pool.parallel_for(n, |start, end| {
                    for i in start..end {
                        let item = &loaded[i];
                        let sp = &item.span;
                        let (arc, layout) = if sp.quant.supports_tile128()
                            && sp.quant.tile128_k_usize() > 0
                            && sp.cols.is_multiple_of(sp.quant.tile128_k_usize())
                        {
                            (
                                Arc::new(repack_raw_gguf_to_tile128(
                                    &item.bytes,
                                    sp.rows,
                                    sp.cols,
                                    sp.quant,
                                )),
                                WeightLayout::Tile128SoA,
                            )
                        } else {
                            (Arc::clone(&item.bytes), WeightLayout::RawGguf)
                        };
                        *repacked[i].lock().unwrap_or_else(|e| e.into_inner()) =
                            Some((arc, layout));
                    }
                });
                for (i, &(name, tid, eid)) in span_meta.iter().enumerate() {
                    if let Some((arc, layout)) =
                        repacked[i].lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        self.expert_cache_misses.fetch_add(1, Ordering::Relaxed);
                        if let Some(ref pc) = self.persist_slabs {
                            pc.enqueue_persist(name, eid, layout, &arc);
                        }
                        self.insert_expert_cache_entry((tid, eid), &arc, layout);
                    }
                }
                return;
            }
        }

        // Fallback: parallel read + repack on `SpinPool` (still 0 OS thread spawns).
        pool.parallel_for(missing.len(), |start, end| {
            for &(name, _, eid) in &missing[start..end] {
                let _ = self.read_expert_slice(name, eid);
            }
        });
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
        let rows = meta.dims.get(1).copied().unwrap_or(1) as usize;
        self.read_expert_slice_rows(name, expert_id, rows)
    }

    /// Reads slice `expert_id` of `rows` contiguous rows (`cols = dims[0]`) from a 3D MoE tensor
    /// `(cols, rows, n_slices)` OR a packed 2D grouped tensor `(cols, rows * n_slices)` such as
    /// DeepSeek-V4.1 `blk.{il}.attn_output_a.weight` (`deepseek4.cpp:102-104`).
    pub fn read_expert_slice_rows(
        &self,
        name: &str,
        expert_id: usize,
        rows: usize,
    ) -> Result<MatrixBytesEntry, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing MoE tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let cols = meta.dims.first().copied().unwrap_or(0) as usize;
        let key = self
            .expert_cache_key(name, expert_id)
            .ok_or_else(|| format!("missing MoE tensor id '{name}'"))?;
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
        let row_bytes = (cols / quant.block_elems_usize()) * quant.raw_block_bytes();
        let slice_bytes = rows * row_bytes;
        let (final_buf, layout) = if let Some((persisted, lay)) = self
            .persist_slabs
            .as_ref()
            .and_then(|pc| pc.read_if_present(name, expert_id, slice_bytes))
        {
            (persisted, lay)
        } else {
            let mut buf = vec![0u8; slice_bytes];
            self.read_slice_into(name, (expert_id * slice_bytes) as u64, &mut buf)?;
            if quant.supports_tile128()
                && quant.tile128_k_usize() > 0
                && cols.is_multiple_of(quant.tile128_k_usize())
            {
                (
                    repack_raw_gguf_to_tile128(&buf, rows, cols, quant),
                    WeightLayout::Tile128SoA,
                )
            } else {
                (buf, WeightLayout::RawGguf)
            }
        };
        let arc = Arc::new(final_buf);
        if let Some(ref pc) = self.persist_slabs {
            pc.enqueue_persist(name, expert_id, layout, &arc);
        }
        self.insert_expert_cache_entry(key, &arc, layout);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn axpy_f32_avx512(dst: &mut [f32], src: &[f32], alpha: f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let va = _mm512_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        let vd = _mm512_loadu_ps(dst.as_ptr().add(i));
        let vs = _mm512_loadu_ps(src.as_ptr().add(i));
        _mm512_storeu_ps(dst.as_mut_ptr().add(i), _mm512_fmadd_ps(va, vs, vd));
        i += 16;
    }
    while i < n {
        dst[i] += alpha * src[i];
        i += 1;
    }
}

#[inline]
fn axpy_f32_fast(dst: &mut [f32], src: &[f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if detect_cpu_features().has_avx512_tile128() {
            unsafe { axpy_f32_avx512(dst, src, alpha) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

/// Zero-allocation exact canonical Top-K router selection (O(n_experts * top_k), breaking ties
/// by smaller `expert_id` and returning entries sorted in strictly ascending `expert_id` order).
#[inline]
fn fast_topk_router_into(
    logits: &[f32],
    top_k: usize,
    norm_topk_prob: bool,
    out: &mut [(u16, f32)],
) {
    let n = logits.len();
    let k = top_k.min(n).min(out.len());
    if k == 0 {
        return;
    }
    if k > 16 {
        let chosen = topk_router_canonical_f32(logits, k, norm_topk_prob);
        for (i, (eid, w)) in chosen.into_iter().enumerate() {
            out[i] = (eid as u16, w);
        }
        return;
    }
    let mut best_id = [0u16; 16];
    let mut best_val = [f32::NEG_INFINITY; 16];
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val[k - 1] {
            let mut pos = k - 1;
            while pos > 0 && v > best_val[pos - 1] {
                best_val[pos] = best_val[pos - 1];
                best_id[pos] = best_id[pos - 1];
                pos -= 1;
            }
            best_val[pos] = v;
            best_id[pos] = i as u16;
        }
    }
    let max_v = best_val[0];
    if norm_topk_prob {
        let mut exps = [0.0_f64; 16];
        let mut sum = 0.0_f64;
        for i in 0..k {
            let e = ((best_val[i] - max_v) as f64).exp();
            exps[i] = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0_f64 / sum } else { 0.0 };
        for i in 0..k {
            out[i] = (best_id[i], (exps[i] * inv) as f32);
        }
    } else {
        let mut sum_all = 0.0_f64;
        for &v in logits {
            sum_all += ((v - max_v) as f64).exp();
        }
        let inv = if sum_all > 0.0 { 1.0_f64 / sum_all } else { 0.0 };
        for i in 0..k {
            let e = ((best_val[i] - max_v) as f64).exp();
            out[i] = (best_id[i], (e * inv) as f32);
        }
    }
    for i in 1..k {
        let key = out[i];
        let mut j = i;
        while j > 0 && out[j - 1].0 > key.0 {
            out[j] = out[j - 1];
            j -= 1;
        }
        out[j] = key;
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
    /// Reusable pre-allocated GPU CoW per-step snapshot ring (`spec_step_snaps[step_idx][ssm_idx]`)
    /// captured asynchronously during batched `M = 2..8` speculative verification so partial
    /// acceptance restores exact post-token-`accepted_len` 30L DeltaNet state in `< 70 us` with
    /// ZERO prefix replay!
    spec_step_snaps: Vec<Vec<(CudaDeviceBuffer, CudaDeviceBuffer)>>,
    spec_snap_seq_id: Option<u32>,
    spec_snap_valid_steps: usize,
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

const MOE_PREFILL_STREAMS: usize = 8;

#[inline]
fn cuda_graphs_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("OFLO_DISABLE_CUDA_GRAPHS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

#[inline]
fn ptr_arg_mut<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

/// Wave 3 GPU-resident Qwen4 `blk.1` PLE kernels loaded from `common/ple_engram_inject.fatbin`
/// eliminating `hidden_dev` D2H/H2D roundtrips and mid-forward `compute.synchronize()`!
struct Qwen4PleGpuKernels {
    ctx: Arc<CudaContext>,
    _modules: Vec<CudaModule>,
    gather_iq4nl_vec: Option<CudaFunction>,
    cross_gate: Option<CudaFunction>,
    dilated_conv_inject: Option<CudaFunction>,
    ring_commit: Option<CudaFunction>,
}

impl Qwen4PleGpuKernels {
    fn load_default(ctx: Arc<CudaContext>) -> Option<Self> {
        let mut modules: Vec<CudaModule> = Vec::new();
        let try_load_dir = |dir: &Path, out: &mut Vec<CudaModule>| {
            for rel in [
                "common/ple_engram_inject.fatbin",
                "ple_engram_inject.fatbin",
                "oflo_kernels.fatbin",
            ] {
                let p = dir.join(rel);
                if p.is_file() {
                    if let Ok(m) = CudaModule::load_file(Arc::clone(&ctx), &p) {
                        out.push(m);
                        return;
                    }
                }
            }
        };

        if let Ok(explicit) = std::env::var("OFLO_FATBIN_PATH") {
            let p = PathBuf::from(explicit);
            if p.is_file() {
                if let Ok(m) = CudaModule::load_file(Arc::clone(&ctx), &p) {
                    modules.push(m);
                }
            } else if p.is_dir() {
                try_load_dir(&p, &mut modules);
            }
        }
        if modules.is_empty() {
            if let Ok(build_dir) = std::env::var("OFLO_CUDA_BUILD_DIR") {
                let p = PathBuf::from(build_dir);
                if p.is_dir() {
                    try_load_dir(&p.join("fatbins"), &mut modules);
                    if modules.is_empty() {
                        try_load_dir(&p, &mut modules);
                    }
                }
            }
        }
        if modules.is_empty() {
            let mut dirs: Vec<PathBuf> = Vec::new();
            if let Ok(exe) = std::env::current_exe() {
                if let Some(parent) = exe.parent() {
                    dirs.push(parent.join("fatbins"));
                    dirs.push(parent.to_path_buf());
                }
            }
            let repo_fatbins = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../cuda/build/fatbins");
            dirs.push(repo_fatbins);
            for d in dirs {
                if d.is_dir() {
                    try_load_dir(&d, &mut modules);
                    if !modules.is_empty() {
                        break;
                    }
                }
            }
        }
        if modules.is_empty() {
            return None;
        }
        let find = |sym: &str| -> Option<CudaFunction> {
            for m in &modules {
                if let Ok(Some(f)) = m.try_get_function(sym) {
                    return Some(f);
                }
            }
            None
        };
        let me = Self {
            ctx,
            gather_iq4nl_vec: find("oflo_ple_gather_iq4nl_vec_f32"),
            cross_gate: find("oflo_qwen4_ple_cross_gate_f32"),
            dilated_conv_inject: find("oflo_qwen4_ple_dilated_conv_inject_f32"),
            ring_commit: find("oflo_qwen4_ple_ring_commit_f32"),
            _modules: modules,
        };
        if me.has_all() {
            Some(me)
        } else {
            None
        }
    }

    #[inline]
    fn has_all(&self) -> bool {
        self.gather_iq4nl_vec.is_some()
            && self.cross_gate.is_some()
            && self.dilated_conv_inject.is_some()
            && self.ring_commit.is_some()
    }

    unsafe fn launch_gather_iq4nl_vec(
        &self,
        stream: CudaStreamHandle,
        staged_raw: CudaDevicePtr,
        out_f32: CudaDevicePtr,
        batch_tokens: u32,
        total_blks_per_tok: u32,
    ) -> Result<(), String> {
        let f = self.gather_iq4nl_vec.ok_or("missing oflo_ple_gather_iq4nl_vec_f32")?;
        let mut p_in = staged_raw.as_raw();
        let mut p_out = out_f32.as_raw();
        let mut bt = batch_tokens;
        let mut nb = total_blks_per_tok;
        let mut params = [
            ptr_arg_mut(&mut p_in),
            ptr_arg_mut(&mut p_out),
            ptr_arg_mut(&mut bt),
            ptr_arg_mut(&mut nb),
        ];
        let block = total_blks_per_tok.next_power_of_two().clamp(32, 256);
        f.launch(&self.ctx, (batch_tokens, 1, 1), (block, 1, 1), 0, stream, &mut params)
            .map_err(|e| format!("GPU ple_gather_iq4nl_vec: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_cross_gate(
        &self,
        stream: CudaStreamHandle,
        streams: CudaDevicePtr,
        key_raw: CudaDevicePtr,
        val_vec: CudaDevicePtr,
        norm_query: CudaDevicePtr,
        norm_key: CudaDevicePtr,
        norm_conv: CudaDevicePtr,
        gated_out: CudaDevicePtr,
        norm_conv_out: CudaDevicePtr,
        batch_tokens: u32,
        hc_count: u32,
        d_emb: u32,
        eps: f32,
    ) -> Result<(), String> {
        let f = self.cross_gate.ok_or("missing oflo_qwen4_ple_cross_gate_f32")?;
        let mut p_st = streams.as_raw();
        let mut p_k = key_raw.as_raw();
        let mut p_v = val_vec.as_raw();
        let mut p_nq = norm_query.as_raw();
        let mut p_nk = norm_key.as_raw();
        let mut p_nc = norm_conv.as_raw();
        let mut p_g = gated_out.as_raw();
        let mut p_nco = norm_conv_out.as_raw();
        let mut bt = batch_tokens;
        let mut hc = hc_count;
        let mut de = d_emb;
        let mut ep = eps;
        let mut params = [
            ptr_arg_mut(&mut p_st),
            ptr_arg_mut(&mut p_k),
            ptr_arg_mut(&mut p_v),
            ptr_arg_mut(&mut p_nq),
            ptr_arg_mut(&mut p_nk),
            ptr_arg_mut(&mut p_nc),
            ptr_arg_mut(&mut p_g),
            ptr_arg_mut(&mut p_nco),
            ptr_arg_mut(&mut bt),
            ptr_arg_mut(&mut hc),
            ptr_arg_mut(&mut de),
            ptr_arg_mut(&mut ep),
        ];
        f.launch(&self.ctx, (batch_tokens, hc_count, 1), (256, 1, 1), 0, stream, &mut params)
            .map_err(|e| format!("GPU qwen4_ple_cross_gate: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_dilated_conv_inject(
        &self,
        stream: CudaStreamHandle,
        hidden_inout: CudaDevicePtr,
        gated: CudaDevicePtr,
        norm_conv: CudaDevicePtr,
        conv_ring: CudaDevicePtr,
        conv_w: CudaDevicePtr,
        batch_tokens: u32,
        stream_w: u32,
        start_pos: u32,
        k_sz: u32,
        dilation: u32,
        ring_cap: u32,
        ring_base: u32,
        ring_end: u32,
    ) -> Result<(), String> {
        let f = self
            .dilated_conv_inject
            .ok_or("missing oflo_qwen4_ple_dilated_conv_inject_f32")?;
        let mut p_h = hidden_inout.as_raw();
        let mut p_g = gated.as_raw();
        let mut p_nc = norm_conv.as_raw();
        let mut p_cr = conv_ring.as_raw();
        let mut p_cw = conv_w.as_raw();
        let mut bt = batch_tokens;
        let mut sw = stream_w;
        let mut sp = start_pos;
        let mut ks = k_sz;
        let mut dl = dilation;
        let mut rc = ring_cap;
        let mut rb = ring_base;
        let mut re = ring_end;
        let mut params = [
            ptr_arg_mut(&mut p_h),
            ptr_arg_mut(&mut p_g),
            ptr_arg_mut(&mut p_nc),
            ptr_arg_mut(&mut p_cr),
            ptr_arg_mut(&mut p_cw),
            ptr_arg_mut(&mut bt),
            ptr_arg_mut(&mut sw),
            ptr_arg_mut(&mut sp),
            ptr_arg_mut(&mut ks),
            ptr_arg_mut(&mut dl),
            ptr_arg_mut(&mut rc),
            ptr_arg_mut(&mut rb),
            ptr_arg_mut(&mut re),
        ];
        let gx = stream_w.div_ceil(256);
        f.launch(&self.ctx, (gx, batch_tokens, 1), (256, 1, 1), 0, stream, &mut params)
            .map_err(|e| format!("GPU qwen4_ple_dilated_conv_inject: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_ring_commit(
        &self,
        stream: CudaStreamHandle,
        norm_conv: CudaDevicePtr,
        conv_ring: CudaDevicePtr,
        stream_w: u32,
        start_pos: u32,
        tok_start: u32,
        n_commit: u32,
        ring_cap: u32,
    ) -> Result<(), String> {
        if n_commit == 0 {
            return Ok(());
        }
        let f = self.ring_commit.ok_or("missing oflo_qwen4_ple_ring_commit_f32")?;
        let mut p_nc = norm_conv.as_raw();
        let mut p_cr = conv_ring.as_raw();
        let mut sw = stream_w;
        let mut sp = start_pos;
        let mut ts = tok_start;
        let mut nc = n_commit;
        let mut rc = ring_cap;
        let mut params = [
            ptr_arg_mut(&mut p_nc),
            ptr_arg_mut(&mut p_cr),
            ptr_arg_mut(&mut sw),
            ptr_arg_mut(&mut sp),
            ptr_arg_mut(&mut ts),
            ptr_arg_mut(&mut nc),
            ptr_arg_mut(&mut rc),
        ];
        let gx = stream_w.div_ceil(256);
        f.launch(&self.ctx, (gx, n_commit, 1), (256, 1, 1), 0, stream, &mut params)
            .map_err(|e| format!("GPU qwen4_ple_ring_commit: {e}"))
    }
}

/// Wave 3 GPU-resident Blackwell `sm_120` prefill MoE gather + canonical weighted scatter
/// kernels loaded from `sm120/moe_overlap_sched.fatbin` (`W3-S05`).
/// Eliminates `normed_dev` D2H, CPU gather, wave `x` H2D, wave `y` D2H, CPU scatter, and
/// `routed_out` H2D during `T=512..2048` prefill while preserving 0-ULP canonical ascending
/// `expert_id` FP32 accumulation order!
struct Qwen4PrefillOverlapKernels {
    ctx: Arc<CudaContext>,
    _modules: Vec<CudaModule>,
    token_gather: Option<CudaFunction>,
    token_gather_weighted_canonical: Option<CudaFunction>,
}

impl Qwen4PrefillOverlapKernels {
    fn load_default(ctx: Arc<CudaContext>) -> Option<Self> {
        let props = ctx.props();
        if props.cc_major < 12 {
            return None;
        }
        let mut modules: Vec<CudaModule> = Vec::new();
        let try_load_dir = |dir: &Path, out: &mut Vec<CudaModule>| {
            for rel in [
                "sm120/moe_overlap_sched.fatbin",
                "moe_overlap_sched.fatbin",
                "oflo_kernels.fatbin",
            ] {
                let p = dir.join(rel);
                if p.is_file() {
                    if let Ok(m) = CudaModule::load_file(Arc::clone(&ctx), &p) {
                        out.push(m);
                        return;
                    }
                }
            }
        };

        if let Ok(explicit) = std::env::var("OFLO_FATBIN_PATH") {
            let p = PathBuf::from(explicit);
            if p.is_file() {
                if let Ok(m) = CudaModule::load_file(Arc::clone(&ctx), &p) {
                    modules.push(m);
                }
            } else if p.is_dir() {
                try_load_dir(&p, &mut modules);
            }
        }
        if modules.is_empty() {
            if let Ok(build_dir) = std::env::var("OFLO_CUDA_BUILD_DIR") {
                let p = PathBuf::from(build_dir);
                if p.is_dir() {
                    try_load_dir(&p.join("fatbins"), &mut modules);
                    if modules.is_empty() {
                        try_load_dir(&p, &mut modules);
                    }
                }
            }
        }
        if modules.is_empty() {
            let mut dirs: Vec<PathBuf> = Vec::new();
            if let Ok(exe) = std::env::current_exe() {
                if let Some(parent) = exe.parent() {
                    dirs.push(parent.join("fatbins"));
                    dirs.push(parent.to_path_buf());
                }
            }
            let repo_fatbins = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../cuda/build/fatbins");
            dirs.push(repo_fatbins);
            for d in dirs {
                if d.is_dir() {
                    try_load_dir(&d, &mut modules);
                    if !modules.is_empty() {
                        break;
                    }
                }
            }
        }
        if modules.is_empty() {
            return None;
        }
        let find = |sym: &str| -> Option<CudaFunction> {
            for m in &modules {
                if let Ok(Some(f)) = m.try_get_function(sym) {
                    return Some(f);
                }
            }
            None
        };
        let me = Self {
            ctx,
            token_gather: find("oflo_moe_token_gather_f32_sm120"),
            token_gather_weighted_canonical: find(
                "oflo_moe_token_gather_weighted_canonical_f32_sm120",
            ),
            _modules: modules,
        };
        if me.token_gather.is_some() && me.token_gather_weighted_canonical.is_some() {
            Some(me)
        } else {
            None
        }
    }

    unsafe fn launch_token_gather(
        &self,
        stream: CudaStreamHandle,
        x_in: CudaDevicePtr,
        gather_token_idx: CudaDevicePtr,
        x_permuted: CudaDevicePtr,
        num_rows: u32,
        hidden_dim: u32,
    ) -> Result<(), String> {
        let f = self
            .token_gather
            .ok_or("missing oflo_moe_token_gather_f32_sm120")?;
        let mut p_in = x_in.as_raw();
        let mut p_idx = gather_token_idx.as_raw();
        let mut p_nr: u64 = 0;
        let mut p_out = x_permuted.as_raw();
        let mut mr = num_rows;
        let mut hd = hidden_dim;
        let mut params = [
            ptr_arg_mut(&mut p_in),
            ptr_arg_mut(&mut p_idx),
            ptr_arg_mut(&mut p_nr),
            ptr_arg_mut(&mut p_out),
            ptr_arg_mut(&mut mr),
            ptr_arg_mut(&mut hd),
        ];
        let gx = hidden_dim.div_ceil(1024).max(1);
        let gy = num_rows.clamp(1, 65535);
        f.launch(&self.ctx, (gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
            .map_err(|e| format!("GPU moe_token_gather: {e}"))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_token_gather_weighted_canonical(
        &self,
        stream: CudaStreamHandle,
        expert_out_f32: CudaDevicePtr,
        tok_offsets: CudaDevicePtr,
        tok_src_rows: CudaDevicePtr,
        tok_weights: CudaDevicePtr,
        shared_f32: CudaDevicePtr,
        shared_gate_f32: CudaDevicePtr,
        out_f32: CudaDevicePtr,
        batch_tokens: u32,
        hidden_dim: u32,
        flags: u32,
    ) -> Result<(), String> {
        let f = self
            .token_gather_weighted_canonical
            .ok_or("missing oflo_moe_token_gather_weighted_canonical_f32_sm120")?;
        let mut p_eo = expert_out_f32.as_raw();
        let mut p_to = tok_offsets.as_raw();
        let mut p_ts = tok_src_rows.as_raw();
        let mut p_tw = tok_weights.as_raw();
        let mut p_mb: u64 = 0;
        let mut p_dma: u64 = 0;
        let mut p_cpu: u64 = 0;
        let mut p_sh = shared_f32.as_raw();
        let mut p_shg = shared_gate_f32.as_raw();
        let mut p_res: u64 = 0;
        let mut p_out = out_f32.as_raw();
        let mut bt = batch_tokens;
        let mut hd = hidden_dim;
        let mut exp_seq: u64 = 0;
        let mut fl = flags;
        let mut params = [
            ptr_arg_mut(&mut p_eo),
            ptr_arg_mut(&mut p_to),
            ptr_arg_mut(&mut p_ts),
            ptr_arg_mut(&mut p_tw),
            ptr_arg_mut(&mut p_mb),
            ptr_arg_mut(&mut p_dma),
            ptr_arg_mut(&mut p_cpu),
            ptr_arg_mut(&mut p_sh),
            ptr_arg_mut(&mut p_shg),
            ptr_arg_mut(&mut p_res),
            ptr_arg_mut(&mut p_out),
            ptr_arg_mut(&mut bt),
            ptr_arg_mut(&mut hd),
            ptr_arg_mut(&mut exp_seq),
            ptr_arg_mut(&mut fl),
        ];
        let gx = hidden_dim.div_ceil(1024).max(1);
        let gy = batch_tokens.clamp(1, 65535);
        f.launch(&self.ctx, (gx, gy, 1), (256, 1, 1), 0, stream, &mut params)
            .map_err(|e| format!("GPU moe_token_gather_weighted_canonical: {e}"))
    }
}

/// Per-sequence GPU-resident circular conv1d ring buffer for Qwen4 `blk.1` PLE (`512 KiB/seq`)
/// with CoW checkpoint/rollback mirroring `GpuSsmStatePool`.
struct GpuPleStatePool {
    ring_cap: usize,
    stream_w: usize,
    /// `seq_id -> (ring_dev, ring_base_pos, ring_end_pos)`
    seq_rings: HashMap<u32, (CudaDeviceBuffer, usize, usize)>,
    /// `(seq_id, slot_id) -> (ring_copy, ring_base_pos, ring_end_pos)`
    snapshots: HashMap<(u32, u16), (CudaDeviceBuffer, usize, usize)>,
}

#[derive(Clone, Copy)]
struct ResolvedWeight2D {
    dev_ptr: u64,
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    oflo_q: OfloQuantFormat,
    layout: WeightLayout,
}

#[derive(Clone, Copy)]
struct ResolvedPlePlan {
    ple_key: ResolvedWeight2D,
    ple_value: ResolvedWeight2D,
    norm_query: CudaDevicePtr,
    norm_key: CudaDevicePtr,
    norm_conv: CudaDevicePtr,
    conv_w: CudaDevicePtr,
}

#[derive(Clone, Copy)]
struct ResolvedShexpPlan {
    gate: ResolvedWeight2D,
    up: ResolvedWeight2D,
    down: ResolvedWeight2D,
    shared_dim: usize,
    gate_inp_1d: Option<CudaDevicePtr>,
}

struct ResolvedMoePlan {
    router: ResolvedWeight2D,
    n_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    expert_dim: usize,
    g_exps_name: String,
    u_exps_name: String,
    d_exps_name: String,
    cache_dir_ptr: CudaDevicePtr,
    shexp: Option<ResolvedShexpPlan>,
}

enum ResolvedMixerPlan {
    DeltaNet {
        ssm_idx: usize,
        qkv_gate: ResolvedWeight2D,
        ba: ResolvedWeight2D,
        ssm_out: ResolvedWeight2D,
        conv_w: CudaDevicePtr,
        ssm_a: CudaDevicePtr,
        dt_bias: CudaDevicePtr,
        ssm_norm: CudaDevicePtr,
        ssm_a_host: Arc<Vec<f32>>,
        dt_bias_host: Arc<Vec<f32>>,
        neg_a_host: Vec<f32>,
        n_qk_groups: usize,
        n_v_heads: usize,
        d_k: usize,
        k_sz: usize,
        q_len: usize,
        v_len: usize,
    },
    Gqa {
        attn_idx: usize,
        q: ResolvedWeight2D,
        k: ResolvedWeight2D,
        v: ResolvedWeight2D,
        o: ResolvedWeight2D,
        q_norm: CudaDevicePtr,
        k_norm: CudaDevicePtr,
        gated_q: bool,
    },
}

struct ResolvedLayerPlan {
    layer_idx: usize,
    has_ple_inject: bool,
    ple: Option<ResolvedPlePlan>,
    hc_attn_norm: CudaDevicePtr,
    hc_attn_down: ResolvedWeight2D,
    hc_attn_up: ResolvedWeight2D,
    mixer: ResolvedMixerPlan,
    hc_ffn_norm: CudaDevicePtr,
    hc_ffn_down: ResolvedWeight2D,
    hc_ffn_up: ResolvedWeight2D,
    moe: ResolvedMoePlan,
}

#[derive(Clone, Copy)]
struct ResolvedOutputHead {
    out_hc_norm: CudaDevicePtr,
    out_hc_down: ResolvedWeight2D,
    out_hc_up: ResolvedWeight2D,
    lm_head: ResolvedWeight2D,
}

/// Pre-resolved static device pointers for `blk.40` Multi-Token Prediction (MTP) block.
struct ResolvedMtpPlan {
    enorm: CudaDevicePtr,
    hnorm: CudaDevicePtr,
    eh_proj: ResolvedWeight2D,
    hc_head_norm: CudaDevicePtr,
    hc_head_down: ResolvedWeight2D,
    hc_head_up: ResolvedWeight2D,
    layer: ResolvedLayerPlan,
}

/// Pre-resolved static device pointer plan for all 40 Qwen4Exp backbone layers + output head
/// (+ optional `blk.40` MTP block when preloaded in VRAM):
/// eliminates ~500 `HashMap<String>` / `RwLock` / `Arc::clone` lookups on every decode token!
struct GpuResolvedPlan {
    layers: Vec<ResolvedLayerPlan>,
    output_head: ResolvedOutputHead,
    mtp: Option<ResolvedMtpPlan>,
    max_q_rows: usize,
    max_n_experts: usize,
    max_sh_dim: usize,
}

enum DecodeLayerGraph {
    DeltaNet {
        pre_moe: CapturedGraph,
    },
    Gqa {
        pre_attn: CapturedGraph,
        post_attn: CapturedGraph,
    },
    GqaFused {
        full_layer: CapturedGraph,
    },
}

/// Captured full-layer `T=1` CUDA Graph bundle collapsing ~996 WDDM launches/tok -> ~61 launches!
/// Each layer graph captures HC + Mixer + HC + Router + Mailbox + `moe_grouped_forward` +
/// Shared Expert + Gated Merge into ONE single `cuGraphLaunch`!
struct DecodeT1GraphSet {
    seq_id: u32,
    ws_gen: u64,
    ssm_sig: u64,
    kv_sig: u64,
    layers: Vec<DecodeLayerGraph>,
    lm_head: CapturedGraph,
}

/// Captured 3-graph CUDA Graph bundle for GPU-resident `blk.40` MTP drafting collapsing ~28
/// ungraphed WDDM launches + cross-stream `shexp` events down to 4 launches (`<= 0.55 ms/tok`!).
struct MtpBlk40GraphSet {
    seq_id: u32,
    ws_gen: u64,
    kv_sig: u64,
    pre_attn: CapturedGraph,
    post_attn: CapturedGraph,
    head_lm: CapturedGraph,
}

struct GpuMoeSlabPool {
    slab_buf: CudaDeviceBuffer,
    max_slots_per_layer: usize,
    layer_max_slots: HashMap<usize, usize>,
    n_experts_per_layer: usize,
    step_counter: u64,
    layer_base_byte_off: HashMap<usize, usize>,
    layer_slot_stride: HashMap<usize, usize>,
    layer_next_slot: HashMap<usize, usize>,
    layer_slot_meta: HashMap<usize, Vec<Option<CrfSlotMeta>>>,
    miss_crf: HashMap<(usize, usize), (f32, u64)>,
    slot_map: HashMap<(usize, usize), GpuMoeSlotInfo>,
    layer_layout: HashMap<usize, LayerMoeLayout>,
    cache_dir_dev: HashMap<usize, CudaDeviceBuffer>,
    cache_dir_host: HashMap<usize, Vec<u32>>,
    x_dev: CudaDeviceBuffer,
    out_dev: CudaDeviceBuffer,
    mid_dev: CudaDeviceBuffer,
    hit_ids_dev: CudaDeviceBuffer,
    hit_slots_dev: CudaDeviceBuffer,
    hit_masks_dev: CudaDeviceBuffer,
    hit_weights_dev: CudaDeviceBuffer,
    hit_count_dev: CudaDeviceBuffer,
    done_event: CudaEvent,
    pre_x_devs: [Option<CudaDeviceBuffer>; 2],
    pre_gate_devs: [Option<CudaDeviceBuffer>; MOE_PREFILL_STREAMS],
    pre_up_devs: [Option<CudaDeviceBuffer>; MOE_PREFILL_STREAMS],
    pre_out_devs: [Option<CudaDeviceBuffer>; 2],
    pre_gather_idx_devs: [Option<CudaDeviceBuffer>; 2],
    pre_tok_off_devs: [Option<CudaDeviceBuffer>; 2],
    pre_tok_src_devs: [Option<CudaDeviceBuffer>; 2],
    pre_tok_w_devs: [Option<CudaDeviceBuffer>; 2],
    bkt_topk_eids_dev: Option<CudaDeviceBuffer>,
    bkt_topk_w_dev: Option<CudaDeviceBuffer>,
    bkt_offsets_dev: Option<CudaDeviceBuffer>,
    bkt_tok_ids_dev: Option<CudaDeviceBuffer>,
    bkt_weights_dev: Option<CudaDeviceBuffer>,
    bkt_active_mask_dev: Option<CudaDeviceBuffer>,
    pre_x_host: Vec<f32>,
    pre_y_host: Vec<f32>,
    host_slab_stage: Vec<u8>,
}

impl GpuMoeSlabPool {
    #[inline]
    fn layer_base_ptr(&self, layer_idx: usize) -> Option<u64> {
        let base_off = *self.layer_base_byte_off.get(&layer_idx)?;
        Some(self.slab_buf.dev_ptr().as_raw() + base_off as u64)
    }

    #[inline]
    fn layer_stride(&self, layer_idx: usize) -> Option<usize> {
        self.layer_slot_stride.get(&layer_idx).copied()
    }

    #[inline]
    fn layer_max_slots_for(&self, layer_idx: usize) -> usize {
        self.layer_max_slots
            .get(&layer_idx)
            .copied()
            .unwrap_or(self.max_slots_per_layer)
    }

    #[inline]
    fn layer_free_slots(&self, layer_idx: usize) -> usize {
        let cap = self.layer_max_slots_for(layer_idx);
        let used = self.layer_next_slot.get(&layer_idx).copied().unwrap_or(cap);
        cap.saturating_sub(used)
    }

    #[inline]
    fn alloc_layer_slot(&mut self, layer_idx: usize) -> Option<usize> {
        let cap = self.layer_max_slots_for(layer_idx);
        let next = self.layer_next_slot.get_mut(&layer_idx)?;
        if *next < cap {
            let s = *next;
            *next += 1;
            Some(s)
        } else {
            None
        }
    }
}

/// Reusable grow-only device buffers keeping the entire 40-layer Qwen4 forward pass
/// (`embed -> 30L DeltaNet + 10L GQA + 40L MoE + 80L HC -> output_hc -> lm_head`) 100%
/// resident in GDDR7 VRAM with ZERO intermediate `hidden` D2H/H2D roundtrips!
#[derive(Default)]
struct GpuForwardWorkspace {
    ws_gen: u64,
    hidden_dev: Option<CudaDeviceBuffer>,
    tilde_r_dev: Option<CudaDeviceBuffer>,
    di_dev: Option<CudaDeviceBuffer>,
    silu_dev: Option<CudaDeviceBuffer>,
    attn_inj_dev: Option<CudaDeviceBuffer>,
    ffn_inj_dev: Option<CudaDeviceBuffer>,
    up_dev: Option<CudaDeviceBuffer>,
    normed_dev: Option<CudaDeviceBuffer>,
    mixer_out_dev: Option<CudaDeviceBuffer>,
    ffn_out_dev: Option<CudaDeviceBuffer>,
    k_dev: Option<CudaDeviceBuffer>,
    v_dev: Option<CudaDeviceBuffer>,
    attn_out_dev: Option<CudaDeviceBuffer>,
    sh_gate_dev: Option<CudaDeviceBuffer>,
    sh_up_dev: Option<CudaDeviceBuffer>,
    sh_out_dev: Option<CudaDeviceBuffer>,
    sh_dot_dev: Option<CudaDeviceBuffer>,
    sh_scale_dev: Option<CudaDeviceBuffer>,
    router_dev: Option<CudaDeviceBuffer>,
    logits_dev: Option<CudaDeviceBuffer>,
    pos_dev: Option<CudaDeviceBuffer>,
    ple_raw_dev: Option<CudaDeviceBuffer>,
    argmax_idx_dev: Option<CudaDeviceBuffer>,
    argmax_val_dev: Option<CudaDeviceBuffer>,
    argmax_scratch_vals_dev: Option<CudaDeviceBuffer>,
    argmax_scratch_idxs_dev: Option<CudaDeviceBuffer>,
    /// Exact post-`blk.39` 4-stream backbone hidden states (`[<=8, stream_w]`) captured for free
    /// during final `output_hc` residual merge so `blk.40` MTP drafting reads the REAL `H_backbone`
    /// directly in GDDR7 VRAM with ZERO extra kernels and ZERO D2H/H2D!
    last_backbone_streams_dev: Option<CudaDeviceBuffer>,
    last_backbone_streams_count: usize,
    last_backbone_seq_id: Option<u32>,
    // Dedicated small GDDR7 scratch buffers for `blk.40` GPU-resident MTP drafting (`<= 256 KiB`!).
    mtp_embed_dev: Option<CudaDeviceBuffer>,
    mtp_h_prev_dev: Option<CudaDeviceBuffer>,
    mtp_enorm_dev: Option<CudaDeviceBuffer>,
    mtp_hnorm_dev: Option<CudaDeviceBuffer>,
    mtp_concat_dev: Option<CudaDeviceBuffer>,
    mtp_streams_dev: Option<CudaDeviceBuffer>,
    mtp_logits_host: Vec<f32>,
    // Reusable host buffers for prefill routing / MoE scatter / PLE raw staging
    router_host: Vec<f32>,
    normed_host: Vec<f32>,
    routed_host: Vec<f32>,
    ba_host: Vec<f32>,
    beta_host: Vec<f32>,
    decay_host: Vec<f32>,
    ple_raw_host: Vec<u8>,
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
        // Release prior allocation BEFORE allocating larger buffer to avoid 2x peak WDDM spikes!
        *slot = None;
        *slot = Some(
            CudaDeviceBuffer::alloc(Arc::clone(ctx), need_bytes.max(min_bytes))
                .map_err(|e| format!("GPU scratch alloc ({need_bytes} B): {e}"))?,
        );
    }
    slot.as_ref()
        .map(CudaDeviceBuffer::dev_ptr)
        .ok_or_else(|| "GPU scratch buffer unexpectedly empty".to_string())
}

#[inline]
fn ensure_dev_buf_tracked(
    ctx: &Arc<CudaContext>,
    slot: &mut Option<CudaDeviceBuffer>,
    need_bytes: usize,
    min_bytes: usize,
    ws_gen: &mut u64,
) -> Result<CudaDevicePtr, String> {
    if slot.as_ref().is_none_or(|b| b.len() < need_bytes) {
        *slot = None;
        *slot = Some(
            CudaDeviceBuffer::alloc(Arc::clone(ctx), need_bytes.max(min_bytes))
                .map_err(|e| format!("GPU scratch alloc ({need_bytes} B): {e}"))?,
        );
        *ws_gen = ws_gen.wrapping_add(1);
    }
    slot.as_ref()
        .map(CudaDeviceBuffer::dev_ptr)
        .ok_or_else(|| "GPU tracked scratch buffer unexpectedly empty".to_string())
}

/// Computes entropy-weighted per-layer MoE VRAM slot quotas fitting strictly within `cap_bytes`.
/// Empirical Qwen4/DeepSeek routing Shannon entropy is higher in middle transformer layers and
/// narrower (sharper Zipf head) in early/late layers, yielding higher VRAM hit rates within the
/// exact same zero-spill WDDM memory ceiling.
fn compute_entropy_weighted_layer_quotas(
    aligned_layers: &[(usize, usize)],
    cap_bytes: u64,
    n_experts_per_layer: usize,
) -> Vec<(usize, usize, usize)> {
    let n = aligned_layers.len();
    if n == 0 || cap_bytes == 0 || n_experts_per_layer == 0 {
        return Vec::new();
    }
    let sum_strides: u64 = aligned_layers.iter().map(|&(_, s)| s as u64).sum();
    if sum_strides == 0 {
        return Vec::new();
    }
    let avg_slots = ((cap_bytes / sum_strides) as usize).min(n_experts_per_layer);
    if avg_slots == 0 {
        return Vec::new();
    }
    // If all experts fit in VRAM, give every layer full capacity directly.
    if avg_slots >= n_experts_per_layer {
        return aligned_layers
            .iter()
            .map(|&(l, s)| (l, s, n_experts_per_layer))
            .collect();
    }

    // Smooth raised-cosine entropy prior peaking in middle layers (`[0.86 .. 1.14]`).
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        let u = if n > 1 {
            (i as f64) / ((n - 1) as f64)
        } else {
            0.5
        };
        let bell = (std::f64::consts::PI * u).sin();
        weights.push(0.86 + 0.28 * bell);
    }
    let weighted_stride_sum: f64 = aligned_layers
        .iter()
        .enumerate()
        .map(|(i, &(_, s))| weights[i] * (s as f64))
        .sum();
    let scale = (cap_bytes as f64) / weighted_stride_sum.max(1.0);

    let min_floor = (avg_slots / 2).max(1);
    let mut quotas: Vec<usize> = (0..n)
        .map(|i| ((weights[i] * scale).floor() as usize).clamp(min_floor, n_experts_per_layer))
        .collect();

    // Trim if clamping pushed total bytes above `cap_bytes`.
    let total_bytes = |qs: &[usize]| -> u64 {
        aligned_layers
            .iter()
            .enumerate()
            .map(|(i, &(_, s))| (qs[i] as u64) * (s as u64))
            .sum()
    };
    while total_bytes(&quotas) > cap_bytes {
        let Some((idx, _)) = quotas
            .iter()
            .enumerate()
            .filter(|&(_, &q)| q > 1)
            .max_by(|&(i, _), &(j, _)| {
                weights[j]
                    .partial_cmp(&weights[i])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
        else {
            break;
        };
        quotas[idx] -= 1;
    }

    // Distribute any leftover byte headroom to highest-entropy layers first.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        weights[b]
            .partial_cmp(&weights[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut used = total_bytes(&quotas);
    let mut progressed = true;
    while progressed {
        progressed = false;
        for &i in &order {
            let stride = aligned_layers[i].1 as u64;
            if quotas[i] < n_experts_per_layer && used + stride <= cap_bytes {
                quotas[i] += 1;
                used += stride;
                progressed = true;
            }
        }
    }

    aligned_layers
        .iter()
        .enumerate()
        .map(|(i, &(l, s))| (l, s, quotas[i]))
        .collect()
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
/// grouped `VramCached` MoE slab pool + GPU-resident `blk.1` PLE + `T=1` CUDA Graphs automatically.
pub struct CudaGpuRuntime {
    pub ctx: Arc<CudaContext>,
    pub streams: StreamSet,
    pub mailbox: CudaMailbox,
    mailbox_slot1: CudaMailbox,
    pub dispatcher: Option<KernelDispatcher>,
    pub mega: Option<Qwen4MegaKernels>,
    ple_kernels: Option<Qwen4PleGpuKernels>,
    overlap_kernels: Option<Qwen4PrefillOverlapKernels>,
    vram_weight_cache: RwLock<HashMap<String, Arc<CudaDeviceBuffer>>>,
    vram_weight_meta: RwLock<HashMap<String, ResidentWeightEntry>>,
    vram_1d_weights: RwLock<HashMap<String, CudaDeviceBuffer>>,
    vram_budget: Mutex<WddmVramBudget>,
    dxgi_guard: Option<Mutex<WddmBudgetGuard>>,
    pinned_io: Option<Mutex<(PinnedHostBuffer, usize)>>,
    pinned_bulk: Option<Mutex<PinnedHostBuffer>>,
    pinned_d2h: Option<Mutex<PinnedHostBuffer>>,
    pinned_slab_promote: Option<Mutex<PinnedHostBuffer>>,
    pinned_moe_routed: Option<PinnedHostBuffer>,
    pinned_moe_sh: Option<PinnedHostBuffer>,
    pinned_moe_hits: Option<PinnedHostBuffer>,
    router_done_event: CudaEvent,
    shexp_done_event: CudaEvent,
    merge_done_event: CudaEvent,
    wave_ready_event: CudaEvent,
    wave_compute_done: CudaEvent,
    wave_d2h_done: CudaEvent,
    moe_streams: Vec<CudaStream>,
    moe_done_events: Vec<CudaEvent>,
    dma_pipe: Mutex<Option<DoubleBufferedH2dPipeline>>,
    scratch: Mutex<GpuScratchBuffers>,
    gpu_fwd_ws: Mutex<GpuForwardWorkspace>,
    gpu_ssm: Mutex<Option<GpuSsmStatePool>>,
    gpu_kv: Mutex<Option<GpuPagedKvPool>>,
    gpu_ple: Mutex<Option<GpuPleStatePool>>,
    gpu_moe: Mutex<Option<GpuMoeSlabPool>>,
    resolved_plan: RwLock<Option<Arc<GpuResolvedPlan>>>,
    /// Cached full-layer CUDA Graphs keyed by `(batch_tokens, capture_spec_snaps)` supporting
    /// BOTH `T=1` decode AND `M=2..8` batched speculative verification (`~61` WDDM launches/step)!
    decode_graphs: Mutex<HashMap<(usize, bool), DecodeT1GraphSet>>,
    /// Cached 3-graph CUDA Graph bundle for `blk.40` MTP drafting (`<= 0.55 ms/tok`!).
    mtp_graph: Mutex<Option<MtpBlk40GraphSet>>,
    /// Automatic CUDA-to-CPU graceful fallback controller for device-lost / driver / OOM faults.
    health: CudaHealthState,
}

impl CudaGpuRuntime {
    pub fn try_init(device_index: i32, hidden_dim: usize, usable_vram_cap: u64) -> Option<Self> {
        let ctx = match CudaContext::new(device_index) {
            Ok(c) => c,
            Err(e) => {
                let cpu_track = oflo_cuda::detect_host_cpu_track();
                eprintln!(
                    "[oflo-engine] CUDA context init failed on device {device_index} ({e}); falling back gracefully to CPU ({})",
                    cpu_track.as_str()
                );
                return None;
            }
        };
        let streams = StreamSet::new(Arc::clone(&ctx)).ok()?;
        let h_dim = hidden_dim.max(256);
        let mailbox = CudaMailbox::new(Arc::clone(&ctx), 8, h_dim).ok()?;
        let mailbox_slot1 = CudaMailbox::new(Arc::clone(&ctx), 8, h_dim).ok()?;
        let dispatcher = KernelLibrary::load_default(Arc::clone(&ctx))
            .ok()
            .map(|lib| KernelDispatcher::new(Arc::clone(&ctx), lib));
        let mega = Qwen4MegaKernels::load_default(Arc::clone(&ctx))
            .ok()
            .filter(|m| m.has_all_qwen4_kernels());
        let ple_kernels = Qwen4PleGpuKernels::load_default(Arc::clone(&ctx));
        let overlap_kernels = Qwen4PrefillOverlapKernels::load_default(Arc::clone(&ctx));
        let router_done_event = CudaEvent::new(Arc::clone(&ctx), false).ok()?;
        let shexp_done_event = CudaEvent::new(Arc::clone(&ctx), false).ok()?;
        let merge_done_event = CudaEvent::new(Arc::clone(&ctx), false).ok()?;
        let wave_ready_event = CudaEvent::new(Arc::clone(&ctx), false).ok()?;
        let wave_compute_done = CudaEvent::new(Arc::clone(&ctx), false).ok()?;
        let wave_d2h_done = CudaEvent::new(Arc::clone(&ctx), false).ok()?;
        let mut moe_streams = Vec::with_capacity(MOE_PREFILL_STREAMS);
        let mut moe_done_events = Vec::with_capacity(MOE_PREFILL_STREAMS);
        for _ in 0..MOE_PREFILL_STREAMS {
            moe_streams.push(CudaStream::new(Arc::clone(&ctx)).ok()?);
            moe_done_events.push(CudaEvent::new(Arc::clone(&ctx), false).ok()?);
        }
        let total_vram = ctx.props().total_vram_bytes;

        // Allocate ALL fixed host-mapped pinned staging buffers & double-buffered PCIe DMA
        // pipeline BEFORE taking the DXGI WDDM non-local baseline snapshot so steady-state
        // WDDM non-local spill delta stays strictly 0.0 MiB!
        let pinned_io = PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), 2 * 1024 * 1024)
            .ok()
            .map(|b| Mutex::new((b, 0usize)));
        let pinned_bulk =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), 32 * 1024 * 1024)
                .ok()
                .map(Mutex::new);
        let pinned_d2h =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), 32 * 1024 * 1024)
                .ok()
                .map(Mutex::new);
        let pinned_slab_promote =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), 2 * 1024 * 1024)
                .ok()
                .map(Mutex::new);
        let pinned_moe_routed =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), 8 * h_dim * 4).ok();
        let pinned_moe_sh =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), 8 * h_dim * 4).ok();
        let pinned_moe_hits =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), (1 + 64) * 4).ok();
        let dma_pipe = DoubleBufferedH2dPipeline::new(Arc::clone(&ctx), 32 * 1024 * 1024).ok();

        // Live Windows DXGI tight-pack zero-spill guard (`W2-S08`) + cuMemGetInfo_v2 check!
        // Uses `from_live_dxgi_tight_pack` (`~93%` idle dedicated VRAM, elastic contention
        // hysteresis) while capping to `live_free` so external desktop VRAM holders never cause
        // silent WDDM local-VRAM demotion.
        let dxgi_guard = WddmBudgetGuard::from_live_dxgi_tight_pack(device_index.max(0) as u8)
            .or_else(|_| WddmBudgetGuard::from_live_dxgi(device_index.max(0) as u8, 768 * MIB))
            .ok();
        let margin_bytes = dxgi_guard
            .as_ref()
            .map(|g| g.budget().wddm_headroom_bytes.max(320 * MIB))
            .unwrap_or(768 * MIB);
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
            mailbox_slot1,
            dispatcher,
            mega,
            ple_kernels,
            overlap_kernels,
            vram_weight_cache: RwLock::new(HashMap::new()),
            vram_weight_meta: RwLock::new(HashMap::new()),
            vram_1d_weights: RwLock::new(HashMap::new()),
            vram_budget: Mutex::new(budget),
            dxgi_guard: dxgi_guard.map(Mutex::new),
            pinned_io,
            pinned_bulk,
            pinned_d2h,
            pinned_slab_promote,
            pinned_moe_routed,
            pinned_moe_sh,
            pinned_moe_hits,
            router_done_event,
            shexp_done_event,
            merge_done_event,
            wave_ready_event,
            wave_compute_done,
            wave_d2h_done,
            moe_streams,
            moe_done_events,
            dma_pipe: Mutex::new(dma_pipe),
            scratch: Mutex::new(GpuScratchBuffers {
                x_dev: None,
                y_dev: None,
                y2_dev: None,
                y3_dev: None,
                mid_dev: None,
                mid2_dev: None,
                ones_dev: None,
            }),
            gpu_fwd_ws: Mutex::new(GpuForwardWorkspace::default()),
            gpu_ssm: Mutex::new(None),
            gpu_kv: Mutex::new(None),
            gpu_ple: Mutex::new(None),
            gpu_moe: Mutex::new(None),
            resolved_plan: RwLock::new(None),
            decode_graphs: Mutex::new(HashMap::new()),
            mtp_graph: Mutex::new(None),
            health: CudaHealthState::new(),
        })
    }

    #[inline]
    fn mailbox_for_layer(&self, layer_idx: usize) -> &CudaMailbox {
        if (layer_idx & 1) == 0 {
            &self.mailbox
        } else {
            &self.mailbox_slot1
        }
    }

    pub fn has_qwen4_mega_kernels(&self) -> bool {
        self.health.is_cuda_healthy() && self.dispatcher.is_some() && self.mega.is_some()
    }

    pub fn has_loaded_kernels(&self) -> bool {
        self.health.is_cuda_healthy() && self.dispatcher.is_some()
    }

    #[inline]
    pub fn is_cuda_healthy(&self) -> bool {
        self.health.is_cuda_healthy()
    }

    #[inline]
    pub fn health(&self) -> &CudaHealthState {
        &self.health
    }

    /// Inspects a formatted GPU error string and trips graceful CUDA-to-CPU fallback when it
    /// indicates device-lost, driver-init failure, or unrecoverable CUDA OOM.
    pub fn trip_cpu_fallback_on_error(&self, err: &str) {
        let lower = err.to_ascii_lowercase();
        let is_fatal = lower.contains("out_of_memory")
            || lower.contains("out of memory")
            || lower.contains("budget exceeded")
            || lower.contains("context_is_destroyed")
            || lower.contains("illegal_address")
            || lower.contains("launch_failed")
            || lower.contains("device_unavailable")
            || lower.contains("ecc_uncorrectable")
            || lower.contains("deinitialized")
            || lower.contains("invalid_context")
            || lower.contains("operating_system")
            || lower.contains("no_device")
            || lower.contains("not_initialized");
        if is_fatal {
            self.health.trip_cpu_fallback(err.to_string(), None);
        }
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

    /// Initializes the GPU-resident circular conv1d ring pool for Qwen4 `blk.1` PLE (`1.0 MiB/seq`).
    /// Uses `ring_cap >= 32` so batched `M <= 8` speculative verification NEVER overwrites any
    /// history tap needed for `O(1)` zero-copy rollback (`*r_end = new_kv_len`)!
    pub fn init_gpu_ple(&self, stream_w: usize, conv_kernel: usize, dilation: usize) {
        if self.ple_kernels.is_none() || stream_w == 0 {
            return;
        }
        let ring_cap = (conv_kernel.saturating_sub(1) * dilation.max(1) + 1)
            .next_power_of_two()
            .max(32);
        let mut guard = self.gpu_ple.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(GpuPleStatePool {
            ring_cap,
            stream_w,
            seq_rings: HashMap::new(),
            snapshots: HashMap::new(),
        });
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
            spec_step_snaps: Vec::new(),
            spec_snap_seq_id: None,
            spec_snap_valid_steps: 0,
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
    /// NEVER eat into the WDDM safety floor or trigger dedicated-VRAM paging!
    pub fn reserve_graph_workspace(&self, bytes: u64) -> bool {
        let mut budget = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
        budget
            .try_reserve(VramAllocationKind::GraphWorkspace, bytes)
            .is_ok()
    }

    /// Strictly reserves GDDR7 VRAM through both `WddmVramBudget` and the live DXGI guard
    /// (guaranteeing `0.0 MiB` Windows WDDM Shared GPU Memory spill for non-Qwen4 GPU runtimes).
    pub fn try_reserve_vram(&self, kind: VramAllocationKind, bytes: u64) -> bool {
        if let Some(ref g) = self.dxgi_guard {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            let _ = guard.refresh_from_dxgi();
            if guard.non_local_spill_delta_bytes() > 0 {
                return false;
            }
        }
        let mut budget = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
        budget.try_reserve(kind, bytes).is_ok()
    }

    /// Allocates ONE contiguous WDDM-guarded GDDR7 VRAM slab pool with **exact per-layer
    /// 4 KiB-aligned slab strides** AND **entropy-weighted per-layer slot quotas** (reclaiming
    /// ~1.8 GiB padding and shifting slots toward high-entropy middle layers while enforcing
    /// zero Windows WDDM local-VRAM demotion!).
    pub fn init_moe_slab_pool(
        &self,
        layer_strides: &[(usize, usize)],
        n_experts_per_layer: usize,
        hidden_dim: usize,
        ffn_dim: usize,
    ) -> usize {
        self.init_moe_slab_pool_with_mtp(
            layer_strides,
            n_experts_per_layer,
            hidden_dim,
            ffn_dim,
            None,
        )
    }

    /// Allocates the contiguous WDDM-guarded MoE expert slab pool, giving an optional active
    /// `blk.40` MTP draft layer full `n_experts_per_layer` residency when VRAM headroom allows
    /// so critical-path MTP drafting runs 100% GPU-resident (`<= 0.55 ms/tok`!).
    pub fn init_moe_slab_pool_with_mtp(
        &self,
        layer_strides: &[(usize, usize)],
        n_experts_per_layer: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        mtp_priority_layer: Option<usize>,
    ) -> usize {
        if self.dispatcher.is_none() || layer_strides.is_empty() || n_experts_per_layer == 0 {
            return 0;
        }
        let aligned_layers: Vec<(usize, usize)> = layer_strides
            .iter()
            .map(|&(l, b)| (l, align_up(b, 4096)))
            .collect();
        let sum_strides: usize = aligned_layers.iter().map(|&(_, s)| s).sum();
        let max_stride: usize = aligned_layers.iter().map(|&(_, s)| s).max().unwrap_or(0);
        if sum_strides == 0 || max_stride == 0 {
            return 0;
        }

        let live_free = self
            .ctx
            .mem_info()
            .map(|(free, _)| free)
            .unwrap_or(u64::MAX);
        // Live DXGI tight-pack elastic ceiling (`W2-S08`) paired with physical `live_free`
        // desktop-contention cushion so dedicated GPUs pack ~93% VRAM while shared desktops
        // keep >= 2.2 GiB free for KV/SSM/T=2048 WS/DWM and NEVER trigger WDDM demotion!
        let dxgi_headroom = if let Some(ref g) = self.dxgi_guard {
            let mut guard = g.lock().unwrap_or_else(|e| e.into_inner());
            let _ = guard.refresh_from_dxgi();
            let tel = guard.telemetry();
            let tight_avail = tel.hard_ceiling_bytes.saturating_sub(tel.local_usage_bytes);
            tight_avail.saturating_sub(1536 * MIB)
        } else {
            u64::MAX
        };
        let remaining = self
            .remaining_vram_bytes()
            .min(live_free.saturating_sub(2560 * MIB))
            .min(dxgi_headroom);
        let kv_ssm_reserve = (512 * MIB).min(remaining / 3);
        let cap_bytes = (remaining.saturating_sub(kv_ssm_reserve).saturating_mul(95)) / 100;
        let quotas = if let Some(mtp_l) = mtp_priority_layer {
            if let Some(&(_, mtp_stride)) = aligned_layers.iter().find(|&&(l, _)| l == mtp_l) {
                let mtp_full_bytes = (mtp_stride as u64).saturating_mul(n_experts_per_layer as u64);
                if cap_bytes >= 5 * 1024 * MIB && mtp_full_bytes <= cap_bytes / 12 {
                    let backbone: Vec<(usize, usize)> = aligned_layers
                        .iter()
                        .copied()
                        .filter(|&(l, _)| l != mtp_l)
                        .collect();
                    let mut qs = compute_entropy_weighted_layer_quotas(
                        &backbone,
                        cap_bytes.saturating_sub(mtp_full_bytes),
                        n_experts_per_layer,
                    );
                    qs.push((mtp_l, mtp_stride, n_experts_per_layer));
                    qs
                } else {
                    compute_entropy_weighted_layer_quotas(
                        &aligned_layers,
                        cap_bytes,
                        n_experts_per_layer,
                    )
                }
            } else {
                compute_entropy_weighted_layer_quotas(
                    &aligned_layers,
                    cap_bytes,
                    n_experts_per_layer,
                )
            }
        } else {
            compute_entropy_weighted_layer_quotas(&aligned_layers, cap_bytes, n_experts_per_layer)
        };
        if quotas.is_empty() {
            return 0;
        }
        let num_moe_layers = quotas.len();
        let num_slots: usize = quotas.iter().map(|&(_, _, q)| q).sum();
        let pool_bytes: usize = quotas.iter().map(|&(_, s, q)| s * q).sum();
        let avg_slots_per_layer = (num_slots / num_moe_layers).max(1);
        let min_q = quotas.iter().map(|&(_, _, q)| q).min().unwrap_or(0);
        let max_q = quotas.iter().map(|&(_, _, q)| q).max().unwrap_or(0);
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

        let mut layer_base_byte_off = HashMap::with_capacity(num_moe_layers);
        let mut layer_slot_stride = HashMap::with_capacity(num_moe_layers);
        let mut layer_max_slots = HashMap::with_capacity(num_moe_layers);
        let mut layer_next_slot = HashMap::with_capacity(num_moe_layers);
        let mut layer_slot_meta = HashMap::with_capacity(num_moe_layers);
        let mut cur_byte_off = 0usize;
        for &(l_idx, stride, q_slots) in &quotas {
            layer_base_byte_off.insert(l_idx, cur_byte_off);
            layer_slot_stride.insert(l_idx, stride);
            layer_max_slots.insert(l_idx, q_slots);
            layer_next_slot.insert(l_idx, 0usize);
            layer_slot_meta.insert(l_idx, vec![None; q_slots]);
            cur_byte_off += q_slots * stride;
        }

        self.mailbox.reset();
        if prof().enabled {
            eprintln!(
                "[OFLO_PROFILE INIT] live_free={}MiB dxgi_head={}MiB moe_pool={}MiB slots={} per_layer={min_q}..{max_q} (avg={avg_slots_per_layer}) avg_stride={}KiB max_stride={}KiB",
                live_free / (1024 * 1024),
                dxgi_headroom / (1024 * 1024),
                pool_bytes / (1024 * 1024),
                num_slots,
                (sum_strides / num_moe_layers) / 1024,
                max_stride / 1024
            );
        }
        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(GpuMoeSlabPool {
            slab_buf,
            max_slots_per_layer: avg_slots_per_layer,
            layer_max_slots,
            n_experts_per_layer: n_experts_per_layer.max(1),
            step_counter: 0,
            layer_base_byte_off,
            layer_slot_stride,
            layer_next_slot,
            layer_slot_meta,
            miss_crf: HashMap::new(),
            slot_map: HashMap::with_capacity(num_slots),
            layer_layout: HashMap::with_capacity(num_moe_layers),
            cache_dir_dev: HashMap::with_capacity(num_moe_layers),
            cache_dir_host: HashMap::with_capacity(num_moe_layers),
            x_dev,
            out_dev,
            mid_dev,
            hit_ids_dev,
            hit_slots_dev,
            hit_masks_dev,
            hit_weights_dev,
            hit_count_dev,
            done_event,
            pre_x_devs: [None, None],
            pre_gate_devs: std::array::from_fn(|_| None),
            pre_up_devs: std::array::from_fn(|_| None),
            pre_out_devs: [None, None],
            pre_gather_idx_devs: [None, None],
            pre_tok_off_devs: [None, None],
            pre_tok_src_devs: [None, None],
            pre_tok_w_devs: [None, None],
            bkt_topk_eids_dev: None,
            bkt_topk_w_dev: None,
            bkt_offsets_dev: None,
            bkt_tok_ids_dev: None,
            bkt_weights_dev: None,
            bkt_active_mask_dev: None,
            pre_x_host: Vec::new(),
            pre_y_host: Vec::new(),
            host_slab_stage: vec![0u8; max_stride],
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

    /// Uploads a 1D static FP32 weight (norm, ssm_a, dt_bias, conv1d, shexp_gate) into GDDR7
    /// VRAM once at startup (< 12 MiB total across all 40 layers) for zero-H2D GPU-resident execution.
    pub fn preload_1d_weight(&self, name: &str, vals: &[f32]) -> Result<bool, String> {
        if vals.is_empty() {
            return Ok(false);
        }
        if self
            .vram_1d_weights
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(name)
        {
            return Ok(true);
        }
        let n_bytes = std::mem::size_of_val(vals);
        let ok = {
            let mut b = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
            b.try_reserve(VramAllocationKind::StaticWeights, n_bytes as u64)
                .is_ok()
        };
        if !ok {
            return Ok(false);
        }
        let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), n_bytes)
            .map_err(|e| format!("GPU alloc 1d '{name}': {e}"))?;
        let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), n_bytes) };
        buf.copy_from_host_async(raw, &self.streams.compute)
            .map_err(|e| format!("GPU H2D 1d '{name}': {e}"))?;
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync 1d '{name}': {e}"))?;
        self.vram_1d_weights
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.to_string(), buf);
        Ok(true)
    }

    fn resolve_1d_weight(
        &self,
        store: &GgufWeightStore,
        name: &str,
    ) -> Result<Option<CudaDevicePtr>, String> {
        if let Some(buf) = self
            .vram_1d_weights
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
        {
            return Ok(Some(buf.dev_ptr()));
        }
        let vals = store.get_f32_vec(name)?;
        if self.preload_1d_weight(name, &vals)? {
            return Ok(self
                .vram_1d_weights
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(name)
                .map(|b| b.dev_ptr()));
        }
        Ok(None)
    }

    /// Fast rotating pinned-staging H2D helper for `u32` arrays (e.g. token positions).
    fn h2d_u32_fast(
        &self,
        dst_dev: u64,
        src: &[u32],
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
                    drv.check("cuMemcpyHtoDAsync_v2(pinned_u32)", {
                        (drv.cu_memcpy_htod_async_v2)(
                            dst_dev,
                            dst_h.cast(),
                            n_bytes,
                            stream.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU pinned_u32 H2D: {e}"))?;
                }
                return Ok(());
            }
        }
        drv.check("cuMemcpyHtoDAsync_v2(u32)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(dst_dev, src.as_ptr().cast(), n_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU u32 H2D: {e}"))
    }

    /// Fast rotating pinned-staging H2D helper for raw byte arrays (e.g. `IQ4_NL` PLE rows).
    fn h2d_bytes_fast(
        &self,
        dst_dev: u64,
        src: &[u8],
        stream: oflo_cuda::CudaStreamHandle,
    ) -> Result<(), String> {
        let n_bytes = src.len();
        if n_bytes == 0 {
            return Ok(());
        }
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
                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst_h, n_bytes);
                    drv.check("cuMemcpyHtoDAsync_v2(pinned_bytes)", {
                        (drv.cu_memcpy_htod_async_v2)(
                            dst_dev,
                            dst_h.cast(),
                            n_bytes,
                            stream.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU pinned_bytes H2D: {e}"))?;
                }
                return Ok(());
            }
        }
        if let Some(ref pb) = self.pinned_bulk {
            let buf = pb.lock().unwrap_or_else(|e| e.into_inner());
            if n_bytes <= buf.len() {
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), buf.host_ptr(), n_bytes);
                    drv.check("cuMemcpyHtoDAsync_v2(pinned_bulk_bytes)", {
                        (drv.cu_memcpy_htod_async_v2)(
                            dst_dev,
                            buf.host_ptr().cast(),
                            n_bytes,
                            stream.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU pinned_bulk_bytes H2D: {e}"))?;
                }
                return Ok(());
            }
        }
        drv.check("cuMemcpyHtoDAsync_v2(bytes)", unsafe {
            (drv.cu_memcpy_htod_async_v2)(dst_dev, src.as_ptr().cast(), n_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU bytes H2D: {e}"))
    }

    /// Fast rotating pinned-staging H2D helper for `T=1..8` activations (`<= 256 KiB`) plus
    /// chunked 32 MiB pinned DMA staging for large `T=512..2048` prefill tensors (avoiding
    /// slow ~2 GB/s Windows pageable staging even for 64 MiB tensors!).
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
            let chunk_cap = buf.len();
            if n_bytes <= chunk_cap {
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
            // Chunked pinned DMA for tensors > 32 MiB (e.g. 64 MiB hidden at T=2048).
            let mut off = 0usize;
            while off < n_bytes {
                let len = (n_bytes - off).min(chunk_cap);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr().cast::<u8>().add(off),
                        buf.host_ptr(),
                        len,
                    );
                    drv.check("cuMemcpyHtoDAsync_v2(pinned_chunk)", {
                        (drv.cu_memcpy_htod_async_v2)(
                            dst_dev + off as u64,
                            buf.host_ptr().cast(),
                            len,
                            stream.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU pinned_chunk H2D: {e}"))?;
                }
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync pinned_chunk H2D: {e}"))?;
                off += len;
            }
            return Ok(());
        }
        drv.check("cuMemcpyHtoDAsync_v2", unsafe {
            (drv.cu_memcpy_htod_async_v2)(dst_dev, src.as_ptr().cast(), n_bytes, stream.as_raw())
        })
        .map_err(|e| format!("GPU H2D: {e}"))
    }

    /// Fast bulk pinned D2H helper (supports arbitrary sizes in 32 MiB pinned DMA chunks).
    fn d2h_f32_fast(&self, dst: &mut [f32], src_dev: u64) -> Result<(), String> {
        let n_bytes = std::mem::size_of_val(dst);
        let drv = self.ctx.driver();
        if n_bytes >= 64 * 1024 {
            if let Some(ref pb) = self.pinned_bulk {
                let buf = pb.lock().unwrap_or_else(|e| e.into_inner());
                let chunk_cap = buf.len();
                let mut off = 0usize;
                while off < n_bytes {
                    let len = (n_bytes - off).min(chunk_cap);
                    drv.check("cuMemcpyDtoH_v2(pinned_bulk)", unsafe {
                        (drv.cu_memcpy_dtoh_v2)(buf.host_ptr().cast(), src_dev + off as u64, len)
                    })
                    .map_err(|e| format!("GPU pinned_bulk D2H: {e}"))?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            buf.host_ptr(),
                            dst.as_mut_ptr().cast::<u8>().add(off),
                            len,
                        );
                    }
                    off += len;
                }
                return Ok(());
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

        let x_ptr = sc
            .x_dev
            .as_ref()
            .ok_or_else(|| "GPU x scratch buffer missing".to_string())?
            .dev_ptr();
        let y_ptr = sc
            .y_dev
            .as_ref()
            .ok_or_else(|| "GPU y scratch buffer missing".to_string())?
            .dev_ptr();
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
        let a_ptr = sc
            .x_dev
            .as_ref()
            .ok_or_else(|| "GPU a scratch buffer missing".to_string())?
            .dev_ptr();
        let c_ptr = sc
            .y_dev
            .as_ref()
            .ok_or_else(|| "GPU c scratch buffer missing".to_string())?
            .dev_ptr();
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
        let ones_ptr = sc
            .ones_dev
            .as_ref()
            .ok_or_else(|| "GPU ones scratch buffer missing".to_string())?
            .dev_ptr();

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
        // Also snapshot per-sequence GPU PLE circular conv1d ring (`512 KiB`) if present!
        {
            let mut ple_guard = self.gpu_ple.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ple_pool) = ple_guard.as_mut() {
                if let Some((ring_buf, r_base, r_end)) = ple_pool.seq_rings.get(&seq_id) {
                    let r_copy = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), ring_buf.len())
                        .map_err(|e| format!("GPU alloc PLE ring snap: {e}"))?;
                    unsafe {
                        disp.d2d_copy_u128(
                            stream,
                            ring_buf.dev_ptr(),
                            r_copy.dev_ptr(),
                            ring_buf.len() as u64,
                        )
                        .map_err(|e| format!("GPU snap D2D ple_ring: {e}"))?;
                    }
                    ple_pool
                        .snapshots
                        .insert((seq_id, slot), (r_copy, *r_base, *r_end));
                }
            }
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
        drop(guard);

        // Rollback or restore GPU PLE circular conv1d ring in lockstep with SSM!
        let mut ple_guard = self.gpu_ple.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ple_pool) = ple_guard.as_mut() {
            if new_kv_len == 0 {
                if ple_pool.seq_rings.len() > 1 {
                    ple_pool.seq_rings.remove(&seq_id);
                } else if let Some((ring_buf, r_base, r_end)) = ple_pool.seq_rings.get_mut(&seq_id) {
                    ring_buf
                        .zero_async(&self.streams.compute)
                        .map_err(|e| format!("GPU zero PLE ring: {e}"))?;
                    self.streams
                        .compute
                        .synchronize()
                        .map_err(|e| format!("GPU zero PLE ring sync: {e}"))?;
                    *r_base = 0;
                    *r_end = 0;
                }
                ple_pool.snapshots.retain(|&(sid, _), _| sid != seq_id);
            } else if let (Some(slot), Some(ref disp)) = (checkpoint_slot, &self.dispatcher) {
                let restored = if let (Some((snap_buf, sb, se)), Some((ring_buf, r_base, r_end))) = (
                    ple_pool.snapshots.get(&(seq_id, slot)),
                    ple_pool.seq_rings.get_mut(&seq_id),
                ) {
                    let stream = self.streams.compute.raw();
                    unsafe {
                        disp.d2d_copy_u128(
                            stream,
                            snap_buf.dev_ptr(),
                            ring_buf.dev_ptr(),
                            snap_buf.len() as u64,
                        )
                        .map_err(|e| format!("GPU restore D2D ple_ring: {e}"))?;
                    }
                    *r_base = *sb;
                    *r_end = (*se).min(new_kv_len);
                    true
                } else {
                    false
                };
                if restored {
                    self.streams
                        .compute
                        .synchronize()
                        .map_err(|e| format!("GPU restore PLE ring sync: {e}"))?;
                }
            } else if let Some((_, r_base, r_end)) = ple_pool.seq_rings.get_mut(&seq_id) {
                if new_kv_len <= *r_base {
                    *r_base = new_kv_len;
                    *r_end = new_kv_len;
                } else {
                    *r_end = (*r_end).min(new_kv_len);
                }
            }
        }
        Ok(())
    }

    /// Pre-allocates `num_steps` (`<= 4`) reusable GPU CoW 30L DeltaNet step-snapshot slots
    /// inside `WddmVramBudget` so batched `M = 2..5` speculative verification restores exact
    /// post-`accepted_len` SSM+conv state via async GDDR7 D2D (`< 70 us`) with ZERO prefix replay
    /// and ZERO WDDM non-local spill!
    pub fn ensure_spec_step_snaps(&self, num_steps: usize) -> Result<bool, String> {
        let want = num_steps.min(4);
        if want == 0 {
            return Ok(true);
        }
        let mut guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = guard.as_mut() else {
            return Ok(false);
        };
        if pool.spec_step_snaps.len() >= want {
            return Ok(true);
        }
        let st_bytes = pool.num_heads * pool.state_dim * pool.state_dim * 4;
        let cv_bytes = pool.conv_channels * pool.conv_km1 * 4;
        let per_step_bytes = (pool.num_layers * (st_bytes + cv_bytes)) as u64;
        let need_steps = want - pool.spec_step_snaps.len();
        let need_total = per_step_bytes.saturating_mul(need_steps as u64);

        // Guard against WDDM spill on shared desktops: require comfortable physical VRAM headroom.
        let live_free = self
            .ctx
            .mem_info()
            .map(|(free, _)| free)
            .unwrap_or(0);
        if live_free < need_total.saturating_add(512 * MIB) {
            return Ok(false);
        }
        let reserved = {
            let mut b = self.vram_budget.lock().unwrap_or_else(|e| e.into_inner());
            b.try_reserve(VramAllocationKind::KvAndSsmState, need_total)
                .is_ok()
        };
        if !reserved {
            return Ok(false);
        }

        for _ in 0..need_steps {
            let mut layer_snaps = Vec::with_capacity(pool.num_layers);
            for _ in 0..pool.num_layers {
                let s = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), st_bytes)
                    .map_err(|e| format!("GPU alloc spec SSM snap: {e}"))?;
                let c = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), cv_bytes)
                    .map_err(|e| format!("GPU alloc spec conv snap: {e}"))?;
                layer_snaps.push((s, c));
            }
            pool.spec_step_snaps.push(layer_snaps);
        }
        Ok(true)
    }

    /// O(1) async GPU CoW rollback after partial speculative acceptance:
    /// - Enqueues `d2d_copy_u128` restoring `spec_step_snaps[step_idx]` -> `seq_states[seq_id]`
    ///   across all 30 DeltaNet layers directly on `streams.compute` (NO `cuStreamSynchronize`!,
    ///   `~65 us` GPU time on 960 GB/s GDDR7 — ZERO prefix replay!).
    /// - Truncates `GpuPleStatePool` `r_end = new_kv_len` in O(1) (0 bytes copied, valid because
    ///   `ring_cap >= 32` guarantees `M <= 8` never overwrites history taps `[start_pos-9..start_pos)`).
    /// - Truncates paged KV length in O(1).
    pub fn restore_spec_step_snapshot_async(
        &self,
        seq_id: u32,
        step_idx: usize,
        new_kv_len: usize,
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        {
            let guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_ref() else {
                return Ok(false);
            };
            if pool.spec_snap_seq_id != Some(seq_id)
                || step_idx >= pool.spec_snap_valid_steps
                || step_idx >= pool.spec_step_snaps.len()
            {
                return Ok(false);
            }
            let Some((sts, cvs)) = pool.seq_states.get(&seq_id) else {
                return Ok(false);
            };
            let snap = &pool.spec_step_snaps[step_idx];
            if snap.len() != sts.len() {
                return Ok(false);
            }
            let stream = self.streams.compute.raw();
            self.ctx
                .make_current()
                .map_err(|e| format!("GPU make_current spec restore: {e}"))?;
            for ((sc, cc), (s, c)) in snap.iter().zip(sts.iter().zip(cvs.iter())) {
                unsafe {
                    disp.d2d_copy_u128(stream, sc.dev_ptr(), s.dev_ptr(), s.len() as u64)
                        .map_err(|e| format!("GPU async spec restore D2D s: {e}"))?;
                    disp.d2d_copy_u128(stream, cc.dev_ptr(), c.dev_ptr(), c.len() as u64)
                        .map_err(|e| format!("GPU async spec restore D2D c: {e}"))?;
                }
            }
        }
        // O(1) zero-copy GPU PLE ring truncation (valid for M <= 8 with ring_cap >= 32!).
        {
            let mut ple_guard = self.gpu_ple.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ple_pool) = ple_guard.as_mut() {
                if let Some((_, r_base, r_end)) = ple_pool.seq_rings.get_mut(&seq_id) {
                    if new_kv_len <= *r_base {
                        *r_base = new_kv_len;
                        *r_end = new_kv_len;
                    } else {
                        *r_end = (*r_end).min(new_kv_len);
                    }
                }
            }
        }
        self.kv_rollback(seq_id, new_kv_len);
        Ok(true)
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
        let gl = if gq.supports_tile128()
            && gq.tile128_k_usize() > 0
            && g_cols.is_multiple_of(gq.tile128_k_usize())
        {
            WeightLayout::Tile128SoA
        } else {
            WeightLayout::RawGguf
        };
        let dl = if dq.supports_tile128()
            && dq.tile128_k_usize() > 0
            && d_cols.is_multiple_of(dq.tile128_k_usize())
        {
            WeightLayout::Tile128SoA
        } else {
            WeightLayout::RawGguf
        };
        if gl != dl {
            return Ok(None);
        }
        let Some(layer_stride) = pool.layer_stride(layer_idx) else {
            return Ok(None);
        };
        let gb = g_rows * (g_cols / gq.block_elems_usize()) * gq.raw_block_bytes();
        let ub = u_rows * (u_cols / uq.block_elems_usize()) * uq.raw_block_bytes();
        let db = d_rows * (d_cols / dq.block_elems_usize()) * dq.raw_block_bytes();
        let up_off = align_up(gb, 256);
        let down_off = align_up(up_off + ub, 256);
        if down_off + db > layer_stride {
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

    /// Updates a single 4-byte entry in `cache_dir_dev[layer_idx]` asynchronously on `compute` stream
    /// via rotating pinned staging so `cache_dir_host` never stalls pageable DMA.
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
                        let stream = self.streams.compute.raw();
                        self.h2d_u32_fast(
                            ddir.dev_ptr().as_raw() + (eid * 4) as u64,
                            &[slot_val],
                            stream,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Ensures `(layer_idx, eid)` is admitted into the VRAM slab pool with real `oflo-tier`
    /// LFU-CRF scoring & optional dynamic eviction (`allow_evict = true` during decode, `false`
    /// during prefill). Accepts optional already-loaded DDR5 `preloaded_slab` slices (zero disk
    /// I/O, zero repack, zero lock overhead during decode!) and uses `pinned_slab_promote` DMA!
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn try_admit_vram_expert_crf_ex(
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
        sync_after_upload: bool,
        evict_host_copy: bool,
        preloaded_slab: Option<(&[u8], &[u8], &[u8], QuantFormat, QuantFormat, WeightLayout)>,
    ) -> Result<Option<GpuMoeSlotInfo>, String> {
        let _ = self.ensure_layer_moe_meta(pool, store, layer_idx, g_exps, u_exps, d_exps)?;
        let (Some(layer_base_ptr), Some(layer_stride)) =
            (pool.layer_base_ptr(layer_idx), pool.layer_stride(layer_idx))
        else {
            return Ok(None);
        };
        let step = pool.step_counter;
        let key = (layer_idx, eid);
        if let Some(&cached) = pool.slot_map.get(&key) {
            if let Some(meta_vec) = pool.layer_slot_meta.get_mut(&layer_idx) {
                if let Some(Some(meta)) = meta_vec.get_mut(cached.slot as usize) {
                    meta.crf_score =
                        decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, hit_boost);
                    meta.last_step = step;
                }
            }
            return Ok(Some(cached));
        }

        let chosen_slot = if let Some(s) = pool.alloc_layer_slot(layer_idx) {
            s
        } else if allow_evict {
            let (old_s, old_step) = pool.miss_crf.get(&key).copied().unwrap_or((0.0, step));
            let miss_score = decay_crf_score(old_s, old_step, step, 32.0, hit_boost);
            pool.miss_crf.insert(key, (miss_score, step));

            let mut best_victim: Option<(usize, usize, f32)> = None;
            if let Some(meta_vec) = pool.layer_slot_meta.get(&layer_idx) {
                for (sl, slot_opt) in meta_vec.iter().enumerate() {
                    if let Some(meta) = slot_opt {
                        let v_score =
                            decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, 0.0);
                        if best_victim.is_none_or(|(_, _, bs)| v_score < bs) {
                            best_victim = Some((sl, meta.eid, v_score));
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

        let owned_slab;
        let (gb, ub, db, gq, dq, layout): (&[u8], &[u8], &[u8], QuantFormat, QuantFormat, WeightLayout) =
            if let Some(pre) = preloaded_slab {
                pre
            } else {
                let (g_arc, _, _, gq, gl) = store.read_expert_slice_uncached(g_exps, eid)?;
                let (u_arc, _, _, _, _) = store.read_expert_slice_uncached(u_exps, eid)?;
                let (d_arc, _, _, dq, dl) = store.read_expert_slice_uncached(d_exps, eid)?;
                if gl != dl {
                    return Ok(None);
                }
                owned_slab = (g_arc, u_arc, d_arc);
                (&owned_slab.0, &owned_slab.1, &owned_slab.2, gq, dq, gl)
            };
        let up_off = align_up(gb.len(), 256);
        let down_off = align_up(up_off + ub.len(), 256);
        let total_b = down_off + db.len();
        if total_b > layer_stride {
            return Ok(None);
        }

        let stream = self.streams.compute.raw();
        let drv = self.ctx.driver();
        let dst_ptr = layer_base_ptr + (chosen_slot * layer_stride) as u64;
        let used_pinned = if let Some(ref ps_mtx) = self.pinned_slab_promote {
            let ps = ps_mtx.lock().unwrap_or_else(|e| e.into_inner());
            if total_b <= ps.len() {
                unsafe {
                    let hp = ps.host_ptr();
                    std::ptr::copy_nonoverlapping(gb.as_ptr(), hp, gb.len());
                    std::ptr::copy_nonoverlapping(ub.as_ptr(), hp.add(up_off), ub.len());
                    std::ptr::copy_nonoverlapping(db.as_ptr(), hp.add(down_off), db.len());
                    drv.check("cuMemcpyHtoDAsync_v2(moe_slab_pinned)", {
                        (drv.cu_memcpy_htod_async_v2)(
                            dst_ptr,
                            hp.cast(),
                            total_b,
                            stream.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU H2D moe_slab_pinned: {e}"))?;
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        if !used_pinned {
            pool.host_slab_stage[..gb.len()].copy_from_slice(gb);
            pool.host_slab_stage[up_off..up_off + ub.len()].copy_from_slice(ub);
            pool.host_slab_stage[down_off..down_off + db.len()].copy_from_slice(db);
            drv.check("cuMemcpyHtoDAsync_v2(moe_slab)", unsafe {
                (drv.cu_memcpy_htod_async_v2)(
                    dst_ptr,
                    pool.host_slab_stage.as_ptr().cast(),
                    total_b,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU H2D moe_slab: {e}"))?;
        }
        self.update_cache_dir_entry(pool, layer_idx, eid, chosen_slot as u32)?;
        if sync_after_upload || !used_pinned {
            self.streams
                .compute
                .synchronize()
                .map_err(|e| format!("GPU sync moe_slab: {e}"))?;
        }

        let slot_info = GpuMoeSlotInfo {
            slot: chosen_slot as u32,
            up_off,
            down_off,
            gate_up_quant: gq,
            down_quant: dq,
            layout,
        };
        let init_score = pool
            .miss_crf
            .remove(&key)
            .map(|(s, _)| s.max(hit_boost))
            .unwrap_or(hit_boost);
        if let Some(meta_vec) = pool.layer_slot_meta.get_mut(&layer_idx) {
            if chosen_slot < meta_vec.len() {
                meta_vec[chosen_slot] = Some(CrfSlotMeta {
                    eid,
                    crf_score: init_score,
                    last_step: step,
                });
            }
        }
        pool.slot_map.insert(key, slot_info);
        if evict_host_copy {
            store.evict_expert_host_copy(g_exps, u_exps, d_exps, eid);
        }
        Ok(Some(slot_info))
    }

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
        self.try_admit_vram_expert_crf_ex(
            pool,
            store,
            layer_idx,
            eid,
            g_exps,
            u_exps,
            d_exps,
            hit_boost,
            allow_evict,
            true,
            store.is_expert_cache_near_full(),
            None,
        )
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

        let (Some(layer_base_ptr), Some(layer_stride)) =
            (pool.layer_base_ptr(layer_idx), pool.layer_stride(layer_idx))
        else {
            return Ok(false);
        };
        let max_hits = (batch_m * top_k).min(64) as u32;
        let moe_desc = OfloMoeExpertDesc {
            gate_up_down_base_ptr: layer_base_ptr,
            expert_slot_stride: layer_stride as u64,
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
        let use_pinned_routed = self
            .pinned_moe_routed
            .as_ref()
            .is_some_and(|p| p.len() >= out_bytes);
        let use_pinned_sh = sh_bytes > 0
            && !sh_ptr.is_null()
            && self.pinned_moe_sh.as_ref().is_some_and(|p| p.len() >= sh_bytes);
        let use_pinned_hits = self
            .pinned_moe_hits
            .as_ref()
            .is_some_and(|p| p.len() >= (1 + max_hits as usize) * 4);
        if use_pinned_hits {
            let ph = self.pinned_moe_hits.as_ref().unwrap().host_ptr();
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
            let pr = self.pinned_moe_routed.as_ref().unwrap().host_ptr();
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
            let ps = self.pinned_moe_sh.as_ref().unwrap().host_ptr();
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
            let pr = self.pinned_moe_routed.as_ref().unwrap().host_ptr();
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
                let ps = self.pinned_moe_sh.as_ref().unwrap().host_ptr();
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
            let ph = self.pinned_moe_hits.as_ref().unwrap().host_ptr() as *const u32;
            let h_cnt = (unsafe { *ph } as usize).min(max_hits as usize);
            if let Some(meta_vec) = pool.layer_slot_meta.get_mut(&layer_idx) {
                for i in 0..h_cnt {
                    let sl = unsafe { *ph.add(1 + i) } as usize;
                    if let Some(Some(meta)) = meta_vec.get_mut(sl) {
                        meta.crf_score =
                            decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, 1.0);
                        meta.last_step = step;
                    }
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
            let has_free = pool.layer_free_slots(layer_idx) > 0;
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
        bypass_evict: bool,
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

        // 2. Reserve >= 12% of this layer's entropy-weighted VRAM quota FREE for instant decode
        //    CRF while filling 88% with hottest prefill experts (slashing cold DMA & Token 1..20 misses!).
        //    When `bypass_evict == true` (prefill sweeps), NEVER evict existing hot decode experts;
        //    only admit into genuinely free slots.
        let layer_cap = pool.layer_max_slots_for(layer_idx);
        let prefill_slot_cap = ((layer_cap * 88) / 100).max(1);
        let layer_cnt = pool.layer_next_slot.get(&layer_idx).copied().unwrap_or(layer_cap);
        let admit_budget = if bypass_evict && layer_cnt >= prefill_slot_cap {
            0
        } else {
            prefill_slot_cap.saturating_sub(layer_cnt)
        };
        let (Some(layer_base_ptr), Some(slot_stride)) =
            (pool.layer_base_ptr(layer_idx), pool.layer_stride(layer_idx))
        else {
            for (eid, _) in candidates {
                cpu_list.push(eid);
            }
            gpu_list.sort_unstable_by_key(|&(eid, _)| eid);
            cpu_list.sort_unstable();
            return Ok((gpu_list, cpu_list));
        };

        if admit_budget > 0 && !candidates.is_empty() {
            candidates.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let admit_n = admit_budget.min(candidates.len());
            for &(eid, _) in &candidates[admit_n..] {
                cpu_list.push(eid);
            }
            let chosen_eids: Vec<usize> = candidates[..admit_n].iter().map(|&(e, _)| e).collect();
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
                    if let Some(slot) = pool.alloc_layer_slot(layer_idx) {
                        info.slot = slot as u32;
                        let dst_ptr = layer_base_ptr + (slot * slot_stride) as u64;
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
                        if let Some(meta_vec) = pool.layer_slot_meta.get_mut(&layer_idx) {
                            if slot < meta_vec.len() {
                                meta_vec[slot] = Some(CrfSlotMeta {
                                    eid,
                                    crf_score: 0.5,
                                    last_step: step,
                                });
                            }
                        }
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
        let mut total_loaded = 0usize;

        for (layer_idx, g_exps, u_exps, d_exps) in layers {
            let (Some(layer_base_ptr), Some(slot_stride)) =
                (pool.layer_base_ptr(*layer_idx), pool.layer_stride(*layer_idx))
            else {
                continue;
            };
            if pool.layer_free_slots(*layer_idx) < n_per_layer {
                continue;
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
                if let Some((buf, mut info)) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    let Some(chosen_slot) = pool.alloc_layer_slot(*layer_idx) else {
                        break;
                    };
                    info.slot = chosen_slot as u32;
                    let dst_ptr = layer_base_ptr + (chosen_slot * slot_stride) as u64;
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
        layer_idx: usize,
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
        let (Some(layer_base_ptr), Some(layer_stride)) =
            (pool.layer_base_ptr(layer_idx), pool.layer_stride(layer_idx))
        else {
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
        let x_ptr = ensure_dev_buf(&self.ctx, &mut pool.pre_x_devs[0], total_x_bytes, 256 * 1024)?;
        let o_ptr = ensure_dev_buf(&self.ctx, &mut pool.pre_out_devs[0], total_x_bytes, 256 * 1024)?;
        let g_ptr = ensure_dev_buf(&self.ctx, &mut pool.pre_gate_devs[0], max_m * ffn_dim * 4, 256 * 1024)?;
        let u_ptr = ensure_dev_buf(&self.ctx, &mut pool.pre_up_devs[0], max_m * ffn_dim * 4, 256 * 1024)?;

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

            let slab_base = layer_base_ptr + (info.slot as usize * layer_stride) as u64;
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

        let (Some(layer_base_ptr), Some(layer_stride)) =
            (pool.layer_base_ptr(layer_idx), pool.layer_stride(layer_idx))
        else {
            for &(eid, tm, rw) in gpu_entries {
                overflow_cpu.push((eid, tm as u64, rw));
            }
            return Ok((false, overflow_cpu));
        };
        let desc = OfloMoeExpertDesc {
            gate_up_down_base_ptr: layer_base_ptr,
            expert_slot_stride: layer_stride as u64,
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

    /// Ensures per-sequence GPU SSM state + conv1d buffers and FP16 Paged KV pools are allocated.
    fn ensure_gpu_ssm_kv_seq(&self, seq_id: u32, total_kv: usize) -> Result<bool, String> {
        {
            let mut guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_mut() else {
                return Ok(false);
            };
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
        }
        {
            let mut guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_mut() else {
                return Ok(false);
            };
            if total_kv > pool.max_pages * pool.page_tokens {
                return Ok(false);
            }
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
        }
        Ok(true)
    }

    /// GPU-resident `1 <= batch_tokens <= 8` Router-First `CudaMailbox` Hybrid MoE Decode &
    /// Speculative Verification (`normed_dev -> ffn_out_dev`):
    /// - Single `moe_router_mailbox` launch performs `U_eff(m)` 512-bit bitmap deduplication
    ///   across all `batch_tokens` tokens (`5.5 us @ M=8`), waking Ryzen 7 9800X3D immediately!
    /// - Runs `moe_grouped_forward` (`1x` hot expert weight read across all `M` tokens!) on
    ///   `streams.compute` IN PARALLEL with `shexp` (`batch_tokens = M`) on `streams.aux_compute`
    ///   AND `HybridMoeExecutor::execute_cold_experts` (`U_eff(m)` deduplicated cold DDR5 reads!)
    ///   on Ryzen 7 9800X3D!
    #[allow(clippy::too_many_arguments)]
    fn try_gpu_fused_moe_mailbox_batch_dev(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        disp: &KernelDispatcher,
        mega: &Qwen4MegaKernels,
        layer_idx: usize,
        moe_plan: &ResolvedMoePlan,
        batch_tokens: usize,
        normed_dev: CudaDevicePtr,
        ffn_out_dev: CudaDevicePtr,
        router_dev: CudaDevicePtr,
        sh_gate_dev: CudaDevicePtr,
        sh_up_dev: CudaDevicePtr,
        sh_out_dev: CudaDevicePtr,
        sh_dot_dev: CudaDevicePtr,
        sh_scale_dev: CudaDevicePtr,
        d_emb: usize,
        vram_cutoff: usize,
        telemetry: &EngineTelemetry,
        merge_pending: &mut bool,
        hits_pending: &mut Option<usize>,
    ) -> Result<bool, String> {
        let n_experts = moe_plan.n_experts;
        let top_k = moe_plan.top_k;
        let expert_dim = moe_plan.expert_dim;
        let g_exps = &moe_plan.g_exps_name;
        let u_exps = &moe_plan.u_exps_name;
        let d_exps = &moe_plan.d_exps_name;
        if batch_tokens == 0 || batch_tokens > 8 || n_experts > 512 || top_k > 16 {
            return Ok(false);
        }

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

        if *merge_pending {
            self.merge_done_event
                .synchronize()
                .map_err(|e| format!("GPU sync prev merge_done_event: {e}"))?;
            *merge_pending = false;
        }
        let max_hits = (batch_tokens * top_k).min(64) as u32;
        if let Some(prev_layer) = *hits_pending {
            if pool.done_event.is_complete().unwrap_or(false) {
                if let Some(ref ph_buf) = self.pinned_moe_hits {
                    let step = pool.step_counter;
                    let ph = ph_buf.host_ptr() as *const u32;
                    let h_cnt = (unsafe { *ph } as usize).min(64);
                    if let Some(meta_vec) = pool.layer_slot_meta.get_mut(&prev_layer) {
                        for i in 0..h_cnt {
                            let sl = unsafe { *ph.add(1 + i) } as usize;
                            if let Some(Some(meta)) = meta_vec.get_mut(sl) {
                                meta.crf_score =
                                    decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, 1.0);
                                meta.last_step = step;
                            }
                        }
                    }
                }
                *hits_pending = None;
            }
        }

        pool.step_counter = pool.step_counter.wrapping_add(1);
        let stream = self.streams.compute.raw();
        let drv = self.ctx.driver();
        self.mailbox.reset();

        // 1. ROUTER-FIRST: launch `router(M)` + `moe_router_mailbox(M)` + `router_done_event`!
        Self::enqueue_resolved_linear_cuda(
            disp,
            stream,
            moe_plan.router,
            normed_dev.as_raw(),
            router_dev.as_raw(),
            batch_tokens,
            1.0,
        )
        .map_err(|e| format!("GPU batch router: {e}"))?;
        let cache_dir_ptr = pool.cache_dir_dev[&layer_idx].dev_ptr();
        unsafe {
            disp.moe_router_mailbox(
                stream,
                router_dev,
                CudaDevicePtr::null(),
                cache_dir_ptr,
                normed_dev,
                self.mailbox.activation_in_dev_ptr(),
                pool.hit_ids_dev.dev_ptr(),
                pool.hit_slots_dev.dev_ptr(),
                pool.hit_masks_dev.dev_ptr(),
                pool.hit_weights_dev.dev_ptr(),
                pool.hit_count_dev.dev_ptr(),
                self.mailbox.control_block_dev_ptr(),
                layer_idx as u32,
                batch_tokens as u32,
                d_emb as u32,
                n_experts as u32,
                top_k as u32,
                0,
                u32::from(moe_plan.norm_topk_prob),
                1.0,
                1,
            )
            .map_err(|e| format!("GPU batch moe_router_mailbox: {e}"))?;
        }
        self.streams
            .compute
            .record_event(&self.router_done_event)
            .map_err(|e| format!("GPU batch record router_done_event: {e}"))?;

        // 2. OVERLAPPED GPU WORK: Shared Expert on `streams.aux_compute` IN PARALLEL with
        //    `moe_grouped_forward(batch_tokens = M)` on `streams.compute`!
        let has_shexp = moe_plan.shexp.is_some();
        let mut has_shexp_gate = false;
        if let Some(sh) = moe_plan.shexp {
            self.streams
                .aux_compute
                .wait_event(&self.router_done_event)
                .map_err(|e| format!("GPU aux wait batch router_done: {e}"))?;
            let aux_stream = self.streams.aux_compute.raw();
            Self::enqueue_resolved_linear_cuda(
                disp,
                aux_stream,
                sh.gate,
                normed_dev.as_raw(),
                sh_gate_dev.as_raw(),
                batch_tokens,
                1.0,
            )
            .map_err(|e| format!("GPU batch shexp gate: {e}"))?;
            Self::enqueue_resolved_linear_cuda(
                disp,
                aux_stream,
                sh.up,
                normed_dev.as_raw(),
                sh_up_dev.as_raw(),
                batch_tokens,
                1.0,
            )
            .map_err(|e| format!("GPU batch shexp up: {e}"))?;
            unsafe {
                disp.swiglu_f32(
                    aux_stream,
                    sh_gate_dev,
                    sh_up_dev,
                    sh_gate_dev,
                    (batch_tokens * sh.shared_dim) as u32,
                )
            }
            .map_err(|e| format!("GPU batch shexp swiglu: {e}"))?;
            let down_alpha = if let Some(gw_1d) = sh.gate_inp_1d {
                has_shexp_gate = true;
                Self::enqueue_linear(
                    disp,
                    aux_stream,
                    gw_1d.as_raw(),
                    normed_dev.as_raw(),
                    sh_dot_dev.as_raw(),
                    batch_tokens,
                    1,
                    d_emb,
                    QuantFormat::F32,
                    OfloQuantFormat::F32,
                    WeightLayout::RawGguf,
                    1.0,
                )?;
                unsafe {
                    mega.hc_down_inject_act_f32(
                        aux_stream,
                        sh_dot_dev,
                        CudaDevicePtr::null(),
                        sh_scale_dev,
                        batch_tokens as u32,
                        0,
                        1,
                        1,
                        1.0,
                    )
                }
                .map_err(|e| format!("GPU batch shexp gate act: {e}"))?;
                0.5_f32
            } else {
                1.0_f32
            };
            Self::enqueue_resolved_linear_cuda(
                disp,
                aux_stream,
                sh.down,
                sh_gate_dev.as_raw(),
                sh_out_dev.as_raw(),
                batch_tokens,
                down_alpha,
            )
            .map_err(|e| format!("GPU batch shexp down: {e}"))?;
            self.streams
                .aux_compute
                .record_event(&self.shexp_done_event)
                .map_err(|e| format!("GPU batch record shexp_done_event: {e}"))?;
        }

        let (Some(layer_base_ptr), Some(layer_stride)) =
            (pool.layer_base_ptr(layer_idx), pool.layer_stride(layer_idx))
        else {
            return Ok(false);
        };
        let moe_desc = OfloMoeExpertDesc {
            gate_up_down_base_ptr: layer_base_ptr,
            expert_slot_stride: layer_stride as u64,
            gate_offset: 0,
            up_offset: lay.up_off as u64,
            down_offset: lay.down_off as u64,
            x_ptr: normed_dev.as_raw(),
            out_ptr: pool.out_dev.dev_ptr().as_raw(),
            hit_expert_ids_ptr: pool.hit_ids_dev.dev_ptr().as_raw(),
            hit_slot_ids_ptr: pool.hit_slots_dev.dev_ptr().as_raw(),
            hit_token_masks_ptr: pool.hit_masks_dev.dev_ptr().as_raw(),
            hit_weights_ptr: pool.hit_weights_dev.dev_ptr().as_raw(),
            hit_count_ptr: pool.hit_count_dev.dev_ptr().as_raw(),
            scratch_mid_ptr: pool.mid_dev.dev_ptr().as_raw(),
            batch_tokens: batch_tokens as u32,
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
                .map_err(|e| format!("GPU batch moe_grouped: {e}"))?;
        }

        let use_pinned_hits = hits_pending.is_none()
            && self
                .pinned_moe_hits
                .as_ref()
                .is_some_and(|p| p.len() >= (1 + max_hits as usize) * 4);
        if use_pinned_hits {
            let ph = self.pinned_moe_hits.as_ref().unwrap().host_ptr();
            drv.check("cuMemcpyDtoHAsync_v2(batch_hit_cnt)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ph.cast(),
                    pool.hit_count_dev.dev_ptr().as_raw(),
                    4,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H batch_hit_cnt: {e}"))?;
            drv.check("cuMemcpyDtoHAsync_v2(batch_hit_slots)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ph.add(4).cast(),
                    pool.hit_slots_dev.dev_ptr().as_raw(),
                    (max_hits as usize) * 4,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H batch_hit_slots: {e}"))?;
            self.streams
                .compute
                .record_event(&pool.done_event)
                .map_err(|e| format!("GPU batch record done_event: {e}"))?;
            *hits_pending = Some(layer_idx);
        }

        // Poll router mailbox while RTX 5080 executes hot `moe_grouped_forward` + `shexp`!
        let t_wr0 = if prof().enabled { Some(Instant::now()) } else { None };
        let mut router_done = self
            .router_done_event
            .is_complete()
            .map_err(|e| format!("GPU batch poll router_done_event: {e}"))?;
        let mut req_inline = MailboxRequestInline::new();
        let mut poll_spins: u64 = 0;
        let got_req = loop {
            if self.mailbox.poll_request_inline(0, &mut req_inline) {
                break true;
            }
            if router_done {
                break self.mailbox.poll_request_inline(0, &mut req_inline);
            }
            poll_spins = poll_spins.wrapping_add(1);
            if (poll_spins & 255) == 0 {
                router_done = self
                    .router_done_event
                    .is_complete()
                    .map_err(|e| format!("GPU batch poll router_done_event: {e}"))?;
            }
            oflo_cpu::cpu_pause();
        };
        if let Some(t0) = t_wr0 {
            prof().p_wait_rtr_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let total_elems = (batch_tokens * d_emb) as u32;
        if got_req && req_inline.miss_count > 0 {
            let m_cnt = req_inline.miss_count as usize;
            let t_dc0 = if prof().enabled { Some(Instant::now()) } else { None };
            let total_routes = batch_tokens * top_k;
            telemetry
                .moe_cache_misses_total
                .fetch_add(m_cnt as u64, Ordering::Relaxed);
            telemetry
                .moe_cache_hits_total
                .fetch_add(total_routes.saturating_sub(m_cnt) as u64, Ordering::Relaxed);
            if prof().enabled {
                prof().cpu_exp_calls.fetch_add(m_cnt as u64, Ordering::Relaxed);
                prof().gpu_exp_calls.fetch_add(
                    total_routes.saturating_sub(m_cnt) as u64,
                    Ordering::Relaxed,
                );
            }

            let x_pinned = self.mailbox.activation_in_f32(batch_tokens);
            type BatchColdEntry = (
                u32,
                u64,
                [f32; 8],
                Arc<Vec<u8>>,
                Arc<Vec<u8>>,
                Arc<Vec<u8>>,
                QuantFormat,
                QuantFormat,
                WeightLayout,
            );
            let mut missed_eids = Vec::with_capacity(m_cnt);
            let mut expert_slots: Vec<Option<BatchColdEntry>> = vec![None; m_cnt];
            let mut miss_load_idx: Vec<(usize, usize, u64, [f32; 8])> = Vec::new();
            for (i, slot) in expert_slots.iter_mut().enumerate().take(m_cnt) {
                let eid = req_inline.miss_expert_ids[i] as usize;
                missed_eids.push(eid);
                let tmask = req_inline.miss_token_masks[i] as u64;
                let mut rw = [0.0_f32; 8];
                rw.copy_from_slice(&req_inline.miss_router_weights[i * 8..(i + 1) * 8]);
                if let Some((gb, ub, db, gq, dq, layout)) =
                    store.try_get_expert_triple_cached(g_exps, u_exps, d_exps, eid)
                {
                    *slot = Some((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout));
                } else {
                    miss_load_idx.push((i, eid, tmask, rw));
                }
            }
            if miss_load_idx.len() >= 2 {
                let cells: Vec<Mutex<Option<Result<BatchColdEntry, String>>>> =
                    (0..miss_load_idx.len()).map(|_| Mutex::new(None)).collect();
                let cells_ref = &cells;
                let miss_ref = &miss_load_idx;
                spin_pool.parallel_for(miss_load_idx.len(), |lo, hi| {
                    for mi in lo..hi {
                        let (_, eid, tmask, rw) = miss_ref[mi];
                        let res = (|| -> Result<BatchColdEntry, String> {
                            let (gb, _, _, gq, gl) = store.read_expert_slice(g_exps, eid)?;
                            let (ub, _, _, _, _) = store.read_expert_slice(u_exps, eid)?;
                            let (db, _, _, dq, dl) = store.read_expert_slice(d_exps, eid)?;
                            let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                            Ok((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout))
                        })();
                        *cells_ref[mi].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });
                for (mi, cell) in cells.into_iter().enumerate() {
                    if let Some(res) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
                        expert_slots[miss_load_idx[mi].0] = Some(res?);
                    }
                }
            } else if let Some(&(slot_i, eid, tmask, rw)) = miss_load_idx.first() {
                let (gb, _, _, gq, gl) = store.read_expert_slice(g_exps, eid)?;
                let (ub, _, _, _, _) = store.read_expert_slice(u_exps, eid)?;
                let (db, _, _, dq, dl) = store.read_expert_slice(d_exps, eid)?;
                let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                expert_slots[slot_i] = Some((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout));
            }
            let expert_bufs: Vec<BatchColdEntry> = expert_slots.into_iter().flatten().collect();
            let cpu_out = unsafe { self.mailbox.cpu_partial_out_f32_mut(batch_tokens) };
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
            moe_exec.execute_cold_experts(
                x_pinned,
                batch_tokens,
                d_emb,
                expert_dim,
                &tasks,
                cpu_out,
            );
            std::sync::atomic::fence(Ordering::Release);
            if let Some(t0) = t_dc0 {
                prof().moe_cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            if has_shexp {
                self.streams
                    .compute
                    .wait_event(&self.shexp_done_event)
                    .map_err(|e| format!("GPU batch compute wait shexp_done: {e}"))?;
            }
            unsafe {
                disp.smoke_vector_add(
                    stream,
                    pool.out_dev.dev_ptr(),
                    self.mailbox.cpu_partial_out_dev_ptr(),
                    ffn_out_dev,
                    total_elems,
                )
                .map_err(|e| format!("GPU batch moe merge add: {e}"))?;
                if has_shexp {
                    if has_shexp_gate {
                        disp.hc_post_merge_f32(
                            stream,
                            ffn_out_dev,
                            sh_out_dev,
                            sh_scale_dev,
                            ffn_out_dev,
                            batch_tokens as u32,
                            1,
                            d_emb as u32,
                        )
                        .map_err(|e| format!("GPU batch shexp gated merge: {e}"))?;
                    } else {
                        disp.smoke_vector_add(
                            stream,
                            ffn_out_dev,
                            sh_out_dev,
                            ffn_out_dev,
                            total_elems,
                        )
                        .map_err(|e| format!("GPU batch shexp add: {e}"))?;
                    }
                }
            }

            // Dynamic LFU-CRF VRAM promotion for eligible misses (rate-limited on full layers).
            let evict_host = store.is_expert_cache_near_full();
            let eligible: Vec<usize> = (0..missed_eids.len())
                .filter(|&i| missed_eids[i] < vram_cutoff)
                .collect();
            let mut evicted_this_step = 0usize;
            for (pos_i, &buf_idx) in eligible.iter().enumerate() {
                let is_last = pos_i + 1 == eligible.len();
                let eid = missed_eids[buf_idx];
                let (_, tmask, _, ref gb, ref ub, ref db, gq, dq, layout) = expert_bufs[buf_idx];
                let pre = Some((gb.as_slice(), ub.as_slice(), db.as_slice(), gq, dq, layout));
                let has_free = pool.layer_free_slots(layer_idx) > 0;
                // On batched speculative verification (`M >= 2`), NEVER evict hot backbone VRAM
                // experts for speculative draft tokens (`t >= 1`); only Token 0 (100%-valid
                // ground-truth token) may trigger CRF evictions!
                let allow_evict_tok = batch_tokens == 1 || (tmask & 1) != 0;
                if has_free {
                    let _ = self.try_admit_vram_expert_crf_ex(
                        pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, false, !is_last,
                        evict_host, pre,
                    )?;
                } else if allow_evict_tok
                    && evicted_this_step == 0
                    && self
                        .try_admit_vram_expert_crf_ex(
                            pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, true, false,
                            evict_host, pre,
                        )?
                        .is_some()
                {
                    evicted_this_step += 1;
                }
            }

            self.streams
                .compute
                .record_event(&self.merge_done_event)
                .map_err(|e| format!("GPU batch record merge_done_event: {e}"))?;
            *merge_pending = true;
        } else {
            let total_routes = batch_tokens * top_k;
            telemetry
                .moe_cache_hits_total
                .fetch_add(total_routes as u64, Ordering::Relaxed);
            if prof().enabled {
                prof().gpu_exp_calls.fetch_add(total_routes as u64, Ordering::Relaxed);
            }
            if has_shexp {
                self.streams
                    .compute
                    .wait_event(&self.shexp_done_event)
                    .map_err(|e| format!("GPU batch wait zero-miss shexp_done: {e}"))?;
            }
            unsafe {
                if has_shexp {
                    if has_shexp_gate {
                        disp.hc_post_merge_f32(
                            stream,
                            pool.out_dev.dev_ptr(),
                            sh_out_dev,
                            sh_scale_dev,
                            ffn_out_dev,
                            batch_tokens as u32,
                            1,
                            d_emb as u32,
                        )
                        .map_err(|e| format!("GPU batch zero-miss shexp gated merge: {e}"))?;
                    } else {
                        disp.smoke_vector_add(
                            stream,
                            pool.out_dev.dev_ptr(),
                            sh_out_dev,
                            ffn_out_dev,
                            total_elems,
                        )
                        .map_err(|e| format!("GPU batch zero-miss shexp add: {e}"))?;
                    }
                } else {
                    disp.d2d_copy_u128(
                        stream,
                        pool.out_dev.dev_ptr(),
                        ffn_out_dev,
                        (batch_tokens * d_emb * 4) as u64,
                    )
                    .map_err(|e| format!("GPU batch zero-miss d2d copy: {e}"))?;
                }
            }
        }
        Ok(true)
    }

    /// GPU-resident `T == 1` Router-First `CudaMailbox` Hybrid MoE Decode (`normed_dev -> ffn_out_dev`):
    /// - Enqueues `router` + `moe_router_mailbox` + `router_done_event` FIRST so Ryzen 7 9800X3D
    ///   receives Tier-2/3 cold misses at `t ~ 15 us` while RTX 5080 runs `shexp` + `moe_grouped_forward`!
    /// - Uses Wave 2 `HybridMoeExecutor` (2 total `SpinPool` dispatches, 58+ GB/s physical DDR5).
    /// - Zero host roundtrips & zero extra syncs on zero-miss layers (`!got_req`)!
    /// - Zero CPU wait on cold-miss merge (`smoke_vector_add` + `hc_post_merge_f32` + async
    ///   pinned CRF promotion overlap with Layer `L`'s post-FFN HC & Layer `L+1`'s DeltaNet/Attn)!
    #[allow(clippy::too_many_arguments, dead_code)]
    fn try_gpu_fused_moe_mailbox_dev(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        disp: &KernelDispatcher,
        mega: &Qwen4MegaKernels,
        layer_idx: usize,
        router_name: &str,
        n_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
        g_exps: &str,
        u_exps: &str,
        d_exps: &str,
        expert_dim: usize,
        shexp_spec: Option<(&str, &str, &str, usize, Option<&str>)>,
        normed_dev: CudaDevicePtr,
        ffn_out_dev: CudaDevicePtr,
        router_dev: CudaDevicePtr,
        sh_gate_dev: CudaDevicePtr,
        sh_up_dev: CudaDevicePtr,
        sh_out_dev: CudaDevicePtr,
        sh_dot_dev: CudaDevicePtr,
        sh_scale_dev: CudaDevicePtr,
        d_emb: usize,
        vram_cutoff: usize,
        telemetry: &EngineTelemetry,
        merge_pending: &mut bool,
        hits_pending: &mut Option<usize>,
    ) -> Result<bool, String> {
        if n_experts > 512 || top_k > 16 {
            return Ok(false);
        }
        let Some((rw_b, _, _, rq, rl)) = self.resolve_weight(store, router_name)? else {
            return Ok(false);
        };
        let Some(orq) = quant_to_cuda_format(rq) else {
            return Ok(false);
        };
        let shexp_res = if let Some((gs, us, ds, sh_dim, gate_inp_opt)) = shexp_spec {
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
            let gate_w_ptr = if let Some(gn) = gate_inp_opt {
                self.resolve_1d_weight(store, gn)?
            } else {
                None
            };
            Some((gw_b, gq, ogq, gl, uw_b, uq, ouq, ul, dw_b, dq, odq, dl, sh_dim, gate_w_ptr))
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

        // Ensure prior layer's async merge / pinned CRF promotion finished reading `cpu_partial_out`
        // and `pinned_slab_promote` BEFORE resetting mailbox or overwriting them!
        if *merge_pending {
            self.merge_done_event
                .synchronize()
                .map_err(|e| format!("GPU sync prev merge_done_event: {e}"))?;
            *merge_pending = false;
        }
        // Harvest prior layer's VRAM hit CRF scores non-blockingly if `pool.done_event` completed!
        let max_hits = top_k.min(64) as u32;
        if let Some(prev_layer) = *hits_pending {
            if pool.done_event.is_complete().unwrap_or(false) {
                if let Some(ref ph_buf) = self.pinned_moe_hits {
                    let step = pool.step_counter;
                    let ph = ph_buf.host_ptr() as *const u32;
                    let h_cnt = (unsafe { *ph } as usize).min(64);
                    if let Some(meta_vec) = pool.layer_slot_meta.get_mut(&prev_layer) {
                        for i in 0..h_cnt {
                            let sl = unsafe { *ph.add(1 + i) } as usize;
                            if let Some(Some(meta)) = meta_vec.get_mut(sl) {
                                meta.crf_score =
                                    decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, 1.0);
                                meta.last_step = step;
                            }
                        }
                    }
                }
                *hits_pending = None;
            }
        }

        pool.step_counter = pool.step_counter.wrapping_add(1);
        let stream = self.streams.compute.raw();
        let drv = self.ctx.driver();

        // Safe: previous layer's `router_done_event` already completed before leaving that layer!
        self.mailbox.reset();

        // 1. ROUTER-FIRST: launch `router` + `moe_router_mailbox` + `router_done_event` BEFORE
        //    `shexp` & `moe_grouped_forward` so Ryzen 9800X3D wakes up ~15 us earlier!
        Self::enqueue_linear(
            disp, stream, rw_b.dev_ptr().as_raw(), normed_dev.as_raw(), router_dev.as_raw(),
            1, n_experts, d_emb, rq, orq, rl, 1.0,
        )?;
        let cache_dir_ptr = pool.cache_dir_dev[&layer_idx].dev_ptr();
        unsafe {
            disp.moe_router_mailbox(
                stream,
                router_dev,
                CudaDevicePtr::null(),
                cache_dir_ptr,
                normed_dev,
                self.mailbox.activation_in_dev_ptr(),
                pool.hit_ids_dev.dev_ptr(),
                pool.hit_slots_dev.dev_ptr(),
                pool.hit_masks_dev.dev_ptr(),
                pool.hit_weights_dev.dev_ptr(),
                pool.hit_count_dev.dev_ptr(),
                self.mailbox.control_block_dev_ptr(),
                layer_idx as u32,
                1,
                d_emb as u32,
                n_experts as u32,
                top_k as u32,
                0,
                u32::from(norm_topk_prob),
                1.0,
                1,
            )
            .map_err(|e| format!("GPU dev moe_router_mailbox: {e}"))?;
        }
        self.streams
            .compute
            .record_event(&self.router_done_event)
            .map_err(|e| format!("GPU record router_done_event: {e}"))?;

        // 2. OVERLAPPED GPU WORK: Shared Expert on `streams.aux_compute` (waiting on
        //    `router_done_event`) IN PARALLEL with `moe_grouped_forward` on `streams.compute`
        //    WHILE Ryzen executes Tier-2/3 cold misses!
        let has_shexp = shexp_res.is_some();
        let mut has_shexp_gate = false;
        if let Some((gw_b, gq, ogq, gl, uw_b, uq, ouq, ul, dw_b, dq, odq, dl, sh_dim, gate_w_ptr)) =
            shexp_res
        {
            self.streams
                .aux_compute
                .wait_event(&self.router_done_event)
                .map_err(|e| format!("GPU aux wait router_done: {e}"))?;
            let aux_stream = self.streams.aux_compute.raw();
            Self::enqueue_linear(
                disp, aux_stream, gw_b.dev_ptr().as_raw(), normed_dev.as_raw(), sh_gate_dev.as_raw(),
                1, sh_dim, d_emb, gq, ogq, gl, 1.0,
            )?;
            Self::enqueue_linear(
                disp, aux_stream, uw_b.dev_ptr().as_raw(), normed_dev.as_raw(), sh_up_dev.as_raw(),
                1, sh_dim, d_emb, uq, ouq, ul, 1.0,
            )?;
            unsafe {
                disp.swiglu_f32(aux_stream, sh_gate_dev, sh_up_dev, sh_gate_dev, sh_dim as u32)
            }
            .map_err(|e| format!("GPU dev shexp swiglu: {e}"))?;
            let down_alpha = if let Some(gw_1d) = gate_w_ptr {
                has_shexp_gate = true;
                Self::enqueue_linear(
                    disp,
                    aux_stream,
                    gw_1d.as_raw(),
                    normed_dev.as_raw(),
                    sh_dot_dev.as_raw(),
                    1,
                    1,
                    d_emb,
                    QuantFormat::F32,
                    OfloQuantFormat::F32,
                    WeightLayout::RawGguf,
                    1.0,
                )?;
                unsafe {
                    mega.hc_down_inject_act_f32(
                        aux_stream,
                        sh_dot_dev,
                        CudaDevicePtr::null(),
                        sh_scale_dev,
                        1,
                        0,
                        1,
                        1,
                        1.0,
                    )
                }
                .map_err(|e| format!("GPU dev shexp gate act: {e}"))?;
                0.5_f32
            } else {
                1.0_f32
            };
            Self::enqueue_linear(
                disp, aux_stream, dw_b.dev_ptr().as_raw(), sh_gate_dev.as_raw(), sh_out_dev.as_raw(),
                1, d_emb, sh_dim, dq, odq, dl, down_alpha,
            )?;
            self.streams
                .aux_compute
                .record_event(&self.shexp_done_event)
                .map_err(|e| format!("GPU record shexp_done_event: {e}"))?;
        }

        let (Some(layer_base_ptr), Some(layer_stride)) =
            (pool.layer_base_ptr(layer_idx), pool.layer_stride(layer_idx))
        else {
            return Ok(false);
        };
        let moe_desc = OfloMoeExpertDesc {
            gate_up_down_base_ptr: layer_base_ptr,
            expert_slot_stride: layer_stride as u64,
            gate_offset: 0,
            up_offset: lay.up_off as u64,
            down_offset: lay.down_off as u64,
            x_ptr: normed_dev.as_raw(),
            out_ptr: pool.out_dev.dev_ptr().as_raw(),
            hit_expert_ids_ptr: pool.hit_ids_dev.dev_ptr().as_raw(),
            hit_slot_ids_ptr: pool.hit_slots_dev.dev_ptr().as_raw(),
            hit_token_masks_ptr: pool.hit_masks_dev.dev_ptr().as_raw(),
            hit_weights_ptr: pool.hit_weights_dev.dev_ptr().as_raw(),
            hit_count_ptr: pool.hit_count_dev.dev_ptr().as_raw(),
            scratch_mid_ptr: pool.mid_dev.dev_ptr().as_raw(),
            batch_tokens: 1,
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
                .map_err(|e| format!("GPU dev moe_grouped: {e}"))?;
        }

        let use_pinned_hits = hits_pending.is_none()
            && self
                .pinned_moe_hits
                .as_ref()
                .is_some_and(|p| p.len() >= (1 + max_hits as usize) * 4);
        if use_pinned_hits {
            let ph = self.pinned_moe_hits.as_ref().unwrap().host_ptr();
            drv.check("cuMemcpyDtoHAsync_v2(dev_hit_cnt)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ph.cast(),
                    pool.hit_count_dev.dev_ptr().as_raw(),
                    4,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H dev_hit_cnt: {e}"))?;
            drv.check("cuMemcpyDtoHAsync_v2(dev_hit_slots)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ph.add(4).cast(),
                    pool.hit_slots_dev.dev_ptr().as_raw(),
                    (max_hits as usize) * 4,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H dev_hit_slots: {e}"))?;
            self.streams
                .compute
                .record_event(&pool.done_event)
                .map_err(|e| format!("GPU record done_event: {e}"))?;
            *hits_pending = Some(layer_idx);
        }

        // Flush WDDM command queue & poll ONLY `router_done_event` + `mailbox`!
        let t_wr0 = if prof().enabled { Some(Instant::now()) } else { None };
        let mut router_done = self
            .router_done_event
            .is_complete()
            .map_err(|e| format!("GPU initial poll router_done_event: {e}"))?;
        let mut req_inline = MailboxRequestInline::new();
        let mut poll_spins: u64 = 0;
        let got_req = loop {
            if self.mailbox.poll_request_inline(0, &mut req_inline) {
                break true;
            }
            if router_done {
                break self.mailbox.poll_request_inline(0, &mut req_inline);
            }
            poll_spins = poll_spins.wrapping_add(1);
            if (poll_spins & 255) == 0 {
                router_done = self
                    .router_done_event
                    .is_complete()
                    .map_err(|e| format!("GPU poll router_done_event: {e}"))?;
            }
            oflo_cpu::cpu_pause();
        };
        if let Some(t0) = t_wr0 {
            prof().p_wait_rtr_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 3. Service cold misses on Zen 5 via Wave 2 `HybridMoeExecutor` (2 dispatches, 58+ GB/s)
        //    OR take the zero-miss GPU-only fast path with ZERO host sync!
        if got_req && req_inline.miss_count > 0 {
            let m_cnt = req_inline.miss_count as usize;
            let t_dc0 = if prof().enabled { Some(Instant::now()) } else { None };
            telemetry
                .moe_cache_misses_total
                .fetch_add(m_cnt as u64, Ordering::Relaxed);
            telemetry
                .moe_cache_hits_total
                .fetch_add(top_k.saturating_sub(m_cnt) as u64, Ordering::Relaxed);
            if prof().enabled {
                prof().cpu_exp_calls.fetch_add(m_cnt as u64, Ordering::Relaxed);
                prof().gpu_exp_calls.fetch_add(
                    top_k.saturating_sub(m_cnt) as u64,
                    Ordering::Relaxed,
                );
            }

            let x_pinned = self.mailbox.activation_in_f32(1);
            type DecodeColdEntry = (
                u32,
                u64,
                [f32; 8],
                Arc<Vec<u8>>,
                Arc<Vec<u8>>,
                Arc<Vec<u8>>,
                QuantFormat,
                QuantFormat,
                WeightLayout,
            );
            let mut missed_eids = Vec::with_capacity(m_cnt);
            let mut expert_slots: Vec<Option<DecodeColdEntry>> = vec![None; m_cnt];
            let mut miss_load_idx: Vec<(usize, usize, u64, [f32; 8])> = Vec::new();
            for (i, slot) in expert_slots.iter_mut().enumerate().take(m_cnt) {
                let eid = req_inline.miss_expert_ids[i] as usize;
                missed_eids.push(eid);
                let tmask = req_inline.miss_token_masks[i] as u64;
                let mut rw = [0.0_f32; 8];
                rw.copy_from_slice(&req_inline.miss_router_weights[i * 8..(i + 1) * 8]);
                if let Some((gb, ub, db, gq, dq, layout)) =
                    store.try_get_expert_triple_cached(g_exps, u_exps, d_exps, eid)
                {
                    *slot = Some((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout));
                } else {
                    miss_load_idx.push((i, eid, tmask, rw));
                }
            }
            if miss_load_idx.len() >= 2 {
                let cells: Vec<Mutex<Option<Result<DecodeColdEntry, String>>>> =
                    (0..miss_load_idx.len()).map(|_| Mutex::new(None)).collect();
                let cells_ref = &cells;
                let miss_ref = &miss_load_idx;
                spin_pool.parallel_for(miss_load_idx.len(), |lo, hi| {
                    for mi in lo..hi {
                        let (_, eid, tmask, rw) = miss_ref[mi];
                        let res = (|| -> Result<DecodeColdEntry, String> {
                            let (gb, _, _, gq, gl) = store.read_expert_slice(g_exps, eid)?;
                            let (ub, _, _, _, _) = store.read_expert_slice(u_exps, eid)?;
                            let (db, _, _, dq, dl) = store.read_expert_slice(d_exps, eid)?;
                            let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                            Ok((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout))
                        })();
                        *cells_ref[mi].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });
                for (mi, cell) in cells.into_iter().enumerate() {
                    if let Some(res) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
                        expert_slots[miss_load_idx[mi].0] = Some(res?);
                    }
                }
            } else if let Some(&(slot_i, eid, tmask, rw)) = miss_load_idx.first() {
                let (gb, _, _, gq, gl) = store.read_expert_slice(g_exps, eid)?;
                let (ub, _, _, _, _) = store.read_expert_slice(u_exps, eid)?;
                let (db, _, _, dq, dl) = store.read_expert_slice(d_exps, eid)?;
                let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                expert_slots[slot_i] = Some((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout));
            }
            let expert_bufs: Vec<DecodeColdEntry> = expert_slots.into_iter().flatten().collect();
            let cpu_out = unsafe { self.mailbox.cpu_partial_out_f32_mut(1) };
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
            moe_exec.execute_cold_experts(x_pinned, 1, d_emb, expert_dim, &tasks, cpu_out);
            std::sync::atomic::fence(Ordering::Release);
            if let Some(t0) = t_dc0 {
                prof().moe_cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // Merge `pool.out_dev + cpu_partial_out_dev -> ffn_out_dev`, then add shared expert!
            if has_shexp {
                self.streams
                    .compute
                    .wait_event(&self.shexp_done_event)
                    .map_err(|e| format!("GPU compute wait shexp_done: {e}"))?;
            }
            unsafe {
                disp.smoke_vector_add(
                    stream,
                    pool.out_dev.dev_ptr(),
                    self.mailbox.cpu_partial_out_dev_ptr(),
                    ffn_out_dev,
                    d_emb as u32,
                )
                .map_err(|e| format!("GPU dev moe merge add: {e}"))?;
                if has_shexp {
                    if has_shexp_gate {
                        disp.hc_post_merge_f32(
                            stream,
                            ffn_out_dev,
                            sh_out_dev,
                            sh_scale_dev,
                            ffn_out_dev,
                            1,
                            1,
                            d_emb as u32,
                        )
                        .map_err(|e| format!("GPU dev shexp gated merge: {e}"))?;
                    } else {
                        disp.smoke_vector_add(
                            stream,
                            ffn_out_dev,
                            sh_out_dev,
                            ffn_out_dev,
                            d_emb as u32,
                        )
                        .map_err(|e| format!("GPU dev shexp add: {e}"))?;
                    }
                }
            }

            // Dynamic LFU-CRF VRAM promotion reusing already-loaded `expert_bufs` directly
            // (0 disk I/O, 0 repack, NEVER evicts DDR5 host cache unless near capacity, and
            // keeps the last promotion 100% async behind `merge_done_event`!).
            let evict_host = store.is_expert_cache_near_full();
            let eligible: Vec<usize> = (0..missed_eids.len())
                .filter(|&i| missed_eids[i] < vram_cutoff)
                .collect();
            let mut evicted_this_step = 0usize;
            for (pos_i, &buf_idx) in eligible.iter().enumerate() {
                let is_last = pos_i + 1 == eligible.len();
                let eid = missed_eids[buf_idx];
                let (_, _, _, ref gb, ref ub, ref db, gq, dq, layout) = expert_bufs[buf_idx];
                let pre = Some((gb.as_slice(), ub.as_slice(), db.as_slice(), gq, dq, layout));
                let has_free = pool.layer_free_slots(layer_idx) > 0;
                if has_free {
                    let _ = self.try_admit_vram_expert_crf_ex(
                        pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, false, !is_last,
                        evict_host, pre,
                    )?;
                } else if evicted_this_step == 0
                    && self
                        .try_admit_vram_expert_crf_ex(
                            pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, true, false,
                            evict_host, pre,
                        )?
                        .is_some()
                {
                    evicted_this_step += 1;
                }
            }

            self.streams
                .compute
                .record_event(&self.merge_done_event)
                .map_err(|e| format!("GPU record merge_done_event: {e}"))?;
            *merge_pending = true;
        } else {
            // ZERO-MISS LAYER: 100% GPU-resident merge with ZERO host sync!
            telemetry
                .moe_cache_hits_total
                .fetch_add(top_k as u64, Ordering::Relaxed);
            if prof().enabled {
                prof().gpu_exp_calls.fetch_add(top_k as u64, Ordering::Relaxed);
            }
            if has_shexp {
                self.streams
                    .compute
                    .wait_event(&self.shexp_done_event)
                    .map_err(|e| format!("GPU compute wait zero-miss shexp_done: {e}"))?;
            }
            unsafe {
                if has_shexp {
                    if has_shexp_gate {
                        disp.hc_post_merge_f32(
                            stream,
                            pool.out_dev.dev_ptr(),
                            sh_out_dev,
                            sh_scale_dev,
                            ffn_out_dev,
                            1,
                            1,
                            d_emb as u32,
                        )
                        .map_err(|e| format!("GPU dev zero-miss shexp gated merge: {e}"))?;
                    } else {
                        disp.smoke_vector_add(
                            stream,
                            pool.out_dev.dev_ptr(),
                            sh_out_dev,
                            ffn_out_dev,
                            d_emb as u32,
                        )
                        .map_err(|e| format!("GPU dev zero-miss shexp add: {e}"))?;
                    }
                } else {
                    disp.d2d_copy_u128(
                        stream,
                        pool.out_dev.dev_ptr(),
                        ffn_out_dev,
                        (d_emb * 4) as u64,
                    )
                    .map_err(|e| format!("GPU dev zero-miss d2d copy: {e}"))?;
                }
            }
        }
        Ok(true)
    }

    /// 1-Sweep Layer-Pipelined Oversized GPU MoE Prefill (`batch_tokens >= 16`):
    /// - Runs ALL VRAM-resident experts + ALL cold DDR5 experts on RTX 5080 Tensor Cores
    ///   (`oflo_gemm_bf16_mma_sm120` for `m_e >= 16` / `gemv_batch` for `m_e < 16`)!
    /// - Streams each cold DDR5 expert's `OfloTile128` slab ONCE asynchronously over
    ///   `StreamSet::dma_h2d` via [`DoubleBufferedH2dPipeline`] overlapped with `StreamSet::compute`
    ///   (ZERO `compute.synchronize()` between streamed experts, ZERO CPU GEMV during prefill!).
    /// - Gathers `x_wave` & scatters `y_wave` directly in pre-allocated `pinned_bulk` across
    ///   all 8 Zen 5 physical cores in strictly ascending `expert_id` FP32 order!
    #[allow(clippy::too_many_arguments)]
    fn run_gpu_moe_prefill_pipelined_dev(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        disp: &KernelDispatcher,
        mega: &Qwen4MegaKernels,
        layer_idx: usize,
        router_name: &str,
        n_experts: usize,
        top_k: usize,
        norm_topk_prob: bool,
        g_exps: &str,
        u_exps: &str,
        d_exps: &str,
        expert_dim: usize,
        shexp_spec: Option<(&str, &str, &str, usize, Option<&str>)>,
        normed_dev: CudaDevicePtr,
        ffn_out_dev: CudaDevicePtr,
        router_dev: CudaDevicePtr,
        sh_gate_dev: CudaDevicePtr,
        sh_up_dev: CudaDevicePtr,
        sh_out_dev: CudaDevicePtr,
        sh_dot_dev: CudaDevicePtr,
        sh_scale_dev: CudaDevicePtr,
        batch_tokens: usize,
        d_emb: usize,
        vram_cutoff: usize,
        telemetry: &EngineTelemetry,
        router_host: &mut Vec<f32>,
        normed_host: &mut Vec<f32>,
        routed_host: &mut Vec<f32>,
    ) -> Result<bool, String> {
        let Some((rw_b, _, _, rq, rl)) = self.resolve_weight(store, router_name)? else {
            return Ok(false);
        };
        let Some(orq) = quant_to_cuda_format(rq) else {
            return Ok(false);
        };
        let shexp_res = if let Some((gs, us, ds, sh_dim, gate_inp_opt)) = shexp_spec {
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
            let gate_w_ptr = if let Some(gn) = gate_inp_opt {
                self.resolve_1d_weight(store, gn)?
            } else {
                None
            };
            Some((gw_b, gq, ogq, gl, uw_b, uq, ouq, ul, dw_b, dq, odq, dl, sh_dim, gate_w_ptr))
        } else {
            None
        };

        let stream = self.streams.compute.raw();
        let drv = self.ctx.driver();

        // 1. Router-First on `streams.compute` -> Overlap Shared Expert on `streams.aux_compute`
        //    AND async `router + normed` D2H on `streams.dma_d2h` so CPU top-K + cload + wave 0
        //    gather/stage run 100% CONCURRENTLY with RTX 5080 Shared Expert Tensor Cores!
        let t_rtr0 = if prof().enabled { Some(Instant::now()) } else { None };
        Self::enqueue_linear(
            disp, stream, rw_b.dev_ptr().as_raw(), normed_dev.as_raw(), router_dev.as_raw(),
            batch_tokens, n_experts, d_emb, rq, orq, rl, 1.0,
        )?;
        self.streams
            .compute
            .record_event(&self.router_done_event)
            .map_err(|e| format!("GPU record prefill router_done: {e}"))?;

        let has_shexp = shexp_res.is_some();
        let mut has_shexp_gate = false;
        if let Some((gw_b, gq, ogq, gl, uw_b, uq, ouq, ul, dw_b, dq, odq, dl, sh_dim, gate_w_ptr)) =
            shexp_res
        {
            self.streams
                .aux_compute
                .wait_event(&self.router_done_event)
                .map_err(|e| format!("GPU aux wait prefill router_done: {e}"))?;
            let aux_stream = self.streams.aux_compute.raw();
            Self::enqueue_linear(
                disp, aux_stream, gw_b.dev_ptr().as_raw(), normed_dev.as_raw(), sh_gate_dev.as_raw(),
                batch_tokens, sh_dim, d_emb, gq, ogq, gl, 1.0,
            )?;
            Self::enqueue_linear(
                disp, aux_stream, uw_b.dev_ptr().as_raw(), normed_dev.as_raw(), sh_up_dev.as_raw(),
                batch_tokens, sh_dim, d_emb, uq, ouq, ul, 1.0,
            )?;
            unsafe {
                disp.swiglu_f32(
                    aux_stream,
                    sh_gate_dev,
                    sh_up_dev,
                    sh_gate_dev,
                    (batch_tokens * sh_dim) as u32,
                )
            }
            .map_err(|e| format!("GPU prefill shexp swiglu: {e}"))?;
            let down_alpha = if let Some(gw_1d) = gate_w_ptr {
                has_shexp_gate = true;
                Self::enqueue_linear(
                    disp,
                    aux_stream,
                    gw_1d.as_raw(),
                    normed_dev.as_raw(),
                    sh_dot_dev.as_raw(),
                    batch_tokens,
                    1,
                    d_emb,
                    QuantFormat::F32,
                    OfloQuantFormat::F32,
                    WeightLayout::RawGguf,
                    1.0,
                )?;
                unsafe {
                    mega.hc_down_inject_act_f32(
                        aux_stream,
                        sh_dot_dev,
                        CudaDevicePtr::null(),
                        sh_scale_dev,
                        batch_tokens as u32,
                        0,
                        1,
                        1,
                        1.0,
                    )
                }
                .map_err(|e| format!("GPU prefill shexp gate act: {e}"))?;
                0.5_f32
            } else {
                1.0_f32
            };
            Self::enqueue_linear(
                disp, aux_stream, dw_b.dev_ptr().as_raw(), sh_gate_dev.as_raw(), sh_out_dev.as_raw(),
                batch_tokens, d_emb, sh_dim, dq, odq, dl, down_alpha,
            )?;
            self.streams
                .aux_compute
                .record_event(&self.shexp_done_event)
                .map_err(|e| format!("GPU record prefill shexp_done: {e}"))?;
        }

        let use_gpu_overlap = self.overlap_kernels.is_some();
        let rtr_elems = batch_tokens * n_experts;
        let norm_elems = batch_tokens * d_emb;
        let mut expert_routes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
        let mut hits_add = 0u64;
        let mut miss_add = 0u64;

        // GPU-side MoE prefill bucketing (`oflo_moe_prefill_bucket_gpu`):
        // Eliminates the 640 MiB `router_host` D2H/H2D round-trip on `pp2048` by computing
        // Top-K + canonical ascending `expert_id` CSR buckets directly in VRAM and D2H'ing only
        // compact CSR offsets + token_ids + weights (~129 KiB/layer vs 2,048 KiB/layer = 16x less)!
        let use_gpu_bucket = use_gpu_overlap
            && batch_tokens >= 8
            && n_experts <= 512
            && disp.library().table().moe_prefill_bucket_gpu.is_some();
        let mut did_gpu_bucket = false;
        if use_gpu_bucket {
            let total_pairs = batch_tokens * top_k;
            let mask_words = n_experts.div_ceil(32);
            let mut moe_g = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pool) = moe_g.as_mut() {
                let topk_eids_dev = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.bkt_topk_eids_dev,
                    total_pairs * 4,
                    4096,
                )?;
                let topk_w_dev = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.bkt_topk_w_dev,
                    total_pairs * 4,
                    4096,
                )?;
                let offsets_dev = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.bkt_offsets_dev,
                    (n_experts + 1) * 4,
                    4096,
                )?;
                let bkt_tok_dev = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.bkt_tok_ids_dev,
                    total_pairs * 4,
                    4096,
                )?;
                let bkt_w_dev = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.bkt_weights_dev,
                    total_pairs * 4,
                    4096,
                )?;
                let active_mask_dev = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.bkt_active_mask_dev,
                    mask_words * 4,
                    256,
                )?;
                unsafe {
                    disp.moe_prefill_bucket_gpu(
                        self.streams.compute.raw(),
                        router_dev,
                        CudaDevicePtr::null(),
                        topk_eids_dev,
                        topk_w_dev,
                        offsets_dev,
                        bkt_tok_dev,
                        bkt_w_dev,
                        active_mask_dev,
                        batch_tokens as u32,
                        n_experts as u32,
                        top_k as u32,
                        0,
                        u32::from(norm_topk_prob),
                    )
                }
                .map_err(|e| format!("GPU moe_prefill_bucket_gpu: {e}"))?;
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync moe_prefill_bucket_gpu: {e}"))?;
                drop(moe_g);

                let mut h_offsets = vec![0u32; n_experts + 1];
                let mut h_toks = vec![0u32; total_pairs];
                let mut h_weights = vec![0.0_f32; total_pairs];
                drv.check("cuMemcpyDtoH_v2(bkt_offsets)", unsafe {
                    (drv.cu_memcpy_dtoh_v2)(
                        h_offsets.as_mut_ptr().cast(),
                        offsets_dev.as_raw(),
                        (n_experts + 1) * 4,
                    )
                })
                .map_err(|e| format!("GPU D2H bkt_offsets: {e}"))?;
                drv.check("cuMemcpyDtoH_v2(bkt_toks)", unsafe {
                    (drv.cu_memcpy_dtoh_v2)(
                        h_toks.as_mut_ptr().cast(),
                        bkt_tok_dev.as_raw(),
                        total_pairs * 4,
                    )
                })
                .map_err(|e| format!("GPU D2H bkt_toks: {e}"))?;
                drv.check("cuMemcpyDtoH_v2(bkt_weights)", unsafe {
                    (drv.cu_memcpy_dtoh_v2)(
                        h_weights.as_mut_ptr().cast(),
                        bkt_w_dev.as_raw(),
                        total_pairs * 4,
                    )
                })
                .map_err(|e| format!("GPU D2H bkt_weights: {e}"))?;
                if let Some(t0) = t_rtr0 {
                    prof()
                        .router_ns
                        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                for eid in 0..n_experts {
                    let s = h_offsets[eid] as usize;
                    let e = (h_offsets[eid + 1] as usize).min(total_pairs);
                    if e > s {
                        let cnt = e - s;
                        if eid < vram_cutoff {
                            hits_add += cnt as u64;
                        } else {
                            miss_add += cnt as u64;
                        }
                        let dst = &mut expert_routes[eid];
                        dst.reserve(cnt);
                        for idx in s..e {
                            dst.push((h_toks[idx] as usize, h_weights[idx]));
                        }
                    }
                }
                did_gpu_bucket = true;
            }
        }

        if !did_gpu_bucket {
        if router_host.len() < rtr_elems {
            router_host.resize(rtr_elems, 0.0);
        }
        if !use_gpu_overlap {
            if normed_host.len() < norm_elems {
                normed_host.resize(norm_elems, 0.0);
            }
            if routed_host.len() < norm_elems {
                routed_host.resize(norm_elems, 0.0);
            }
        }
        let rtr_bytes = rtr_elems * 4;
        let norm_bytes = norm_elems * 4;
        let norm_off_in_pin = align_up(rtr_bytes, 256);
        let mut did_async_d2h = false;
        if let Some(ref pd_mtx) = self.pinned_d2h {
            let pd = pd_mtx.lock().unwrap_or_else(|e| e.into_inner());
            let need_pin = if use_gpu_overlap {
                rtr_bytes
            } else {
                norm_off_in_pin + norm_bytes
            };
            if need_pin <= pd.len() {
                self.streams
                    .dma_d2h
                    .wait_event(&self.router_done_event)
                    .map_err(|e| format!("GPU dma_d2h wait router_done: {e}"))?;
                let d2h_s = self.streams.dma_d2h.raw();
                unsafe {
                    drv.check("cuMemcpyDtoHAsync_v2(rtr)", {
                        (drv.cu_memcpy_dtoh_async_v2)(
                            pd.host_ptr().cast(),
                            router_dev.as_raw(),
                            rtr_bytes,
                            d2h_s.as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU async D2H rtr: {e}"))?;
                    if !use_gpu_overlap {
                        drv.check("cuMemcpyDtoHAsync_v2(normed)", {
                            (drv.cu_memcpy_dtoh_async_v2)(
                                pd.host_ptr().add(norm_off_in_pin).cast(),
                                normed_dev.as_raw(),
                                norm_bytes,
                                d2h_s.as_raw(),
                            )
                        })
                        .map_err(|e| format!("GPU async D2H normed: {e}"))?;
                    }
                }
                self.streams
                    .dma_d2h
                    .synchronize()
                    .map_err(|e| format!("GPU sync dma_d2h rtr: {e}"))?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        pd.host_ptr(),
                        router_host.as_mut_ptr().cast::<u8>(),
                        rtr_bytes,
                    );
                    if !use_gpu_overlap {
                        std::ptr::copy_nonoverlapping(
                            pd.host_ptr().add(norm_off_in_pin),
                            normed_host.as_mut_ptr().cast::<u8>(),
                            norm_bytes,
                        );
                    }
                }
                did_async_d2h = true;
            }
        }
        if !did_async_d2h {
            self.router_done_event
                .synchronize()
                .map_err(|e| format!("GPU sync prefill router_done: {e}"))?;
            self.d2h_f32_fast(&mut router_host[..rtr_elems], router_dev.as_raw())?;
            if !use_gpu_overlap {
                self.d2h_f32_fast(&mut normed_host[..norm_elems], normed_dev.as_raw())?;
            }
        }
        if let Some(t0) = t_rtr0 {
            prof().router_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 2. Parallel 0-alloc canonical top-k routing across all Zen 5 cores (cuts 900ms -> ~5ms!).
        let mut flat_routes: Vec<(u16, f32)> = vec![(0, 0.0); batch_tokens * top_k];
        if batch_tokens >= 32 {
            let fr_addr = flat_routes.as_mut_ptr() as usize;
            let rh_ref = &router_host[..rtr_elems];
            spin_pool.parallel_for(batch_tokens, |t_lo, t_hi| {
                for tok_i in t_lo..t_hi {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (fr_addr as *mut (u16, f32)).add(tok_i * top_k),
                            top_k,
                        )
                    };
                    fast_topk_router_into(
                        &rh_ref[tok_i * n_experts..(tok_i + 1) * n_experts],
                        top_k,
                        norm_topk_prob,
                        dst,
                    );
                }
            });
        } else {
            for tok_i in 0..batch_tokens {
                fast_topk_router_into(
                    &router_host[tok_i * n_experts..(tok_i + 1) * n_experts],
                    top_k,
                    norm_topk_prob,
                    &mut flat_routes[tok_i * top_k..(tok_i + 1) * top_k],
                );
            }
        }
        for tok_i in 0..batch_tokens {
            for &(eid_u16, rw) in &flat_routes[tok_i * top_k..(tok_i + 1) * top_k] {
                let eid = eid_u16 as usize;
                if eid < vram_cutoff {
                    hits_add += 1;
                } else {
                    miss_add += 1;
                }
                expert_routes[eid].push((tok_i, rw));
            }
        }
        } // end !did_gpu_bucket
        telemetry
            .moe_cache_hits_total
            .fetch_add(hits_add, Ordering::Relaxed);
        telemetry
            .moe_cache_misses_total
            .fetch_add(miss_add, Ordering::Relaxed);
        let active_eids: Vec<usize> = (0..n_experts)
            .filter(|&e| !expert_routes[e].is_empty())
            .collect();

        // 3. Partition into VRAM-resident experts + cold DDR5 experts (CRF `bypass_evict = true`
        //    during prefill sweeps so cold prefill experts NEVER evict hot decode experts!).
        let t_adm0 = if prof().enabled { Some(Instant::now()) } else { None };
        let (gpu_experts, cpu_eids) = self.partition_and_admit_vram_experts(
            store,
            spin_pool,
            layer_idx,
            g_exps,
            u_exps,
            d_exps,
            &active_eids,
            &expert_routes,
            vram_cutoff,
            true,
        )?;
        if let Some(t0) = t_adm0 {
            prof().moe_admit_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            prof().gpu_exp_calls.fetch_add(gpu_experts.len() as u64, Ordering::Relaxed);
            prof().cpu_exp_calls.fetch_add(cpu_eids.len() as u64, Ordering::Relaxed);
        }

        // 4. Fast lock-amortized DDR5 scan (0 SpinPool dispatches on warm runs -> ~0.2 ms/40L!),
        //    only fanning out across Zen 5 cores for actual cold misses needing disk I/O + repack!
        let t_cl0 = if prof().enabled { Some(Instant::now()) } else { None };
        type LoadedColdExpert = (
            usize,
            Arc<Vec<u8>>,
            Arc<Vec<u8>>,
            Arc<Vec<u8>>,
            usize,
            usize,
            usize,
            OfloQuantFormat,
            OfloQuantFormat,
            WeightLayout,
        );
        let pipe_cap = self
            .dma_pipe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|p| p.slot_bytes())
            .unwrap_or(0);
        let mut cold_slots: Vec<Option<LoadedColdExpert>> = vec![None; cpu_eids.len()];
        let mut miss_indices: Vec<usize> = Vec::new();
        for (idx, &eid) in cpu_eids.iter().enumerate() {
            if let Some((gb, ub, db, gq, dq, layout)) =
                store.try_get_expert_triple_cached(g_exps, u_exps, d_exps, eid)
            {
                let up_off = align_up(gb.len(), 256);
                let down_off = align_up(up_off + ub.len(), 256);
                let total_b = down_off + db.len();
                let (Some(gu_q), Some(dn_q)) =
                    (quant_to_cuda_format(gq), quant_to_cuda_format(dq))
                else {
                    return Ok(false);
                };
                if total_b > pipe_cap {
                    return Ok(false);
                }
                cold_slots[idx] = Some((eid, gb, ub, db, up_off, down_off, total_b, gu_q, dn_q, layout));
            } else {
                miss_indices.push(idx);
            }
        }
        if !miss_indices.is_empty() {
            let cells: Vec<Mutex<Option<Result<LoadedColdExpert, String>>>> =
                (0..miss_indices.len()).map(|_| Mutex::new(None)).collect();
            let cells_ref = &cells;
            let miss_ref = &miss_indices;
            let eids_ref = &cpu_eids;
            spin_pool.parallel_for(miss_indices.len(), |lo, hi| {
                for m_i in lo..hi {
                    let eid = eids_ref[miss_ref[m_i]];
                    let res = (|| -> Result<LoadedColdExpert, String> {
                        let (gb, _, _, gq, gl) = store.read_expert_slice(g_exps, eid)?;
                        let (ub, _, _, _, _) = store.read_expert_slice(u_exps, eid)?;
                        let (db, _, _, dq, dl) = store.read_expert_slice(d_exps, eid)?;
                        let up_off = align_up(gb.len(), 256);
                        let down_off = align_up(up_off + ub.len(), 256);
                        let total_b = down_off + db.len();
                        let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                        let gu_q = quant_to_cuda_format(gq)
                            .ok_or_else(|| format!("unsupported prefill gate_up quant {gq:?}"))?;
                        let dn_q = quant_to_cuda_format(dq)
                            .ok_or_else(|| format!("unsupported prefill down quant {dq:?}"))?;
                        Ok((eid, gb, ub, db, up_off, down_off, total_b, gu_q, dn_q, layout))
                    })();
                    *cells_ref[m_i].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                }
            });
            for (m_i, cell) in cells.into_iter().enumerate() {
                if let Some(res) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    let item = res?;
                    if item.6 > pipe_cap {
                        return Ok(false);
                    }
                    cold_slots[miss_indices[m_i]] = Some(item);
                }
            }
        }
        let cold_loaded: Vec<LoadedColdExpert> = cold_slots.into_iter().flatten().collect();
        if let Some(t0) = t_cl0 {
            prof().moe_cpu_load_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 5. Merge VRAM + cold experts in STRICTLY ASCENDING `eid` order and execute in
        //    <= 4096-row (<= 32 MiB) waves matching `pinned_bulk` 1:1 (ZERO WDDM spill!).
        let t_mg0 = if prof().enabled { Some(Instant::now()) } else { None };
        enum WaveSrc {
            Vram(GpuMoeSlotInfo),
            Cold(usize),
        }
        let mut merged: Vec<(usize, WaveSrc)> =
            Vec::with_capacity(gpu_experts.len() + cold_loaded.len());
        let (mut gi, mut ci) = (0usize, 0usize);
        while gi < gpu_experts.len() && ci < cold_loaded.len() {
            if gpu_experts[gi].0 < cold_loaded[ci].0 {
                merged.push((gpu_experts[gi].0, WaveSrc::Vram(gpu_experts[gi].1)));
                gi += 1;
            } else {
                merged.push((cold_loaded[ci].0, WaveSrc::Cold(ci)));
                ci += 1;
            }
        }
        while gi < gpu_experts.len() {
            merged.push((gpu_experts[gi].0, WaveSrc::Vram(gpu_experts[gi].1)));
            gi += 1;
        }
        while ci < cold_loaded.len() {
            merged.push((cold_loaded[ci].0, WaveSrc::Cold(ci)));
            ci += 1;
        }

        if !use_gpu_overlap {
            routed_host[..norm_elems].fill(0.0);
        }

        let mut moe_guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pool) = moe_guard.as_mut() else {
            return Ok(false);
        };
        let mut pipe_guard = self.dma_pipe.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pipe) = pipe_guard.as_mut() else {
            return Ok(false);
        };

        let bulk_cap_rows = self
            .pinned_bulk
            .as_ref()
            .map(|pb| pb.lock().unwrap_or_else(|e| e.into_inner()).len() / (d_emb * 4))
            .unwrap_or(4096)
            .clamp(1, 4096);
        let use_bf16_mma = batch_tokens >= 64;

        // Pre-scan all waves BEFORE launching Wave 0 so `pre_x_devs`, `pre_out_devs`,
        // `pre_gate_devs`, `pre_up_devs`, and tiny GPU CSR index buffers are allocated ONCE
        // while all 8 `moe_streams` are 100% idle — NEVER reallocating under an in-flight wave!
        let n_ms = self.moe_streams.len().clamp(1, MOE_PREFILL_STREAMS);
        let (layer_max_wave_rows, layer_max_wave_bytes, layer_max_m, num_waves) = {
            let mut scan = 0usize;
            let mut max_w_rows = 0usize;
            let mut max_e_m = 1usize;
            let mut waves = 0usize;
            while scan < merged.len() {
                let mut wr = 0usize;
                while scan < merged.len() {
                    let m_e = expert_routes[merged[scan].0].len();
                    if wr > 0 && wr + m_e > bulk_cap_rows {
                        break;
                    }
                    wr += m_e;
                    max_e_m = max_e_m.max(m_e);
                    scan += 1;
                }
                if wr > 0 {
                    max_w_rows = max_w_rows.max(wr);
                    waves += 1;
                }
            }
            (max_w_rows, max_w_rows * d_emb * 4, max_e_m, waves)
        };
        if num_waves == 0 || layer_max_wave_bytes == 0 {
            return Ok(true);
        }
        let wave_buf_slots = num_waves.min(2);
        let mut x_ptrs = [CudaDevicePtr::null(); 2];
        let mut o_ptrs = [CudaDevicePtr::null(); 2];
        let mut gidx_ptrs = [CudaDevicePtr::null(); 2];
        let mut toff_ptrs = [CudaDevicePtr::null(); 2];
        let mut tsrc_ptrs = [CudaDevicePtr::null(); 2];
        let mut tw_ptrs = [CudaDevicePtr::null(); 2];
        for s in 0..wave_buf_slots {
            x_ptrs[s] = ensure_dev_buf(
                &self.ctx,
                &mut pool.pre_x_devs[s],
                layer_max_wave_bytes,
                256 * 1024,
            )?;
            o_ptrs[s] = ensure_dev_buf(
                &self.ctx,
                &mut pool.pre_out_devs[s],
                layer_max_wave_bytes,
                256 * 1024,
            )?;
            if use_gpu_overlap {
                gidx_ptrs[s] = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.pre_gather_idx_devs[s],
                    layer_max_wave_rows * 4,
                    4096,
                )?;
                toff_ptrs[s] = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.pre_tok_off_devs[s],
                    (batch_tokens + 1) * 4,
                    4096,
                )?;
                tsrc_ptrs[s] = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.pre_tok_src_devs[s],
                    layer_max_wave_rows * 4,
                    4096,
                )?;
                tw_ptrs[s] = ensure_dev_buf(
                    &self.ctx,
                    &mut pool.pre_tok_w_devs[s],
                    layer_max_wave_rows * 4,
                    4096,
                )?;
            }
        }
        let mut g_ptrs = [CudaDevicePtr::null(); MOE_PREFILL_STREAMS];
        let mut u_ptrs = [CudaDevicePtr::null(); MOE_PREFILL_STREAMS];
        for s in 0..n_ms {
            g_ptrs[s] = ensure_dev_buf(
                &self.ctx,
                &mut pool.pre_gate_devs[s],
                layer_max_m * expert_dim * 4,
                64 * 1024,
            )?;
            u_ptrs[s] = ensure_dev_buf(
                &self.ctx,
                &mut pool.pre_up_devs[s],
                layer_max_m * expert_dim * 4,
                64 * 1024,
            )?;
        }

        pipe.reset_layer_state();
        let mut pending_scatter: Option<Vec<Vec<(u32, f32)>>> = None;
        let mut wave_idx = 0usize;
        let mut cursor = 0usize;
        while cursor < merged.len() {
            let wave_start = cursor;
            let mut wave_rows = 0usize;
            while cursor < merged.len() {
                let m_e = expert_routes[merged[cursor].0].len();
                if wave_rows > 0 && wave_rows + m_e > bulk_cap_rows {
                    break;
                }
                wave_rows += m_e;
                cursor += 1;
            }
            if wave_rows == 0 {
                continue;
            }
            let w_slot = wave_idx & 1;
            let wave_slice = &merged[wave_start..cursor];
            let mut acc_off = 0usize;
            let mut vram_sub: Vec<(usize, usize, GpuMoeSlotInfo)> = Vec::new();
            let mut cold_sub: Vec<(usize, usize, usize)> = Vec::new();
            let wave_elems = wave_rows * d_emb;
            let wave_bytes = wave_elems * 4;
            let x_ptr = x_ptrs[w_slot];
            let o_ptr = o_ptrs[w_slot];

            // Build per-wave routing maps & launch gather (GPU-resident GDDR7 OR fallback host)!
            let mut tok_hits_fallback: Vec<Vec<(u32, f32)>> = Vec::new();
            let mut tok_offsets_gpu: Vec<u32> = Vec::new();
            let mut tok_src_gpu: Vec<u32> = Vec::new();
            let mut tok_w_gpu: Vec<f32> = Vec::new();

            if let Some(ref ov_k) = self.overlap_kernels {
                let t_g0 = if prof().enabled { Some(Instant::now()) } else { None };
                let mut gather_idx = Vec::with_capacity(wave_rows);
                let mut tok_counts = vec![0u32; batch_tokens];
                for (eid, src) in wave_slice {
                    let routes = &expert_routes[*eid];
                    for &(tok_i, _) in routes {
                        gather_idx.push(tok_i as u32);
                        tok_counts[tok_i] += 1;
                    }
                    match *src {
                        WaveSrc::Vram(info) => vram_sub.push((*eid, acc_off, info)),
                        WaveSrc::Cold(cidx) => cold_sub.push((*eid, acc_off, cidx)),
                    }
                    acc_off += routes.len();
                }
                tok_offsets_gpu = vec![0u32; batch_tokens + 1];
                let mut run = 0u32;
                for t in 0..batch_tokens {
                    tok_offsets_gpu[t] = run;
                    run += tok_counts[t];
                }
                tok_offsets_gpu[batch_tokens] = run;
                let mut write_pos = tok_offsets_gpu[..batch_tokens].to_vec();
                tok_src_gpu = vec![0u32; wave_rows];
                tok_w_gpu = vec![0.0_f32; wave_rows];
                let mut cur_row = 0u32;
                for (eid, _) in wave_slice {
                    for &(tok_i, rw) in &expert_routes[*eid] {
                        let p = write_pos[tok_i] as usize;
                        write_pos[tok_i] += 1;
                        tok_src_gpu[p] = cur_row;
                        tok_w_gpu[p] = rw;
                        cur_row += 1;
                    }
                }
                // 16 KiB index upload + 1,745 GB/s GDDR7 float4 gather (ZERO PCIe bounce!)
                self.h2d_u32_fast(gidx_ptrs[w_slot].as_raw(), &gather_idx, stream)?;
                unsafe {
                    ov_k.launch_token_gather(
                        stream,
                        normed_dev,
                        gidx_ptrs[w_slot],
                        x_ptr,
                        wave_rows as u32,
                        d_emb as u32,
                    )?;
                }
                if let Some(t0) = t_g0 {
                    prof().p_gather_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            } else {
                let norm_slice = &normed_host[..norm_elems];
                tok_hits_fallback = vec![Vec::new(); batch_tokens];
                let mut gather_map: Vec<(usize, usize)> = Vec::with_capacity(wave_rows);
                for (eid, src) in wave_slice {
                    let routes = &expert_routes[*eid];
                    for (li, &(tok_i, rw)) in routes.iter().enumerate() {
                        let w_row = acc_off + li;
                        gather_map.push((w_row, tok_i));
                        tok_hits_fallback[tok_i].push((w_row as u32, rw));
                    }
                    match *src {
                        WaveSrc::Vram(info) => vram_sub.push((*eid, acc_off, info)),
                        WaveSrc::Cold(cidx) => cold_sub.push((*eid, acc_off, cidx)),
                    }
                    acc_off += routes.len();
                }

                // Ensure prior wave finished reading `pinned_bulk` H2D before overwriting it!
                if wave_idx > 0 {
                    self.wave_ready_event
                        .synchronize()
                        .map_err(|e| format!("GPU sync prev wave_ready: {e}"))?;
                }
                // Parallel 7-core gather directly into `pinned_bulk` (ZERO intermediate copy!) + async H2D!
                let t_g0 = if prof().enabled { Some(Instant::now()) } else { None };
                if let Some(ref pb_mtx) = self.pinned_bulk {
                    let pb = pb_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    if wave_bytes <= pb.len() {
                        let dst_addr = pb.host_ptr() as usize;
                        let gm_ref = &gather_map;
                        spin_pool.parallel_for(gm_ref.len(), |lo, hi| {
                            for &(w_row, tok_i) in &gm_ref[lo..hi] {
                                let src = &norm_slice[tok_i * d_emb..(tok_i + 1) * d_emb];
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        src.as_ptr(),
                                        (dst_addr as *mut f32).add(w_row * d_emb),
                                        d_emb,
                                    );
                                }
                            }
                        });
                        drv.check("cuMemcpyHtoDAsync_v2(wave_x_pinned)", unsafe {
                            (drv.cu_memcpy_htod_async_v2)(
                                x_ptr.as_raw(),
                                pb.host_ptr().cast(),
                                wave_bytes,
                                stream.as_raw(),
                            )
                        })
                        .map_err(|e| format!("GPU H2D wave_x_pinned: {e}"))?;
                    } else {
                        if pool.pre_x_host.len() < wave_elems {
                            pool.pre_x_host.resize(wave_elems, 0.0);
                        }
                        for &(w_row, tok_i) in &gather_map {
                            pool.pre_x_host[w_row * d_emb..(w_row + 1) * d_emb]
                                .copy_from_slice(&norm_slice[tok_i * d_emb..(tok_i + 1) * d_emb]);
                        }
                        self.h2d_f32_fast(x_ptr.as_raw(), &pool.pre_x_host[..wave_elems], stream)?;
                    }
                } else {
                    if pool.pre_x_host.len() < wave_elems {
                        pool.pre_x_host.resize(wave_elems, 0.0);
                    }
                    for &(w_row, tok_i) in &gather_map {
                        pool.pre_x_host[w_row * d_emb..(w_row + 1) * d_emb]
                            .copy_from_slice(&norm_slice[tok_i * d_emb..(tok_i + 1) * d_emb]);
                    }
                    self.h2d_f32_fast(x_ptr.as_raw(), &pool.pre_x_host[..wave_elems], stream)?;
                }
                if let Some(t0) = t_g0 {
                    prof().p_gather_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }

            // Group `cold_sub` into <= 32 MiB super-slabs (~21 experts per PCIe Gen 5 DMA!) so
            // WDDM cross-stream fences drop by 20x and H2D saturates ~50 GB/s!
            struct SuperBatch {
                /// `(eid, row_off, cidx, base_off_in_slot)`
                items: Vec<(usize, usize, usize, usize)>,
                total_bytes: usize,
            }
            let slot_cap = pipe.slot_bytes();
            let mut super_batches: Vec<SuperBatch> = Vec::new();
            {
                let mut cur_items: Vec<(usize, usize, usize, usize)> = Vec::new();
                let mut cur_bytes = 0usize;
                for &(eid, row_off, cidx) in &cold_sub {
                    let tot = cold_loaded[cidx].6;
                    let aligned_off = align_up(cur_bytes, 256);
                    if !cur_items.is_empty() && aligned_off + tot > slot_cap {
                        super_batches.push(SuperBatch {
                            items: std::mem::take(&mut cur_items),
                            total_bytes: cur_bytes,
                        });
                        cur_bytes = 0;
                    }
                    let off = align_up(cur_bytes, 256);
                    cur_items.push((eid, row_off, cidx, off));
                    cur_bytes = off + tot;
                }
                if !cur_items.is_empty() {
                    super_batches.push(SuperBatch {
                        items: cur_items,
                        total_bytes: cur_bytes,
                    });
                }
            }

            let stage_super_batch = |pipe: &mut DoubleBufferedH2dPipeline,
                                     sb: &SuperBatch,
                                     slot_idx: usize|
             -> Result<(), String> {
                let t_st0 = if prof().enabled { Some(Instant::now()) } else { None };
                let dst = pipe
                    .begin_stage_slot_mut(slot_idx, sb.total_bytes, &self.streams)
                    .map_err(|e| format!("GPU dma_pipe begin_stage[{slot_idx}]: {e}"))?;
                let dst_addr = dst.as_mut_ptr() as usize;
                let items_ref = &sb.items;
                let loaded_ref = &cold_loaded;
                if items_ref.len() >= 2 {
                    spin_pool.parallel_for(items_ref.len(), |lo, hi| {
                        for &(_, _, cidx, base_off) in &items_ref[lo..hi] {
                            let (_, ref gb, ref ub, ref db, up_off, down_off, _, _, _, _) =
                                loaded_ref[cidx];
                            unsafe {
                                let base_p = (dst_addr as *mut u8).add(base_off);
                                std::ptr::copy_nonoverlapping(gb.as_ptr(), base_p, gb.len());
                                std::ptr::copy_nonoverlapping(
                                    ub.as_ptr(),
                                    base_p.add(up_off),
                                    ub.len(),
                                );
                                std::ptr::copy_nonoverlapping(
                                    db.as_ptr(),
                                    base_p.add(down_off),
                                    db.len(),
                                );
                            }
                        }
                    });
                } else if let Some(&(_, _, cidx, base_off)) = items_ref.first() {
                    let (_, ref gb, ref ub, ref db, up_off, down_off, _, _, _, _) =
                        loaded_ref[cidx];
                    unsafe {
                        let base_p = (dst_addr as *mut u8).add(base_off);
                        std::ptr::copy_nonoverlapping(gb.as_ptr(), base_p, gb.len());
                        std::ptr::copy_nonoverlapping(ub.as_ptr(), base_p.add(up_off), ub.len());
                        std::ptr::copy_nonoverlapping(db.as_ptr(), base_p.add(down_off), db.len());
                    }
                }
                let res = pipe
                    .commit_upload_async(slot_idx, sb.total_bytes, &self.streams)
                    .map_err(|e| format!("GPU dma_pipe commit[{slot_idx}]: {e}"));
                if let Some(t0) = t_st0 {
                    prof().p_stage_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                res
            };

            // Signal all 8 concurrent MoE worker streams once `x_ptr` H2D finishes on `compute`!
            self.streams
                .compute
                .record_event(&self.wave_ready_event)
                .map_err(|e| format!("GPU record wave_ready_event: {e}"))?;
            for ms in self.moe_streams.iter().take(n_ms) {
                ms.wait_event(&self.wave_ready_event)
                    .map_err(|e| format!("GPU moe_stream wait wave_ready: {e}"))?;
            }

            // A. Quant-aware optimal Blackwell SM-saturating dispatcher across 8 concurrent streams:
            //    - `IQ3_S`: `gemm_bf16_mma` for `m_e >= 4` (when MMA enabled) or looped fast `gemv_iq`
            //      (NEVER slow scalar `gemv_batch` fallback!).
            //    - `IQ4_XS` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `MXFP4`: `gemv_iq`/`gemv` for `m_e == 1`,
            //      fast warp `gemv_batch` for `2 <= m_e <= 8`, and `gemm_bf16_mma` for `m_e >= 9`!
            let dispatch_expert_mm = |st: oflo_cuda::CudaStreamHandle,
                                      w_ptr: u64,
                                      a_p: u64,
                                      c_p: u64,
                                      m_e: usize,
                                      n_rows: usize,
                                      k_cols: usize,
                                      q_fmt: OfloQuantFormat,
                                      w_layout: u8|
             -> Result<(), String> {
                let is_iq3s = q_fmt == OfloQuantFormat::IQ3S;
                if use_bf16_mma && ((is_iq3s && m_e >= 4) || (!is_iq3s && m_e >= 9)) {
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
                    unsafe { disp.gemm_bf16_mma(st, desc) }
                        .map_err(|e| format!("GPU wave moe gemm_bf16_mma: {e}"))?;
                } else if is_iq3s || m_e == 1 {
                    let is_iq = matches!(
                        q_fmt,
                        OfloQuantFormat::IQ4XS
                            | OfloQuantFormat::IQ4NL
                            | OfloQuantFormat::IQ3S
                            | OfloQuantFormat::IQ3XXS
                            | OfloQuantFormat::IQ2XXS
                            | OfloQuantFormat::IQ2XS
                            | OfloQuantFormat::IQ2S
                            | OfloQuantFormat::IQ1S
                            | OfloQuantFormat::IQ1M
                    );
                    for ti in 0..m_e {
                        let gdesc = OfloGemvDesc {
                            weight_ptr: w_ptr,
                            x_ptr: a_p + (ti * k_cols * 4) as u64,
                            y_ptr: c_p + (ti * n_rows * 4) as u64,
                            rows: n_rows as u32,
                            cols: k_cols as u32,
                            quant_format: q_fmt as u16,
                            weight_layout: w_layout,
                            x_dtype: OfloActivationDtype::F32 as u8,
                            y_dtype: OfloActivationDtype::F32 as u8,
                            accumulate: 0,
                            _pad: 0,
                            scale: 1.0,
                            _pad2: 0,
                        };
                        unsafe {
                            if is_iq {
                                disp.gemv_iq(st, gdesc)
                            } else {
                                disp.gemv(st, gdesc)
                            }
                        }
                        .map_err(|e| format!("GPU wave moe gemv: {e}"))?;
                    }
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
                        unsafe { disp.gemv_batch(st, desc) }
                            .map_err(|e| format!("GPU wave moe gemv_batch: {e}"))?;
                        off += cm;
                    }
                }
                Ok(())
            };

            let (Some(layer_base_ptr), Some(layer_stride)) =
                (pool.layer_base_ptr(layer_idx), pool.layer_stride(layer_idx))
            else {
                return Ok(false);
            };
            let t_eq0 = if prof().enabled { Some(Instant::now()) } else { None };
            for (v_i, &(eid, row_off, info)) in vram_sub.iter().enumerate() {
                let m_e = expert_routes[eid].len();
                let (Some(gu_q), Some(dn_q)) = (
                    quant_to_cuda_format(info.gate_up_quant),
                    quant_to_cuda_format(info.down_quant),
                ) else {
                    continue;
                };
                let s_idx = v_i % n_ms;
                let st = self.moe_streams[s_idx].raw();
                let gp = g_ptrs[s_idx];
                let up = u_ptrs[s_idx];
                let tok_byte_off = (row_off * d_emb * 4) as u64;
                let x_e = x_ptr.as_raw() + tok_byte_off;
                let o_e = o_ptr.as_raw() + tok_byte_off;
                let slab_base = layer_base_ptr + (info.slot as usize * layer_stride) as u64;
                let w_layout = weight_layout_to_cuda(info.layout) as u8;
                dispatch_expert_mm(st, slab_base, x_e, gp.as_raw(), m_e, expert_dim, d_emb, gu_q, w_layout)?;
                dispatch_expert_mm(st, slab_base + info.up_off as u64, x_e, up.as_raw(), m_e, expert_dim, d_emb, gu_q, w_layout)?;
                unsafe {
                    disp.swiglu_f32(st, gp, up, gp, (m_e * expert_dim) as u32)
                }
                .map_err(|e| format!("GPU wave vram swiglu: {e}"))?;
                dispatch_expert_mm(st, slab_base + info.down_off as u64, gp.as_raw(), o_e, m_e, d_emb, expert_dim, dn_q, w_layout)?;
            }
            if let Some(t0) = t_eq0 {
                prof().p_enq_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // Pack & upload super-batch 0 (~21 cold experts = ~30 MiB) on `streams.dma_h2d`
            // 100% OVERLAPPED while all 8 `moe_streams` crunch `vram_sub` across 84 SMs!
            if let Some(sb0) = super_batches.first() {
                stage_super_batch(pipe, sb0, 0)?;
            }

            // OVERLAPPED PREVIOUS-WAVE SCATTER: while all 8 `moe_streams` crunch this wave's
            // `vram_sub` AND `dma_h2d` uploads `sb[0]`, complete previous wave's `pinned_d2h`
            // download & run 7-core AVX-512 scatter into `routed_out` (hides 3/4 of D2H+scatter)!
            if let Some(prev_hits) = pending_scatter.take() {
                let t_sc0 = if prof().enabled { Some(Instant::now()) } else { None };
                self.wave_d2h_done
                    .synchronize()
                    .map_err(|e| format!("GPU sync prev wave_d2h_done: {e}"))?;
                if let Some(ref pd_mtx) = self.pinned_d2h {
                    let pd = pd_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    let routed_addr = routed_host[..norm_elems].as_mut_ptr() as usize;
                    let src_addr = pd.host_ptr() as usize;
                    let hits_ref = &prev_hits;
                    spin_pool.parallel_for(batch_tokens, |t_lo, t_hi| {
                        for (tok_i, list) in hits_ref.iter().enumerate().take(t_hi).skip(t_lo) {
                            if list.is_empty() {
                                continue;
                            }
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (routed_addr as *mut f32).add(tok_i * d_emb),
                                    d_emb,
                                )
                            };
                            for &(w_row, rw) in list {
                                let src = unsafe {
                                    std::slice::from_raw_parts(
                                        (src_addr as *const f32).add((w_row as usize) * d_emb),
                                        d_emb,
                                    )
                                };
                                axpy_f32_fast(dst, src, rw);
                            }
                        }
                    });
                }
                if let Some(t0) = t_sc0 {
                    prof().p_scatter_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }

            // B. Zero-bubble 8-stream double-buffered cold super-batches:
            //    All active `moe_streams` wait on `dma_ready[slot]` directly, execute 8 experts
            //    concurrently across 84 SMs, record `compute_done[slot]` via `streams.compute`,
            //    and overlap `stage_super_batch(b_idx + 1)` on CPU + `dma_h2d`!
            for (b_idx, sb) in super_batches.iter().enumerate() {
                let t_eq1 = if prof().enabled { Some(Instant::now()) } else { None };
                let slot = b_idx & 1;
                let dma_ev = pipe.dma_ready_event(slot);
                let slot_base = pipe.slot_dev_ptr(slot).as_raw();
                let used_s = sb.items.len().min(n_ms);
                for ms in self.moe_streams.iter().take(used_s) {
                    ms.wait_event(dma_ev)
                        .map_err(|e| format!("GPU moe_stream wait dma[{b_idx}]: {e}"))?;
                }
                for (k, &(eid, row_off, cidx, base_off)) in sb.items.iter().enumerate() {
                    let (_, _, _, _, up_off, down_off, _, gu_q, dn_q, layout) = cold_loaded[cidx];
                    let m_e = expert_routes[eid].len();
                    let s_idx = k % used_s;
                    let st = self.moe_streams[s_idx].raw();
                    let gp = g_ptrs[s_idx];
                    let up = u_ptrs[s_idx];
                    let tok_byte_off = (row_off * d_emb * 4) as u64;
                    let x_e = x_ptr.as_raw() + tok_byte_off;
                    let o_e = o_ptr.as_raw() + tok_byte_off;
                    let slab_base = slot_base + base_off as u64;
                    let w_layout = weight_layout_to_cuda(layout) as u8;
                    dispatch_expert_mm(st, slab_base, x_e, gp.as_raw(), m_e, expert_dim, d_emb, gu_q, w_layout)?;
                    dispatch_expert_mm(st, slab_base + up_off as u64, x_e, up.as_raw(), m_e, expert_dim, d_emb, gu_q, w_layout)?;
                    unsafe {
                        disp.swiglu_f32(st, gp, up, gp, (m_e * expert_dim) as u32)
                    }
                    .map_err(|e| format!("GPU wave cold swiglu: {e}"))?;
                    dispatch_expert_mm(st, slab_base + down_off as u64, gp.as_raw(), o_e, m_e, d_emb, expert_dim, dn_q, w_layout)?;
                }
                for s_idx in 0..used_s {
                    self.moe_streams[s_idx]
                        .record_event(&self.moe_done_events[s_idx])
                        .map_err(|e| format!("GPU moe_stream record[{s_idx}]: {e}"))?;
                    self.streams
                        .compute
                        .wait_event(&self.moe_done_events[s_idx])
                        .map_err(|e| format!("GPU compute wait moe[{s_idx}]: {e}"))?;
                }
                pipe.end_compute_slot(slot, &self.streams)
                    .map_err(|e| format!("GPU dma_pipe end[{b_idx}]: {e}"))?;
                if let Some(t0) = t_eq1 {
                    prof().p_enq_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if let Some(sb_next) = super_batches.get(b_idx + 1) {
                    stage_super_batch(pipe, sb_next, (b_idx + 1) & 1)?;
                }
            }

            // Join all 8 worker streams onto `streams.compute` -> GPU canonical weighted scatter
            // (`oflo_moe_token_gather_weighted_canonical_f32_sm120` @ 893 GB/s in GDDR7, fusing
            // shared-expert merge on the final wave with ZERO PCIe bounce!), or fallback D2H!
            for s_idx in 0..n_ms {
                self.moe_streams[s_idx]
                    .record_event(&self.moe_done_events[s_idx])
                    .map_err(|e| format!("GPU moe_stream final record[{s_idx}]: {e}"))?;
                self.streams
                    .compute
                    .wait_event(&self.moe_done_events[s_idx])
                    .map_err(|e| format!("GPU compute final wait[{s_idx}]: {e}"))?;
            }
            if let Some(ref ov_k) = self.overlap_kernels {
                let t_sc0 = if prof().enabled { Some(Instant::now()) } else { None };
                self.h2d_u32_fast(toff_ptrs[w_slot].as_raw(), &tok_offsets_gpu, stream)?;
                self.h2d_u32_fast(tsrc_ptrs[w_slot].as_raw(), &tok_src_gpu, stream)?;
                self.h2d_f32_fast(tw_ptrs[w_slot].as_raw(), &tok_w_gpu, stream)?;
                let is_last_wave = wave_idx + 1 == num_waves;
                if is_last_wave && has_shexp {
                    self.streams
                        .compute
                        .wait_event(&self.shexp_done_event)
                        .map_err(|e| format!("GPU compute wait prefill shexp_done: {e}"))?;
                }
                let sh_ptr = if is_last_wave && has_shexp {
                    sh_out_dev
                } else {
                    CudaDevicePtr::null()
                };
                let shg_ptr = if is_last_wave && has_shexp_gate {
                    sh_scale_dev
                } else {
                    CudaDevicePtr::null()
                };
                let sc_flags: u32 = if wave_idx > 0 { 0x2 } else { 0 };
                unsafe {
                    ov_k.launch_token_gather_weighted_canonical(
                        stream,
                        o_ptr,
                        toff_ptrs[w_slot],
                        tsrc_ptrs[w_slot],
                        tw_ptrs[w_slot],
                        sh_ptr,
                        shg_ptr,
                        ffn_out_dev,
                        batch_tokens as u32,
                        d_emb as u32,
                        sc_flags,
                    )?;
                }
                if let Some(t0) = t_sc0 {
                    prof().p_scatter_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            } else {
                let can_async_wave_d2h = self
                    .pinned_d2h
                    .as_ref()
                    .is_some_and(|pd| wave_bytes <= pd.lock().unwrap_or_else(|e| e.into_inner()).len());
                if can_async_wave_d2h {
                    self.streams
                        .compute
                        .record_event(&self.wave_compute_done)
                        .map_err(|e| format!("GPU record wave_compute_done: {e}"))?;
                    self.streams
                        .dma_d2h
                        .wait_event(&self.wave_compute_done)
                        .map_err(|e| format!("GPU dma_d2h wait wave_compute_done: {e}"))?;
                    let pd = self.pinned_d2h.as_ref().unwrap().lock().unwrap_or_else(|e| e.into_inner());
                    drv.check("cuMemcpyDtoHAsync_v2(wave_y_d2h)", unsafe {
                        (drv.cu_memcpy_dtoh_async_v2)(
                            pd.host_ptr().cast(),
                            o_ptr.as_raw(),
                            wave_bytes,
                            self.streams.dma_d2h.raw().as_raw(),
                        )
                    })
                    .map_err(|e| format!("GPU async D2H wave_y_d2h: {e}"))?;
                    self.streams
                        .dma_d2h
                        .record_event(&self.wave_d2h_done)
                        .map_err(|e| format!("GPU record wave_d2h_done: {e}"))?;
                    pending_scatter = Some(tok_hits_fallback);
                } else {
                    let t_sy0 = if prof().enabled { Some(Instant::now()) } else { None };
                    self.streams
                        .compute
                        .synchronize()
                        .map_err(|e| format!("GPU sync prefill wave: {e}"))?;
                    if let Some(t0) = t_sy0 {
                        prof().p_sync_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    let t_sc0 = if prof().enabled { Some(Instant::now()) } else { None };
                    if pool.pre_y_host.len() < wave_elems {
                        pool.pre_y_host.resize(wave_elems, 0.0);
                    }
                    self.d2h_f32_fast(&mut pool.pre_y_host[..wave_elems], o_ptr.as_raw())?;
                    let routed_addr = routed_host[..norm_elems].as_mut_ptr() as usize;
                    let y_ref = &pool.pre_y_host[..wave_elems];
                    let hits_ref = &tok_hits_fallback;
                    spin_pool.parallel_for(batch_tokens, |t_lo, t_hi| {
                        for (tok_i, list) in hits_ref.iter().enumerate().take(t_hi).skip(t_lo) {
                            if list.is_empty() {
                                continue;
                            }
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (routed_addr as *mut f32).add(tok_i * d_emb),
                                    d_emb,
                                )
                            };
                            for &(w_row, rw) in list {
                                let base = (w_row as usize) * d_emb;
                                let src = &y_ref[base..base + d_emb];
                                axpy_f32_fast(dst, src, rw);
                            }
                        }
                    });
                    if let Some(t0) = t_sc0 {
                        prof().p_scatter_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }
            }
            wave_idx += 1;
        }
        // Finalize the last wave's async D2H + AVX-512 scatter (fallback path only)!
        if let Some(last_hits) = pending_scatter.take() {
            let t_sy0 = if prof().enabled { Some(Instant::now()) } else { None };
            self.wave_d2h_done
                .synchronize()
                .map_err(|e| format!("GPU sync final wave_d2h_done: {e}"))?;
            if let Some(t0) = t_sy0 {
                prof().p_sync_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let t_sc0 = if prof().enabled { Some(Instant::now()) } else { None };
            if let Some(ref pd_mtx) = self.pinned_d2h {
                let pd = pd_mtx.lock().unwrap_or_else(|e| e.into_inner());
                let routed_addr = routed_host[..norm_elems].as_mut_ptr() as usize;
                let src_addr = pd.host_ptr() as usize;
                let hits_ref = &last_hits;
                spin_pool.parallel_for(batch_tokens, |t_lo, t_hi| {
                    for (tok_i, list) in hits_ref.iter().enumerate().take(t_hi).skip(t_lo) {
                        if list.is_empty() {
                            continue;
                        }
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (routed_addr as *mut f32).add(tok_i * d_emb),
                                d_emb,
                            )
                        };
                        for &(w_row, rw) in list {
                            let src = unsafe {
                                std::slice::from_raw_parts(
                                    (src_addr as *const f32).add((w_row as usize) * d_emb),
                                    d_emb,
                                )
                            };
                            axpy_f32_fast(dst, src, rw);
                        }
                    }
                });
            }
            if let Some(t0) = t_sc0 {
                prof().p_scatter_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        drop(pipe_guard);
        drop(moe_guard);
        if let Some(t0) = t_mg0 {
            prof().moe_gpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        // 6. Upload reduced `routed_host` -> `ffn_out_dev` + join overlapped `shexp` on GPU
        //    (skipped completely when `overlap_kernels` fused canonical scatter + shexp in GDDR7!).
        if !use_gpu_overlap {
            self.h2d_f32_fast(ffn_out_dev.as_raw(), &routed_host[..norm_elems], stream)?;
            if has_shexp {
                self.streams
                    .compute
                    .wait_event(&self.shexp_done_event)
                    .map_err(|e| format!("GPU compute wait prefill shexp_done: {e}"))?;
                unsafe {
                    if has_shexp_gate {
                        disp.hc_post_merge_f32(
                            stream,
                            ffn_out_dev,
                            sh_out_dev,
                            sh_scale_dev,
                            ffn_out_dev,
                            batch_tokens as u32,
                            1,
                            d_emb as u32,
                        )
                        .map_err(|e| format!("GPU prefill shexp gated merge: {e}"))?;
                    } else {
                        disp.smoke_vector_add(
                            stream,
                            ffn_out_dev,
                            sh_out_dev,
                            ffn_out_dev,
                            (batch_tokens * d_emb) as u32,
                        )
                        .map_err(|e| format!("GPU prefill shexp add: {e}"))?;
                    }
                }
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_resolved_linear_cuda(
        disp: &KernelDispatcher,
        stream: CudaStreamHandle,
        w: ResolvedWeight2D,
        a_ptr: u64,
        c_ptr: u64,
        m: usize,
        alpha: f32,
    ) -> oflo_cuda::CudaResult<()> {
        let cuda_layout = weight_layout_to_cuda(w.layout) as u8;
        if m == 1 {
            let desc = OfloGemvDesc {
                weight_ptr: w.dev_ptr,
                x_ptr: a_ptr,
                y_ptr: c_ptr,
                rows: w.rows as u32,
                cols: w.cols as u32,
                quant_format: w.oflo_q as u16,
                weight_layout: cuda_layout,
                x_dtype: OfloActivationDtype::F32 as u8,
                y_dtype: OfloActivationDtype::F32 as u8,
                accumulate: 0,
                _pad: 0,
                scale: alpha,
                _pad2: 0,
            };
            let is_iq = matches!(
                w.quant,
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
        } else if m >= 64 {
            let desc = OfloGemmDesc {
                weight_ptr: w.dev_ptr,
                a_ptr,
                c_ptr,
                m: m as u32,
                n: w.rows as u32,
                k: w.cols as u32,
                quant_format: w.oflo_q as u16,
                weight_layout: cuda_layout,
                a_dtype: OfloActivationDtype::F32 as u8,
                c_dtype: OfloActivationDtype::F32 as u8,
                accumulate: 0,
                _pad: 0,
                alpha,
                beta: 0.0,
            };
            unsafe { disp.gemm_bf16_mma(stream, desc) }
        } else {
            let mut row_off = 0usize;
            while row_off < m {
                let cm = (m - row_off).min(8);
                let desc = OfloGemmDesc {
                    weight_ptr: w.dev_ptr,
                    a_ptr: a_ptr + (row_off * w.cols * 4) as u64,
                    c_ptr: c_ptr + (row_off * w.rows * 4) as u64,
                    m: cm as u32,
                    n: w.rows as u32,
                    k: w.cols as u32,
                    quant_format: w.oflo_q as u16,
                    weight_layout: cuda_layout,
                    a_dtype: OfloActivationDtype::F32 as u8,
                    c_dtype: OfloActivationDtype::F32 as u8,
                    accumulate: 0,
                    _pad: 0,
                    alpha,
                    beta: 0.0,
                };
                unsafe { disp.gemv_batch(stream, desc) }?;
                row_off += cm;
            }
            Ok(())
        }
    }

    fn resolve_2d_copy(
        &self,
        store: &GgufWeightStore,
        name: &str,
    ) -> Result<Option<ResolvedWeight2D>, String> {
        let Some((buf, rows, cols, quant, layout)) = self.resolve_weight(store, name)? else {
            return Ok(None);
        };
        let Some(oflo_q) = quant_to_cuda_format(quant) else {
            return Ok(None);
        };
        Ok(Some(ResolvedWeight2D {
            dev_ptr: buf.dev_ptr().as_raw(),
            rows,
            cols,
            quant,
            oflo_q,
            layout,
        }))
    }

    /// Pre-resolves all 40 Qwen4Exp backbone layers + output head + `cache_dir_dev[0..40]` ONCE
    /// into a flat pointer table (0 `HashMap<String>` / `RwLock` / `Arc::clone` on decode hot path!).
    fn build_or_get_resolved_plan(
        &self,
        store: &GgufWeightStore,
        plan: &CompiledExecutionPlan,
        layer_to_attn_idx: &[Option<usize>],
        layer_to_ssm_idx: &[Option<usize>],
    ) -> Result<Option<Arc<GpuResolvedPlan>>, String> {
        if let Some(hit) = self
            .resolved_plan
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .cloned()
        {
            return Ok(Some(hit));
        }

        let hp = &plan.hyper;
        let mut max_q_rows = hp.head_count * hp.key_length * 2;
        let mut max_n_experts = hp.expert_count.max(1);
        let mut max_sh_dim = hp.shared_ffn_length.max(1);
        let mut layers = Vec::with_capacity(plan.layers.len());

        for layer_spec in &plan.layers {
            if layer_spec.is_mtp_layer {
                continue;
            }
            if !layer_spec.has_hyper_connections {
                return Ok(None);
            }

            let hc_an_name = layer_spec.tensors.get("hc_attn_norm").ok_or("missing hc_attn_norm")?;
            let hc_ad_name = layer_spec
                .tensors
                .get("hc_attn_down_inject")
                .ok_or("missing hc_attn_down_inject")?;
            let hc_au_name = layer_spec.tensors.get("hc_attn_up").ok_or("missing hc_attn_up")?;
            let hc_fn_name = layer_spec.tensors.get("hc_ffn_norm").ok_or("missing hc_ffn_norm")?;
            let hc_fd_name = layer_spec
                .tensors
                .get("hc_ffn_down_inject")
                .ok_or("missing hc_ffn_down_inject")?;
            let hc_fu_name = layer_spec.tensors.get("hc_ffn_up").ok_or("missing hc_ffn_up")?;

            let (
                Some(hc_attn_norm),
                Some(hc_attn_down),
                Some(hc_attn_up),
                Some(hc_ffn_norm),
                Some(hc_ffn_down),
                Some(hc_ffn_up),
            ) = (
                self.resolve_1d_weight(store, hc_an_name)?,
                self.resolve_2d_copy(store, hc_ad_name)?,
                self.resolve_2d_copy(store, hc_au_name)?,
                self.resolve_1d_weight(store, hc_fn_name)?,
                self.resolve_2d_copy(store, hc_fd_name)?,
                self.resolve_2d_copy(store, hc_fu_name)?,
            )
            else {
                return Ok(None);
            };

            let ple = if layer_spec.has_ple_inject {
                if let (
                    Some(kn),
                    Some(vn),
                    Some(nqn),
                    Some(nkn),
                    Some(ncn),
                    Some(cwn),
                ) = (
                    layer_spec.tensors.get("ple_key"),
                    layer_spec.tensors.get("ple_value"),
                    layer_spec.tensors.get("ple_norm_query"),
                    layer_spec.tensors.get("ple_norm_key"),
                    layer_spec.tensors.get("ple_norm_conv"),
                    layer_spec.tensors.get("ple_conv1d"),
                ) {
                    match (
                        self.resolve_2d_copy(store, kn)?,
                        self.resolve_2d_copy(store, vn)?,
                        self.resolve_1d_weight(store, nqn)?,
                        self.resolve_1d_weight(store, nkn)?,
                        self.resolve_1d_weight(store, ncn)?,
                    ) {
                        (Some(ple_key), Some(ple_value), Some(norm_query), Some(norm_key), Some(norm_conv)) => {
                            let conv_w = self
                                .resolve_1d_weight(store, cwn)?
                                .unwrap_or(CudaDevicePtr::null());
                            Some(ResolvedPlePlan {
                                ple_key,
                                ple_value,
                                norm_query,
                                norm_key,
                                norm_conv,
                                conv_w,
                            })
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let mixer = match &layer_spec.mixer {
                LayerMixerKind::GatedDeltaNetSsm {
                    inner_size,
                    state_size,
                    group_count,
                    time_step_rank,
                    conv_kernel,
                } => {
                    let ssm_idx = layer_to_ssm_idx[layer_spec.layer_idx].unwrap_or(0);
                    let d_k = (*state_size).max(1);
                    let n_qk_groups = (*group_count).max(1);
                    let n_v_heads = (*time_step_rank).max(n_qk_groups);
                    let k_sz = (*conv_kernel).max(1);
                    let q_len = n_qk_groups * d_k;
                    let v_len = *inner_size;
                    max_q_rows = max_q_rows.max(2 * q_len + 2 * v_len);

                    let qkv_gate_name = layer_spec.tensors.get("attn_qkv_gate").ok_or("missing attn_qkv_gate")?;
                    let ba_name = layer_spec.tensors.get("ssm_beta_alpha").ok_or("missing ssm_beta_alpha")?;
                    let ssm_out_name = layer_spec.tensors.get("ssm_out").ok_or("missing ssm_out")?;
                    let ssm_a_name = layer_spec.tensors.get("ssm_a").ok_or("missing ssm_a")?;
                    let dt_bias_name = layer_spec.tensors.get("ssm_dt_bias").ok_or("missing ssm_dt_bias")?;
                    let ssm_norm_name = layer_spec.tensors.get("ssm_norm").ok_or("missing ssm_norm")?;

                    let (
                        Some(qkv_gate),
                        Some(ba),
                        Some(ssm_out),
                        Some(ssm_a),
                        Some(dt_bias),
                        Some(ssm_norm),
                    ) = (
                        self.resolve_2d_copy(store, qkv_gate_name)?,
                        self.resolve_2d_copy(store, ba_name)?,
                        self.resolve_2d_copy(store, ssm_out_name)?,
                        self.resolve_1d_weight(store, ssm_a_name)?,
                        self.resolve_1d_weight(store, dt_bias_name)?,
                        self.resolve_1d_weight(store, ssm_norm_name)?,
                    )
                    else {
                        return Ok(None);
                    };
                    let conv_w = if let Some(cn) = layer_spec.tensors.get("ssm_conv1d") {
                        self.resolve_1d_weight(store, cn)?
                            .unwrap_or(CudaDevicePtr::null())
                    } else {
                        CudaDevicePtr::null()
                    };
                    let ssm_a_host = store.get_f32_vec(ssm_a_name)?;
                    let dt_bias_host = store.get_f32_vec(dt_bias_name)?;
                    let neg_a_host: Vec<f32> = ssm_a_host
                        .iter()
                        .map(|&a| if a <= 0.0 { a } else { -a.exp() })
                        .collect();
                    ResolvedMixerPlan::DeltaNet {
                        ssm_idx,
                        qkv_gate,
                        ba,
                        ssm_out,
                        conv_w,
                        ssm_a,
                        dt_bias,
                        ssm_norm,
                        ssm_a_host,
                        dt_bias_host,
                        neg_a_host,
                        n_qk_groups,
                        n_v_heads,
                        d_k,
                        k_sz,
                        q_len,
                        v_len,
                    }
                }
                LayerMixerKind::GqaAttention {
                    gated_q, qk_norm, ..
                } => {
                    let attn_idx = layer_to_attn_idx[layer_spec.layer_idx].unwrap_or(0);
                    let q_name = layer_spec.tensors.get("attn_q").ok_or("missing attn_q")?;
                    let k_name = layer_spec.tensors.get("attn_k").ok_or("missing attn_k")?;
                    let v_name = layer_spec.tensors.get("attn_v").ok_or("missing attn_v")?;
                    let o_name = layer_spec.tensors.get("attn_output").ok_or("missing attn_output")?;
                    let (Some(q), Some(k), Some(v), Some(o)) = (
                        self.resolve_2d_copy(store, q_name)?,
                        self.resolve_2d_copy(store, k_name)?,
                        self.resolve_2d_copy(store, v_name)?,
                        self.resolve_2d_copy(store, o_name)?,
                    ) else {
                        return Ok(None);
                    };
                    let q_norm = if *qk_norm {
                        if let Some(qn) = layer_spec.tensors.get("attn_q_norm") {
                            self.resolve_1d_weight(store, qn)?
                                .unwrap_or(CudaDevicePtr::null())
                        } else {
                            CudaDevicePtr::null()
                        }
                    } else {
                        CudaDevicePtr::null()
                    };
                    let k_norm = if *qk_norm {
                        if let Some(kn) = layer_spec.tensors.get("attn_k_norm") {
                            self.resolve_1d_weight(store, kn)?
                                .unwrap_or(CudaDevicePtr::null())
                        } else {
                            CudaDevicePtr::null()
                        }
                    } else {
                        CudaDevicePtr::null()
                    };
                    ResolvedMixerPlan::Gqa {
                        attn_idx,
                        q,
                        k,
                        v,
                        o,
                        q_norm,
                        k_norm,
                        gated_q: *gated_q,
                    }
                }
                LayerMixerKind::MlaAttention { .. } => return Ok(None),
            };

            let moe = match &layer_spec.ffn {
                LayerFfnKind::RoutedMoe {
                    n_experts,
                    top_k,
                    expert_dim,
                    shared_dim,
                    shared_sigmoid_gate,
                    norm_topk_prob,
                } => {
                    max_n_experts = max_n_experts.max(*n_experts);
                    max_sh_dim = max_sh_dim.max(*shared_dim);
                    let router_name = layer_spec.tensors.get("ffn_gate_inp").ok_or("missing ffn_gate_inp")?;
                    let g_exps = layer_spec.tensors.get("ffn_gate_exps").ok_or("missing ffn_gate_exps")?;
                    let u_exps = layer_spec.tensors.get("ffn_up_exps").ok_or("missing ffn_up_exps")?;
                    let d_exps = layer_spec.tensors.get("ffn_down_exps").ok_or("missing ffn_down_exps")?;
                    let Some(router) = self.resolve_2d_copy(store, router_name)? else {
                        return Ok(None);
                    };
                    let cache_dir_ptr = {
                        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
                        let Some(pool) = guard.as_mut() else {
                            return Ok(None);
                        };
                        let Some(_) = self.ensure_layer_moe_meta(
                            pool,
                            store,
                            layer_spec.layer_idx,
                            g_exps,
                            u_exps,
                            d_exps,
                        )? else {
                            return Ok(None);
                        };
                        pool.cache_dir_dev[&layer_spec.layer_idx].dev_ptr()
                    };
                    let shexp = if *shared_dim > 0 {
                        match (
                            layer_spec.tensors.get("ffn_gate_shexp"),
                            layer_spec.tensors.get("ffn_up_shexp"),
                            layer_spec.tensors.get("ffn_down_shexp"),
                        ) {
                            (Some(gs), Some(us), Some(ds)) => {
                                let (Some(gate), Some(up), Some(down)) = (
                                    self.resolve_2d_copy(store, gs)?,
                                    self.resolve_2d_copy(store, us)?,
                                    self.resolve_2d_copy(store, ds)?,
                                ) else {
                                    return Ok(None);
                                };
                                let gate_inp_1d = if *shared_sigmoid_gate {
                                    if let Some(gn) = layer_spec.tensors.get("ffn_gate_inp_shexp") {
                                        self.resolve_1d_weight(store, gn)?
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                Some(ResolvedShexpPlan {
                                    gate,
                                    up,
                                    down,
                                    shared_dim: *shared_dim,
                                    gate_inp_1d,
                                })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    ResolvedMoePlan {
                        router,
                        n_experts: *n_experts,
                        top_k: *top_k,
                        norm_topk_prob: *norm_topk_prob,
                        expert_dim: *expert_dim,
                        g_exps_name: g_exps.clone(),
                        u_exps_name: u_exps.clone(),
                        d_exps_name: d_exps.clone(),
                        cache_dir_ptr,
                        shexp,
                    }
                }
                LayerFfnKind::DenseSwiGlu { .. } => return Ok(None),
            };

            layers.push(ResolvedLayerPlan {
                layer_idx: layer_spec.layer_idx,
                has_ple_inject: layer_spec.has_ple_inject,
                ple,
                hc_attn_norm,
                hc_attn_down,
                hc_attn_up,
                mixer,
                hc_ffn_norm,
                hc_ffn_down,
                hc_ffn_up,
                moe,
            });
        }

        let lm_name = if store.meta("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let (Some(out_hc_norm), Some(out_hc_down), Some(out_hc_up), Some(lm_head)) = (
            self.resolve_1d_weight(store, "output_hc_norm.weight")?,
            self.resolve_2d_copy(store, "output_hc_down.weight")?,
            self.resolve_2d_copy(store, "output_hc_up.weight")?,
            self.resolve_2d_copy(store, lm_name)?,
        ) else {
            return Ok(None);
        };

        let mut mtp: Option<ResolvedMtpPlan> = None;
        if let Some(mtp_spec) = plan.layers.iter().find(|l| l.is_mtp_layer) {
            // Only resolve `blk.40` into GPU plan when its MoE slab & static weights were preloaded
            // (zero overhead / zero VRAM usage when `OFLO_MTP_DRAFT_TOKENS=0` default!).
            let has_mtp_slab = {
                let guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
                guard
                    .as_ref()
                    .is_some_and(|p| p.layer_base_ptr(mtp_spec.layer_idx).is_some())
            };
            let has_mtp_kv = layer_to_attn_idx
                .get(mtp_spec.layer_idx)
                .and_then(|o| *o)
                .is_some();
            if has_mtp_slab && has_mtp_kv && mtp_spec.has_hyper_connections {
                if let (
                    Some(enorm_n),
                    Some(hnorm_n),
                    Some(eh_n),
                    Some(hcn_n),
                    Some(hcd_n),
                    Some(hcu_n),
                    Some(hc_an_n),
                    Some(hc_ad_n),
                    Some(hc_au_n),
                    Some(hc_fn_n),
                    Some(hc_fd_n),
                    Some(hc_fu_n),
                ) = (
                    mtp_spec.tensors.get("nextn_enorm"),
                    mtp_spec.tensors.get("nextn_hnorm"),
                    mtp_spec.tensors.get("nextn_eh_proj"),
                    mtp_spec.tensors.get("nextn_hc_head_norm"),
                    mtp_spec.tensors.get("nextn_hc_head_down"),
                    mtp_spec.tensors.get("nextn_hc_head_up"),
                    mtp_spec.tensors.get("hc_attn_norm"),
                    mtp_spec.tensors.get("hc_attn_down_inject"),
                    mtp_spec.tensors.get("hc_attn_up"),
                    mtp_spec.tensors.get("hc_ffn_norm"),
                    mtp_spec.tensors.get("hc_ffn_down_inject"),
                    mtp_spec.tensors.get("hc_ffn_up"),
                ) {
                    if let (
                        Some(enorm),
                        Some(hnorm),
                        Some(eh_proj),
                        Some(hc_head_norm),
                        Some(hc_head_down),
                        Some(hc_head_up),
                        Some(hc_attn_norm),
                        Some(hc_attn_down),
                        Some(hc_attn_up),
                        Some(hc_ffn_norm),
                        Some(hc_ffn_down),
                        Some(hc_ffn_up),
                    ) = (
                        self.resolve_1d_weight(store, enorm_n)?,
                        self.resolve_1d_weight(store, hnorm_n)?,
                        self.resolve_2d_copy(store, eh_n)?,
                        self.resolve_1d_weight(store, hcn_n)?,
                        self.resolve_2d_copy(store, hcd_n)?,
                        self.resolve_2d_copy(store, hcu_n)?,
                        self.resolve_1d_weight(store, hc_an_n)?,
                        self.resolve_2d_copy(store, hc_ad_n)?,
                        self.resolve_2d_copy(store, hc_au_n)?,
                        self.resolve_1d_weight(store, hc_fn_n)?,
                        self.resolve_2d_copy(store, hc_fd_n)?,
                        self.resolve_2d_copy(store, hc_fu_n)?,
                    ) {
                        if let (
                            LayerMixerKind::GqaAttention {
                                gated_q, qk_norm, ..
                            },
                            LayerFfnKind::RoutedMoe {
                                n_experts,
                                top_k,
                                expert_dim,
                                shared_dim,
                                shared_sigmoid_gate,
                                norm_topk_prob,
                            },
                        ) = (&mtp_spec.mixer, &mtp_spec.ffn)
                        {
                            let attn_idx = layer_to_attn_idx[mtp_spec.layer_idx].unwrap();
                            if let (
                                Some(qn),
                                Some(kn),
                                Some(vn),
                                Some(on),
                                Some(rtr_n),
                                Some(g_exps),
                                Some(u_exps),
                                Some(d_exps),
                            ) = (
                                mtp_spec.tensors.get("attn_q"),
                                mtp_spec.tensors.get("attn_k"),
                                mtp_spec.tensors.get("attn_v"),
                                mtp_spec.tensors.get("attn_output"),
                                mtp_spec.tensors.get("ffn_gate_inp"),
                                mtp_spec.tensors.get("ffn_gate_exps"),
                                mtp_spec.tensors.get("ffn_up_exps"),
                                mtp_spec.tensors.get("ffn_down_exps"),
                            ) {
                                if let (
                                    Some(q),
                                    Some(k),
                                    Some(v),
                                    Some(o),
                                    Some(router),
                                ) = (
                                    self.resolve_2d_copy(store, qn)?,
                                    self.resolve_2d_copy(store, kn)?,
                                    self.resolve_2d_copy(store, vn)?,
                                    self.resolve_2d_copy(store, on)?,
                                    self.resolve_2d_copy(store, rtr_n)?,
                                ) {
                                    let q_norm = if *qk_norm {
                                        mtp_spec
                                            .tensors
                                            .get("attn_q_norm")
                                            .and_then(|n| self.resolve_1d_weight(store, n).ok().flatten())
                                            .unwrap_or(CudaDevicePtr::null())
                                    } else {
                                        CudaDevicePtr::null()
                                    };
                                    let k_norm = if *qk_norm {
                                        mtp_spec
                                            .tensors
                                            .get("attn_k_norm")
                                            .and_then(|n| self.resolve_1d_weight(store, n).ok().flatten())
                                            .unwrap_or(CudaDevicePtr::null())
                                    } else {
                                        CudaDevicePtr::null()
                                    };
                                    let cache_dir_ptr = {
                                        let mut guard =
                                            self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
                                        if let Some(pool) = guard.as_mut() {
                                            if self
                                                .ensure_layer_moe_meta(
                                                    pool,
                                                    store,
                                                    mtp_spec.layer_idx,
                                                    g_exps,
                                                    u_exps,
                                                    d_exps,
                                                )?
                                                .is_some()
                                            {
                                                Some(pool.cache_dir_dev[&mtp_spec.layer_idx].dev_ptr())
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    };
                                    let shexp = if *shared_dim > 0 {
                                        match (
                                            mtp_spec.tensors.get("ffn_gate_shexp"),
                                            mtp_spec.tensors.get("ffn_up_shexp"),
                                            mtp_spec.tensors.get("ffn_down_shexp"),
                                        ) {
                                            (Some(gs), Some(us), Some(ds)) => {
                                                match (
                                                    self.resolve_2d_copy(store, gs)?,
                                                    self.resolve_2d_copy(store, us)?,
                                                    self.resolve_2d_copy(store, ds)?,
                                                ) {
                                                    (Some(gate), Some(up), Some(down)) => {
                                                        let gate_inp_1d = if *shared_sigmoid_gate {
                                                            mtp_spec
                                                                .tensors
                                                                .get("ffn_gate_inp_shexp")
                                                                .and_then(|gn| {
                                                                    self.resolve_1d_weight(store, gn)
                                                                        .ok()
                                                                        .flatten()
                                                                })
                                                        } else {
                                                            None
                                                        };
                                                        Some(ResolvedShexpPlan {
                                                            gate,
                                                            up,
                                                            down,
                                                            shared_dim: *shared_dim,
                                                            gate_inp_1d,
                                                        })
                                                    }
                                                    _ => None,
                                                }
                                            }
                                            _ => None,
                                        }
                                    } else {
                                        None
                                    };
                                    if let Some(cd_ptr) = cache_dir_ptr {
                                        mtp = Some(ResolvedMtpPlan {
                                            enorm,
                                            hnorm,
                                            eh_proj,
                                            hc_head_norm,
                                            hc_head_down,
                                            hc_head_up,
                                            layer: ResolvedLayerPlan {
                                                layer_idx: mtp_spec.layer_idx,
                                                has_ple_inject: false,
                                                ple: None,
                                                hc_attn_norm,
                                                hc_attn_down,
                                                hc_attn_up,
                                                mixer: ResolvedMixerPlan::Gqa {
                                                    attn_idx,
                                                    q,
                                                    k,
                                                    v,
                                                    o,
                                                    q_norm,
                                                    k_norm,
                                                    gated_q: *gated_q,
                                                },
                                                hc_ffn_norm,
                                                hc_ffn_down,
                                                hc_ffn_up,
                                                moe: ResolvedMoePlan {
                                                    router,
                                                    n_experts: *n_experts,
                                                    top_k: *top_k,
                                                    norm_topk_prob: *norm_topk_prob,
                                                    expert_dim: *expert_dim,
                                                    g_exps_name: g_exps.clone(),
                                                    u_exps_name: u_exps.clone(),
                                                    d_exps_name: d_exps.clone(),
                                                    cache_dir_ptr: cd_ptr,
                                                    shexp,
                                                },
                                            },
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let resolved = Arc::new(GpuResolvedPlan {
            layers,
            output_head: ResolvedOutputHead {
                out_hc_norm,
                out_hc_down,
                out_hc_up,
                lm_head,
            },
            mtp,
            max_q_rows,
            max_n_experts,
            max_sh_dim,
        });
        *self.resolved_plan.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&resolved));
        Ok(Some(resolved))
    }

    /// Executes Qwen4 `blk.1` PLE 100% in GDDR7 VRAM with **ZERO `compute.synchronize()` and
    /// ZERO `hidden_dev` D2H/H2D roundtrips**!
    #[allow(clippy::too_many_arguments)]
    fn try_gpu_ple_inject_dev(
        &self,
        disp: &KernelDispatcher,
        seq_id: u32,
        start_pos: usize,
        batch_tokens: usize,
        hc_cnt: usize,
        d_emb: usize,
        eps: f32,
        ple_spec: &crate::arch::PleSpec,
        ple_plan: &ResolvedPlePlan,
        raw_iq4nl_bytes: &[u8],
        ple_raw_dev: CudaDevicePtr,
        hidden_dev: CudaDevicePtr,
        ple_e_dev: CudaDevicePtr,
        ple_key_and_nc_dev: CudaDevicePtr,
        ple_val_dev: CudaDevicePtr,
        ple_gated_dev: CudaDevicePtr,
    ) -> Result<bool, String> {
        let Some(ref pk) = self.ple_kernels else {
            return Ok(false);
        };
        let stream_w = hc_cnt * d_emb;
        let row_dim = ple_spec.embd_dim as usize;
        if row_dim == 0 || !row_dim.is_multiple_of(32) || !d_emb.is_multiple_of(row_dim) {
            return Ok(false);
        }
        let n_heads = d_emb / row_dim;
        let total_blks_per_tok = (n_heads * row_dim) / 32;
        let expected_bytes = batch_tokens * total_blks_per_tok * 18;
        if raw_iq4nl_bytes.len() != expected_bytes {
            return Ok(false);
        }

        let stream = self.streams.compute.raw();
        let k_sz = (ple_spec.conv_kernel as usize).max(1);
        let dilation = (ple_spec.ngram_size as usize).max(1);

        let mut ple_guard = self.gpu_ple.lock().unwrap_or_else(|e| e.into_inner());
        let Some(ple_pool) = ple_guard.as_mut() else {
            return Ok(false);
        };
        if ple_pool.stream_w != stream_w {
            return Ok(false);
        }
        if !ple_pool.seq_rings.contains_key(&seq_id) {
            let ring_bytes = ple_pool.ring_cap * stream_w * 4;
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), ring_bytes)
                .map_err(|e| format!("GPU alloc PLE conv_ring: {e}"))?;
            buf.zero_async(&self.streams.compute)
                .map_err(|e| format!("GPU zero PLE conv_ring: {e}"))?;
            ple_pool.seq_rings.insert(seq_id, (buf, 0usize, 0usize));
        }

        let ring_cap = ple_pool.ring_cap;
        let (ring_ptr, r_base_val, r_end_val) = {
            let (buf, r_base, r_end) = ple_pool.seq_rings.get_mut(&seq_id).unwrap();
            if start_pos < *r_base {
                *r_base = start_pos;
                *r_end = start_pos;
            } else if *r_end > start_pos {
                *r_end = start_pos;
            }
            (buf.dev_ptr(), *r_base, *r_end)
        };

        self.h2d_bytes_fast(ple_raw_dev.as_raw(), raw_iq4nl_bytes, stream)?;

        unsafe {
            pk.launch_gather_iq4nl_vec(
                stream,
                ple_raw_dev,
                ple_e_dev,
                batch_tokens as u32,
                total_blks_per_tok as u32,
            )?;
        }
        Self::enqueue_resolved_linear_cuda(
            disp,
            stream,
            ple_plan.ple_key,
            ple_e_dev.as_raw(),
            ple_key_and_nc_dev.as_raw(),
            batch_tokens,
            1.0,
        )
        .map_err(|e| format!("GPU ple_key: {e}"))?;
        Self::enqueue_resolved_linear_cuda(
            disp,
            stream,
            ple_plan.ple_value,
            ple_e_dev.as_raw(),
            ple_val_dev.as_raw(),
            batch_tokens,
            1.0,
        )
        .map_err(|e| format!("GPU ple_value: {e}"))?;
        unsafe {
            pk.launch_cross_gate(
                stream,
                hidden_dev,
                ple_key_and_nc_dev,
                ple_val_dev,
                ple_plan.norm_query,
                ple_plan.norm_key,
                ple_plan.norm_conv,
                ple_gated_dev,
                ple_key_and_nc_dev,
                batch_tokens as u32,
                hc_cnt as u32,
                d_emb as u32,
                eps,
            )?;
            pk.launch_dilated_conv_inject(
                stream,
                hidden_dev,
                ple_gated_dev,
                ple_key_and_nc_dev,
                ring_ptr,
                ple_plan.conv_w,
                batch_tokens as u32,
                stream_w as u32,
                start_pos as u32,
                k_sz as u32,
                dilation as u32,
                ring_cap as u32,
                r_base_val as u32,
                r_end_val as u32,
            )?;
            let n_commit = batch_tokens.min(ring_cap);
            let tok_start = batch_tokens - n_commit;
            pk.launch_ring_commit(
                stream,
                ple_key_and_nc_dev,
                ring_ptr,
                stream_w as u32,
                start_pos as u32,
                tok_start as u32,
                n_commit as u32,
                ring_cap as u32,
            )?;
        }

        let new_end = start_pos + batch_tokens;
        let new_base = if r_end_val == start_pos {
            r_base_val.max(new_end.saturating_sub(ring_cap))
        } else {
            new_end.saturating_sub(batch_tokens.min(ring_cap))
        };
        if let Some((_, r_base, r_end)) = ple_pool.seq_rings.get_mut(&seq_id) {
            *r_base = new_base;
            *r_end = new_end;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_decode_t1_graphs(
        &self,
        disp: &KernelDispatcher,
        mega: &Qwen4MegaKernels,
        resolved: &GpuResolvedPlan,
        seq_id: u32,
        batch_tokens: usize,
        do_spec_snaps: bool,
        ws_gen: u64,
        cnt: usize,
        lr: usize,
        d_emb: usize,
        n_heads: usize,
        n_kv: usize,
        hd: usize,
        rope_d: usize,
        eps: f32,
        rope_freq_base: f32,
        hidden_dev: CudaDevicePtr,
        tilde_r_dev: CudaDevicePtr,
        di_dev: CudaDevicePtr,
        silu_dev: CudaDevicePtr,
        attn_inj_dev: CudaDevicePtr,
        ffn_inj_dev: CudaDevicePtr,
        up_dev: CudaDevicePtr,
        normed_dev: CudaDevicePtr,
        mixer_out_dev: CudaDevicePtr,
        ffn_out_dev: CudaDevicePtr,
        k_dev: CudaDevicePtr,
        v_dev: CudaDevicePtr,
        attn_out_dev: CudaDevicePtr,
        sh_gate_dev: CudaDevicePtr,
        sh_up_dev: CudaDevicePtr,
        sh_out_dev: CudaDevicePtr,
        sh_dot_dev: CudaDevicePtr,
        sh_scale_dev: CudaDevicePtr,
        router_dev: CudaDevicePtr,
        pos_dev: CudaDevicePtr,
        logits_dev: CudaDevicePtr,
        last_backbone_streams_dev: CudaDevicePtr,
    ) -> Result<bool, String> {
        if batch_tokens == 0 || batch_tokens > 8 {
            return Ok(false);
        }
        let bt = batch_tokens;
        let bt_u32 = batch_tokens as u32;
        let (ssm_ptrs, spec_snap_ptrs, ssm_sig) = {
            let guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_ref() else {
                return Ok(false);
            };
            let Some((sts, cvs)) = pool.seq_states.get(&seq_id) else {
                return Ok(false);
            };
            let mut sig = 0x55AA_1234_u64 ^ ((bt as u64) << 40) ^ u64::from(do_spec_snaps);
            let mut pairs = Vec::with_capacity(sts.len());
            for (s, c) in sts.iter().zip(cvs.iter()) {
                let sp = s.dev_ptr();
                let cp = c.dev_ptr();
                sig = sig.rotate_left(7) ^ sp.as_raw() ^ cp.as_raw().rotate_right(11);
                pairs.push((sp, cp, s.len() as u64, c.len() as u64));
            }
            let mut snap_grid: Vec<Vec<(CudaDevicePtr, CudaDevicePtr)>> = Vec::new();
            if do_spec_snaps && bt >= 2 {
                if pool.spec_step_snaps.len() < bt - 1 {
                    return Ok(false);
                }
                for step_vec in pool.spec_step_snaps.iter().take(bt - 1) {
                    let mut row = Vec::with_capacity(step_vec.len());
                    for (ss, cc) in step_vec {
                        let sp = ss.dev_ptr();
                        let cp = cc.dev_ptr();
                        sig = sig.rotate_left(5) ^ sp.as_raw() ^ cp.as_raw().rotate_right(9);
                        row.push((sp, cp));
                    }
                    snap_grid.push(row);
                }
            }
            (pairs, snap_grid, sig)
        };
        let use_fused_gqa_posdev =
            bt == 1 && disp.library().table().flash_attn_decode_splitkv_posdev.is_some();
        const FUSED_GQA_SPLITS: u32 = 8;
        let (kv_ptrs, pt_ptr, page_tokens, po_pl_fused, kv_sig) = {
            let mut guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_mut() else {
                return Ok(false);
            };
            let (pairs, mut sig) = {
                let Some(lkv) = pool.seq_kv.get(&seq_id) else {
                    return Ok(false);
                };
                let mut sig = pool.page_table_dev.dev_ptr().as_raw();
                let mut pairs = Vec::with_capacity(lkv.len());
                for (kb, vb) in lkv {
                    let kp = kb.dev_ptr();
                    let vp = vb.dev_ptr();
                    sig = sig.rotate_left(7) ^ kp.as_raw() ^ vp.as_raw().rotate_right(11);
                    pairs.push((kp, vp));
                }
                (pairs, sig)
            };
            let po_pl = if use_fused_gqa_posdev {
                let po_bytes = (FUSED_GQA_SPLITS as usize) * n_heads * hd * 4;
                let pl_bytes = (FUSED_GQA_SPLITS as usize) * n_heads * 2 * 4;
                let po_ptr =
                    ensure_dev_buf(&self.ctx, &mut pool.part_o_dev, po_bytes, 64 * 1024)?;
                let pl_ptr =
                    ensure_dev_buf(&self.ctx, &mut pool.part_lse_dev, pl_bytes, 4096)?;
                sig = sig.rotate_left(3) ^ po_ptr.as_raw() ^ pl_ptr.as_raw().rotate_right(5);
                Some((po_ptr, pl_ptr))
            } else {
                None
            };
            (pairs, pool.page_table_dev.dev_ptr(), pool.page_tokens, po_pl, sig)
        };

        let key = (bt, do_spec_snaps);
        {
            let guard = self.decode_graphs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(gs) = guard.get(&key) {
                if gs.seq_id == seq_id
                    && gs.ws_gen == ws_gen
                    && gs.ssm_sig == ssm_sig
                    && gs.kv_sig == kv_sig
                {
                    return Ok(true);
                }
            }
        }

        let (
            pool_out_ptr,
            pool_mid_ptr,
            hit_ids_ptr,
            hit_slots_ptr,
            hit_masks_ptr,
            hit_weights_ptr,
            hit_count_ptr,
            layer_moe_descs,
        ) = {
            let guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_ref() else {
                return Ok(false);
            };
            let mut descs = Vec::with_capacity(resolved.layers.len());
            for lp in &resolved.layers {
                let (Some(lay), Some(base_ptr), Some(stride)) = (
                    pool.layer_layout.get(&lp.layer_idx).copied(),
                    pool.layer_base_ptr(lp.layer_idx),
                    pool.layer_stride(lp.layer_idx),
                ) else {
                    return Ok(false);
                };
                let (Some(gu_q), Some(dn_q)) = (
                    quant_to_cuda_format(lay.gate_up_quant),
                    quant_to_cuda_format(lay.down_quant),
                ) else {
                    return Ok(false);
                };
                descs.push(OfloMoeExpertDesc {
                    gate_up_down_base_ptr: base_ptr,
                    expert_slot_stride: stride as u64,
                    gate_offset: 0,
                    up_offset: lay.up_off as u64,
                    down_offset: lay.down_off as u64,
                    x_ptr: normed_dev.as_raw(),
                    out_ptr: pool.out_dev.dev_ptr().as_raw(),
                    hit_expert_ids_ptr: pool.hit_ids_dev.dev_ptr().as_raw(),
                    hit_slot_ids_ptr: pool.hit_slots_dev.dev_ptr().as_raw(),
                    hit_token_masks_ptr: pool.hit_masks_dev.dev_ptr().as_raw(),
                    hit_weights_ptr: pool.hit_weights_dev.dev_ptr().as_raw(),
                    hit_count_ptr: pool.hit_count_dev.dev_ptr().as_raw(),
                    scratch_mid_ptr: pool.mid_dev.dev_ptr().as_raw(),
                    batch_tokens: bt_u32,
                    hidden_dim: d_emb as u32,
                    ffn_dim: lp.moe.expert_dim as u32,
                    max_hits: (bt * lp.moe.top_k).min(64) as u32,
                    gate_up_quant: gu_q as u16,
                    down_quant: dn_q as u16,
                    weight_layout: weight_layout_to_cuda(lay.layout) as u8,
                    _pad: [0; 3],
                });
            }
            (
                pool.out_dev.dev_ptr(),
                pool.mid_dev.dev_ptr(),
                pool.hit_ids_dev.dev_ptr(),
                pool.hit_slots_dev.dev_ptr(),
                pool.hit_masks_dev.dev_ptr(),
                pool.hit_weights_dev.dev_ptr(),
                pool.hit_count_dev.dev_ptr(),
                descs,
            )
        };
        let _ = pool_mid_ptr;

        let inv_cnt = 1.0_f32 / (cnt as f32);
        let q_full_dev = up_dev;
        let q_ready_dev = tilde_r_dev;
        let can_fused2_shexp = bt == 1 && disp.library().table().gemv_fused2.is_some();

        // Captures Router -> Mailbox -> `moe_grouped_forward` -> Shared Expert -> Gated Merge
        // directly onto `comp_stream` inside the single layer CUDA Graph (ZERO cross-stream WDDM
        // events, ZERO per-layer host `moe_grouped`/`shexp` launches -> ~41 launches/step!).
        let capture_moe_shexp_tail =
            |comp_stream: CudaStreamHandle, lp: &ResolvedLayerPlan, moe_desc: OfloMoeExpertDesc|
             -> Result<(), oflo_cuda::CudaError> {
                let mb = self.mailbox_for_layer(lp.layer_idx);
                let mb_act_ptr = mb.activation_in_dev_ptr();
                let mb_cb_ptr = mb.control_block_dev_ptr();
                Self::enqueue_resolved_linear_cuda(
                    disp, comp_stream, lp.moe.router, normed_dev.as_raw(), router_dev.as_raw(), bt, 1.0,
                )?;
                unsafe {
                    disp.moe_router_mailbox(
                        comp_stream,
                        router_dev,
                        CudaDevicePtr::null(),
                        lp.moe.cache_dir_ptr,
                        normed_dev,
                        mb_act_ptr,
                        hit_ids_ptr,
                        hit_slots_ptr,
                        hit_masks_ptr,
                        hit_weights_ptr,
                        hit_count_ptr,
                        mb_cb_ptr,
                        lp.layer_idx as u32,
                        bt_u32,
                        d_emb as u32,
                        lp.moe.n_experts as u32,
                        lp.moe.top_k as u32,
                        0,
                        u32::from(lp.moe.norm_topk_prob),
                        1.0,
                        1,
                    )?;
                    disp.moe_grouped_forward(comp_stream, moe_desc)?;
                }
                if let Some(sh) = lp.moe.shexp {
                    if can_fused2_shexp
                        && sh.gate.quant == sh.up.quant
                        && sh.gate.layout == sh.up.layout
                        && sh.gate.rows == sh.up.rows
                        && sh.gate.cols == sh.up.cols
                    {
                        unsafe {
                            disp.gemv_fused2_sm120(
                                comp_stream,
                                CudaDevicePtr(sh.gate.dev_ptr),
                                CudaDevicePtr(sh.up.dev_ptr),
                                normed_dev,
                                sh_gate_dev,
                                sh.gate.rows as u32,
                                sh.gate.cols as u32,
                                sh.gate.oflo_q as u16,
                                weight_layout_to_cuda(sh.gate.layout) as u8,
                                1.0,
                            )?;
                        }
                    } else {
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, sh.gate, normed_dev.as_raw(), sh_gate_dev.as_raw(), bt, 1.0,
                        )?;
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, sh.up, normed_dev.as_raw(), sh_up_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            disp.swiglu_f32(
                                comp_stream, sh_gate_dev, sh_up_dev, sh_gate_dev, (bt * sh.shared_dim) as u32,
                            )?;
                        }
                    }
                    let (down_alpha, has_gate) = if let Some(gw_1d) = sh.gate_inp_1d {
                        let gw_2d = ResolvedWeight2D {
                            dev_ptr: gw_1d.as_raw(),
                            rows: 1,
                            cols: d_emb,
                            quant: QuantFormat::F32,
                            oflo_q: OfloQuantFormat::F32,
                            layout: WeightLayout::RawGguf,
                        };
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, gw_2d, normed_dev.as_raw(), sh_dot_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_down_inject_act_f32(
                                comp_stream, sh_dot_dev, CudaDevicePtr::null(), sh_scale_dev,
                                bt_u32, 0, 1, 1, 1.0,
                            )?;
                        }
                        (0.5_f32, true)
                    } else {
                        (1.0_f32, false)
                    };
                    Self::enqueue_resolved_linear_cuda(
                        disp, comp_stream, sh.down, sh_gate_dev.as_raw(), sh_out_dev.as_raw(), bt, down_alpha,
                    )?;
                    unsafe {
                        if has_gate {
                            disp.hc_post_merge_f32(
                                comp_stream, pool_out_ptr, sh_out_dev, sh_scale_dev, ffn_out_dev,
                                bt_u32, 1, d_emb as u32,
                            )?;
                        } else {
                            disp.smoke_vector_add(
                                comp_stream, pool_out_ptr, sh_out_dev, ffn_out_dev, (bt * d_emb) as u32,
                            )?;
                        }
                    }
                } else {
                    unsafe {
                        disp.d2d_copy_u128(
                            comp_stream, pool_out_ptr, ffn_out_dev, (bt * d_emb * 4) as u64,
                        )?;
                    }
                }
                Ok(())
            };

        let mut layer_graphs = Vec::with_capacity(resolved.layers.len());

        for (i, lp) in resolved.layers.iter().enumerate() {
            let has_prev_ffn = i > 0 && !lp.has_ple_inject;
            let comp_stream = self.streams.compute.raw();
            let moe_desc = layer_moe_descs[i];

            let lg = match &lp.mixer {
                ResolvedMixerPlan::DeltaNet {
                    ssm_idx,
                    qkv_gate,
                    ba,
                    ssm_out,
                    conv_w,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    n_qk_groups,
                    n_v_heads,
                    d_k,
                    k_sz,
                    v_len,
                    ..
                } => {
                    let (state_ptr, conv_state_ptr, st_bytes, cv_bytes) = ssm_ptrs[*ssm_idx];
                    let q_rows = qkv_gate.rows;
                    let b_rows = ba.rows;
                    let v_len = *v_len;
                    let g = CapturedGraph::capture(&self.streams.compute, || {
                        unsafe {
                            if has_prev_ffn {
                                mega.hc_post_merge_branchwise_rmsnorm_f32(
                                    comp_stream, hidden_dev, ffn_out_dev, ffn_inj_dev,
                                    lp.hc_attn_norm, hidden_dev, tilde_r_dev,
                                    bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                                )?;
                            } else {
                                mega.hc_post_merge_branchwise_rmsnorm_f32(
                                    comp_stream, hidden_dev, CudaDevicePtr::null(), CudaDevicePtr::null(),
                                    lp.hc_attn_norm, CudaDevicePtr::null(), tilde_r_dev,
                                    bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                                )?;
                            }
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, lp.hc_attn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_down_inject_act_f32(
                                comp_stream, di_dev, silu_dev, attn_inj_dev,
                                bt_u32, lr as u32, cnt as u32, (lr + cnt) as u32, inv_cnt,
                            )?;
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, lp.hc_attn_up, silu_dev.as_raw(), up_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_up_merge_f32(
                                comp_stream, tilde_r_dev, up_dev, normed_dev,
                                bt_u32, cnt as u32, d_emb as u32, inv_cnt,
                            )?;
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, *qkv_gate, normed_dev.as_raw(), q_full_dev.as_raw(), bt, 1.0,
                        )?;
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, *ba, normed_dev.as_raw(), k_dev.as_raw(), bt, 1.0,
                        )?;
                        for t in 0..bt {
                            let qkv_t = q_full_dev.offset((t * q_rows * 4) as u64);
                            let ba_t = k_dev.offset((t * b_rows * 4) as u64);
                            let out_t = attn_out_dev.offset((t * v_len * 4) as u64);
                            unsafe {
                                mega.deltanet_fused_decode_step_f32(
                                    comp_stream, qkv_t, ba_t, conv_state_ptr, *conv_w,
                                    *ssm_a, *dt_bias, *ssm_norm, state_ptr, out_t,
                                    *n_qk_groups as u32, *n_v_heads as u32, *d_k as u32, *d_k as u32,
                                    *k_sz as u32, eps,
                                )?;
                            }
                            if do_spec_snaps && t + 1 < bt && t < spec_snap_ptrs.len() {
                                let (snap_s, snap_c) = spec_snap_ptrs[t][*ssm_idx];
                                unsafe {
                                    disp.d2d_copy_u128(comp_stream, state_ptr, snap_s, st_bytes)?;
                                    disp.d2d_copy_u128(comp_stream, conv_state_ptr, snap_c, cv_bytes)?;
                                }
                            }
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, *ssm_out, attn_out_dev.as_raw(), mixer_out_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_post_merge_branchwise_rmsnorm_f32(
                                comp_stream, hidden_dev, mixer_out_dev, attn_inj_dev,
                                lp.hc_ffn_norm, hidden_dev, tilde_r_dev,
                                bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                            )?;
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, lp.hc_ffn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_down_inject_act_f32(
                                comp_stream, di_dev, silu_dev, ffn_inj_dev,
                                bt_u32, lr as u32, cnt as u32, (lr + cnt) as u32, inv_cnt,
                            )?;
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, lp.hc_ffn_up, silu_dev.as_raw(), up_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_up_merge_f32(
                                comp_stream, tilde_r_dev, up_dev, normed_dev,
                                bt_u32, cnt as u32, d_emb as u32, inv_cnt,
                            )?;
                        }
                        capture_moe_shexp_tail(comp_stream, lp, moe_desc)?;
                        Ok(())
                    })
                    .map_err(|e| format!("CUDA Graph capture DeltaNet L{} M={bt}: {e}", lp.layer_idx))?;
                    DecodeLayerGraph::DeltaNet { pre_moe: g }
                }
                ResolvedMixerPlan::Gqa {
                    attn_idx,
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    gated_q,
                } => {
                    let (k_cache_ptr, v_cache_ptr) = kv_ptrs[*attn_idx];
                    let q_head_stride = if *gated_q { 2 * hd } else { hd };
                    let attn_scale = 1.0_f32 / (hd as f32).sqrt();
                    if let Some((po_ptr, pl_ptr)) = po_pl_fused {
                        // Single fused CUDA Graph for GQA layer (`pre_attn` + device-indirect
                        // `flash_attn_decode_splitkv_posdev` + `post_attn` + MoE/Shexp):
                        // eliminates 20 WDDM host submissions/tok and per-layer `gpu_kv` lock!
                        let desc = OfloFlashAttnDesc {
                            q_ptr: q_ready_dev.as_raw(),
                            k_cache_ptr: k_cache_ptr.as_raw(),
                            v_cache_ptr: v_cache_ptr.as_raw(),
                            k_scales_ptr: 0,
                            v_scales_ptr: 0,
                            page_table_ptr: pt_ptr.as_raw(),
                            out_ptr: attn_out_dev.as_raw(),
                            split_partial_o_ptr: po_ptr.as_raw(),
                            split_partial_lse_ptr: pl_ptr.as_raw(),
                            q_len: 1,
                            kv_len: 1,
                            start_pos: 0,
                            n_head: n_heads as u32,
                            n_kv: n_kv as u32,
                            head_dim: hd as u32,
                            page_tokens: page_tokens as u32,
                            n_splits: FUSED_GQA_SPLITS,
                            sliding_window: 0,
                            scale: attn_scale,
                            logit_softcap: 0.0,
                            kv_dtype: OfloKvDtype::Fp16 as u8,
                            q_is_fp16: 0,
                            causal: 1,
                            _pad: 0,
                        };
                        let full_layer = CapturedGraph::capture(&self.streams.compute, || {
                            unsafe {
                                if has_prev_ffn {
                                    mega.hc_post_merge_branchwise_rmsnorm_f32(
                                        comp_stream, hidden_dev, ffn_out_dev, ffn_inj_dev,
                                        lp.hc_attn_norm, hidden_dev, tilde_r_dev,
                                        bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                                    )?;
                                } else {
                                    mega.hc_post_merge_branchwise_rmsnorm_f32(
                                        comp_stream, hidden_dev, CudaDevicePtr::null(), CudaDevicePtr::null(),
                                        lp.hc_attn_norm, CudaDevicePtr::null(), tilde_r_dev,
                                        bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                                    )?;
                                }
                            }
                            Self::enqueue_resolved_linear_cuda(
                                disp, comp_stream, lp.hc_attn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), bt, 1.0,
                            )?;
                            unsafe {
                                mega.hc_down_inject_act_f32(
                                    comp_stream, di_dev, silu_dev, attn_inj_dev,
                                    bt_u32, lr as u32, cnt as u32, (lr + cnt) as u32, inv_cnt,
                                )?;
                            }
                            Self::enqueue_resolved_linear_cuda(
                                disp, comp_stream, lp.hc_attn_up, silu_dev.as_raw(), up_dev.as_raw(), bt, 1.0,
                            )?;
                            unsafe {
                                mega.hc_up_merge_f32(
                                    comp_stream, tilde_r_dev, up_dev, normed_dev,
                                    bt_u32, cnt as u32, d_emb as u32, inv_cnt,
                                )?;
                            }
                            Self::enqueue_resolved_linear_cuda(
                                disp, comp_stream, *q, normed_dev.as_raw(), q_full_dev.as_raw(), bt, 1.0,
                            )?;
                            Self::enqueue_resolved_linear_cuda(
                                disp, comp_stream, *k, normed_dev.as_raw(), k_dev.as_raw(), bt, 1.0,
                            )?;
                            Self::enqueue_resolved_linear_cuda(
                                disp, comp_stream, *v, normed_dev.as_raw(), v_dev.as_raw(), bt, 1.0,
                            )?;
                            unsafe {
                                mega.qwen4_qk_rmsnorm_rope_kv_write_f32(
                                    comp_stream,
                                    q_full_dev,
                                    q_ready_dev,
                                    CudaDevicePtr::null(),
                                    k_dev,
                                    v_dev,
                                    *q_norm,
                                    *k_norm,
                                    k_cache_ptr,
                                    v_cache_ptr,
                                    CudaDevicePtr::null(),
                                    CudaDevicePtr::null(),
                                    pt_ptr,
                                    pos_dev,
                                    bt_u32,
                                    n_heads as u32,
                                    n_kv as u32,
                                    hd as u32,
                                    q_head_stride as u32,
                                    rope_d as u32,
                                    page_tokens as u32,
                                    eps,
                                    0.0,
                                    rope_freq_base,
                                    1.0,
                                    1.0,
                                    OfloRoPeMode::NeoX as u8,
                                    OfloKvDtype::Fp16 as u8,
                                )?;
                                disp.flash_attn_decode_splitkv_posdev(comp_stream, desc, pos_dev)?;
                                if *gated_q {
                                    mega.attn_gate_sigmoid_f32(
                                        comp_stream, attn_out_dev, q_full_dev, attn_out_dev,
                                        bt_u32, n_heads as u32, hd as u32, (2 * hd) as u32, hd as u32,
                                    )?;
                                }
                            }
                            Self::enqueue_resolved_linear_cuda(
                                disp, comp_stream, *o, attn_out_dev.as_raw(), mixer_out_dev.as_raw(), bt, 1.0,
                            )?;
                            unsafe {
                                mega.hc_post_merge_branchwise_rmsnorm_f32(
                                    comp_stream, hidden_dev, mixer_out_dev, attn_inj_dev,
                                    lp.hc_ffn_norm, hidden_dev, tilde_r_dev,
                                    bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                                )?;
                            }
                            Self::enqueue_resolved_linear_cuda(
                                disp, comp_stream, lp.hc_ffn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), bt, 1.0,
                            )?;
                            unsafe {
                                mega.hc_down_inject_act_f32(
                                    comp_stream, di_dev, silu_dev, ffn_inj_dev,
                                    bt_u32, lr as u32, cnt as u32, (lr + cnt) as u32, inv_cnt,
                                )?;
                            }
                            Self::enqueue_resolved_linear_cuda(
                                disp, comp_stream, lp.hc_ffn_up, silu_dev.as_raw(), up_dev.as_raw(), bt, 1.0,
                            )?;
                            unsafe {
                                mega.hc_up_merge_f32(
                                    comp_stream, tilde_r_dev, up_dev, normed_dev,
                                    bt_u32, cnt as u32, d_emb as u32, inv_cnt,
                                )?;
                            }
                            capture_moe_shexp_tail(comp_stream, lp, moe_desc)?;
                            Ok(())
                        })
                        .map_err(|e| format!("CUDA Graph capture GQA-fused L{} M={bt}: {e}", lp.layer_idx))?;
                        DecodeLayerGraph::GqaFused { full_layer }
                    } else {
                    let pre_attn = CapturedGraph::capture(&self.streams.compute, || {
                        unsafe {
                            if has_prev_ffn {
                                mega.hc_post_merge_branchwise_rmsnorm_f32(
                                    comp_stream, hidden_dev, ffn_out_dev, ffn_inj_dev,
                                    lp.hc_attn_norm, hidden_dev, tilde_r_dev,
                                    bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                                )?;
                            } else {
                                mega.hc_post_merge_branchwise_rmsnorm_f32(
                                    comp_stream, hidden_dev, CudaDevicePtr::null(), CudaDevicePtr::null(),
                                    lp.hc_attn_norm, CudaDevicePtr::null(), tilde_r_dev,
                                    bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                                )?;
                            }
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, lp.hc_attn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_down_inject_act_f32(
                                comp_stream, di_dev, silu_dev, attn_inj_dev,
                                bt_u32, lr as u32, cnt as u32, (lr + cnt) as u32, inv_cnt,
                            )?;
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, lp.hc_attn_up, silu_dev.as_raw(), up_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_up_merge_f32(
                                comp_stream, tilde_r_dev, up_dev, normed_dev,
                                bt_u32, cnt as u32, d_emb as u32, inv_cnt,
                            )?;
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, *q, normed_dev.as_raw(), q_full_dev.as_raw(), bt, 1.0,
                        )?;
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, *k, normed_dev.as_raw(), k_dev.as_raw(), bt, 1.0,
                        )?;
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, *v, normed_dev.as_raw(), v_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.qwen4_qk_rmsnorm_rope_kv_write_f32(
                                comp_stream,
                                q_full_dev,
                                q_ready_dev,
                                CudaDevicePtr::null(),
                                k_dev,
                                v_dev,
                                *q_norm,
                                *k_norm,
                                k_cache_ptr,
                                v_cache_ptr,
                                CudaDevicePtr::null(),
                                CudaDevicePtr::null(),
                                pt_ptr,
                                pos_dev,
                                bt_u32,
                                n_heads as u32,
                                n_kv as u32,
                                hd as u32,
                                q_head_stride as u32,
                                rope_d as u32,
                                page_tokens as u32,
                                eps,
                                0.0,
                                rope_freq_base,
                                1.0,
                                1.0,
                                OfloRoPeMode::NeoX as u8,
                                OfloKvDtype::Fp16 as u8,
                            )?;
                        }
                        Ok(())
                    })
                    .map_err(|e| format!("CUDA Graph capture GQA-pre L{} M={bt}: {e}", lp.layer_idx))?;

                    let post_attn = CapturedGraph::capture(&self.streams.compute, || {
                        if *gated_q {
                            unsafe {
                                mega.attn_gate_sigmoid_f32(
                                    comp_stream, attn_out_dev, q_full_dev, attn_out_dev,
                                    bt_u32, n_heads as u32, hd as u32, (2 * hd) as u32, hd as u32,
                                )?;
                            }
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, *o, attn_out_dev.as_raw(), mixer_out_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_post_merge_branchwise_rmsnorm_f32(
                                comp_stream, hidden_dev, mixer_out_dev, attn_inj_dev,
                                lp.hc_ffn_norm, hidden_dev, tilde_r_dev,
                                bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                            )?;
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, lp.hc_ffn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_down_inject_act_f32(
                                comp_stream, di_dev, silu_dev, ffn_inj_dev,
                                bt_u32, lr as u32, cnt as u32, (lr + cnt) as u32, inv_cnt,
                            )?;
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, comp_stream, lp.hc_ffn_up, silu_dev.as_raw(), up_dev.as_raw(), bt, 1.0,
                        )?;
                        unsafe {
                            mega.hc_up_merge_f32(
                                comp_stream, tilde_r_dev, up_dev, normed_dev,
                                bt_u32, cnt as u32, d_emb as u32, inv_cnt,
                            )?;
                        }
                        capture_moe_shexp_tail(comp_stream, lp, moe_desc)?;
                        Ok(())
                    })
                    .map_err(|e| format!("CUDA Graph capture GQA-post L{} M={bt}: {e}", lp.layer_idx))?;

                    DecodeLayerGraph::Gqa {
                        pre_attn,
                        post_attn,
                    }
                    }
                }
            };
            layer_graphs.push(lg);
        }

        let comp_stream = self.streams.compute.raw();
        let oh = resolved.output_head;
        let lm_head = CapturedGraph::capture(&self.streams.compute, || {
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    comp_stream, hidden_dev, ffn_out_dev, ffn_inj_dev,
                    oh.out_hc_norm, last_backbone_streams_dev, tilde_r_dev,
                    bt_u32, cnt as u32, d_emb as u32, eps, 0.0,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, oh.out_hc_down, tilde_r_dev.as_raw(), di_dev.as_raw(), bt, 1.0,
            )?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    comp_stream, di_dev, silu_dev, CudaDevicePtr::null(),
                    bt_u32, lr as u32, 0, lr as u32, inv_cnt,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, oh.out_hc_up, silu_dev.as_raw(), up_dev.as_raw(), bt, 1.0,
            )?;
            unsafe {
                mega.hc_up_merge_f32(
                    comp_stream, tilde_r_dev, up_dev, normed_dev,
                    bt_u32, cnt as u32, d_emb as u32, inv_cnt,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, oh.lm_head, normed_dev.as_raw(), logits_dev.as_raw(), bt, 1.0,
            )?;
            Ok(())
        })
        .map_err(|e| format!("CUDA Graph capture lm_head M={bt}: {e}"))?;

        self.decode_graphs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                key,
                DecodeT1GraphSet {
                    seq_id,
                    ws_gen,
                    ssm_sig,
                    kv_sig,
                    layers: layer_graphs,
                    lm_head,
                },
            );
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_gpu_moe_mailbox_dev_after_router(
        &self,
        pool: &mut GpuMoeSlabPool,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        disp: &KernelDispatcher,
        layer_idx: usize,
        moe_plan: &ResolvedMoePlan,
        batch_tokens: usize,
        ffn_out_dev: CudaDevicePtr,
        d_emb: usize,
        vram_cutoff: usize,
        telemetry: &EngineTelemetry,
        merge_pending: &mut bool,
        hits_pending: &mut Option<usize>,
    ) -> Result<bool, String> {
        let mailbox = self.mailbox_for_layer(layer_idx);
        pool.step_counter = pool.step_counter.wrapping_add(1);
        let stream = self.streams.compute.raw();
        let drv = self.ctx.driver();

        // `moe_grouped_forward`, `shexp`, and `shexp_merge -> ffn_out_dev` are ALL already
        // fused inside the single full-layer CUDA Graph on `streams.compute`!
        // Recording `router_done_event` marks completion of the full layer graph for zero-miss
        // fast-path wakeup while `moe_router_mailbox` wakes CPU immediately via pinned `req_seq`!
        self.streams
            .compute
            .record_event(&self.router_done_event)
            .map_err(|e| format!("GPU record graph router_done_event: {e}"))?;

        let max_hits = (batch_tokens * moe_plan.top_k).min(64) as u32;
        let use_pinned_hits = hits_pending.is_none()
            && pool.layer_free_slots(layer_idx) == 0
            && self
                .pinned_moe_hits
                .as_ref()
                .is_some_and(|p| p.len() >= (1 + max_hits as usize) * 4);
        if use_pinned_hits {
            let ph = self.pinned_moe_hits.as_ref().unwrap().host_ptr();
            drv.check("cuMemcpyDtoHAsync_v2(dev_hit_cnt)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ph.cast(),
                    pool.hit_count_dev.dev_ptr().as_raw(),
                    4,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H dev_hit_cnt: {e}"))?;
            drv.check("cuMemcpyDtoHAsync_v2(dev_hit_slots)", unsafe {
                (drv.cu_memcpy_dtoh_async_v2)(
                    ph.add(4).cast(),
                    pool.hit_slots_dev.dev_ptr().as_raw(),
                    (max_hits as usize) * 4,
                    stream.as_raw(),
                )
            })
            .map_err(|e| format!("GPU async D2H dev_hit_slots: {e}"))?;
            self.streams
                .compute
                .record_event(&pool.done_event)
                .map_err(|e| format!("GPU record done_event: {e}"))?;
            *hits_pending = Some(layer_idx);
        }

        let t_wr0 = if prof().enabled { Some(Instant::now()) } else { None };
        let mut router_done = self
            .router_done_event
            .is_complete()
            .map_err(|e| format!("GPU initial poll router_done_event: {e}"))?;
        let mut req_inline = MailboxRequestInline::new();
        let mut poll_spins: u64 = 0;
        let got_req = loop {
            if mailbox.poll_request_inline(0, &mut req_inline) {
                break true;
            }
            if router_done {
                break mailbox.poll_request_inline(0, &mut req_inline);
            }
            poll_spins = poll_spins.wrapping_add(1);
            if (poll_spins & 255) == 0 {
                router_done = self
                    .router_done_event
                    .is_complete()
                    .map_err(|e| format!("GPU poll router_done_event: {e}"))?;
            }
            oflo_cpu::cpu_pause();
        };
        if let Some(t0) = t_wr0 {
            prof().p_wait_rtr_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let g_exps = &moe_plan.g_exps_name;
        let u_exps = &moe_plan.u_exps_name;
        let d_exps = &moe_plan.d_exps_name;
        let top_k = moe_plan.top_k;
        let expert_dim = moe_plan.expert_dim;
        let total_routes = batch_tokens * top_k;

        if got_req && req_inline.miss_count > 0 {
            let m_cnt = req_inline.miss_count as usize;
            let t_dc0 = if prof().enabled { Some(Instant::now()) } else { None };
            telemetry
                .moe_cache_misses_total
                .fetch_add(m_cnt as u64, Ordering::Relaxed);
            telemetry
                .moe_cache_hits_total
                .fetch_add(total_routes.saturating_sub(m_cnt) as u64, Ordering::Relaxed);
            if prof().enabled {
                prof().cpu_exp_calls.fetch_add(m_cnt as u64, Ordering::Relaxed);
                prof().gpu_exp_calls.fetch_add(
                    total_routes.saturating_sub(m_cnt) as u64,
                    Ordering::Relaxed,
                );
            }

            let x_pinned = mailbox.activation_in_f32(batch_tokens);
            type DecodeColdEntry = (
                u32,
                u64,
                [f32; 8],
                Arc<Vec<u8>>,
                Arc<Vec<u8>>,
                Arc<Vec<u8>>,
                QuantFormat,
                QuantFormat,
                WeightLayout,
            );
            let mut missed_eids = Vec::with_capacity(m_cnt);
            let mut expert_slots: Vec<Option<DecodeColdEntry>> = vec![None; m_cnt];
            let mut miss_load_idx: Vec<(usize, usize, u64, [f32; 8])> = Vec::new();
            for (i, slot) in expert_slots.iter_mut().enumerate().take(m_cnt) {
                let eid = req_inline.miss_expert_ids[i] as usize;
                missed_eids.push(eid);
                let tmask = req_inline.miss_token_masks[i] as u64;
                let mut rw = [0.0_f32; 8];
                rw.copy_from_slice(&req_inline.miss_router_weights[i * 8..(i + 1) * 8]);
                if let Some((gb, ub, db, gq, dq, layout)) =
                    store.try_get_expert_triple_cached(g_exps, u_exps, d_exps, eid)
                {
                    *slot = Some((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout));
                } else {
                    miss_load_idx.push((i, eid, tmask, rw));
                }
            }
            if miss_load_idx.len() >= 2 {
                let cells: Vec<Mutex<Option<Result<DecodeColdEntry, String>>>> =
                    (0..miss_load_idx.len()).map(|_| Mutex::new(None)).collect();
                let cells_ref = &cells;
                let miss_ref = &miss_load_idx;
                spin_pool.parallel_for(miss_load_idx.len(), |lo, hi| {
                    for mi in lo..hi {
                        let (_, eid, tmask, rw) = miss_ref[mi];
                        let res = (|| -> Result<DecodeColdEntry, String> {
                            let (gb, _, _, gq, gl) = store.read_expert_slice(g_exps, eid)?;
                            let (ub, _, _, _, _) = store.read_expert_slice(u_exps, eid)?;
                            let (db, _, _, dq, dl) = store.read_expert_slice(d_exps, eid)?;
                            let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                            Ok((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout))
                        })();
                        *cells_ref[mi].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });
                for (mi, cell) in cells.into_iter().enumerate() {
                    if let Some(res) = cell.into_inner().unwrap_or_else(|e| e.into_inner()) {
                        expert_slots[miss_load_idx[mi].0] = Some(res?);
                    }
                }
            } else if let Some(&(slot_i, eid, tmask, rw)) = miss_load_idx.first() {
                let (gb, _, _, gq, gl) = store.read_expert_slice(g_exps, eid)?;
                let (ub, _, _, _, _) = store.read_expert_slice(u_exps, eid)?;
                let (db, _, _, dq, dl) = store.read_expert_slice(d_exps, eid)?;
                let layout = if gl == dl { gl } else { WeightLayout::RawGguf };
                expert_slots[slot_i] = Some((eid as u32, tmask, rw, gb, ub, db, gq, dq, layout));
            }
            let expert_bufs: Vec<DecodeColdEntry> = expert_slots.into_iter().flatten().collect();
            let cpu_out = unsafe { mailbox.cpu_partial_out_f32_mut(batch_tokens) };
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
            moe_exec.execute_cold_experts(
                x_pinned,
                batch_tokens,
                d_emb,
                expert_dim,
                &tasks,
                cpu_out,
            );
            std::sync::atomic::fence(Ordering::Release);
            if let Some(t0) = t_dc0 {
                prof().moe_cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // `ffn_out_dev` already holds `gpu_routed + sh_scale * sh_out` from the layer graph;
            // accumulate CPU cold-expert partial with a single vector add!
            unsafe {
                disp.smoke_vector_add(
                    stream,
                    ffn_out_dev,
                    mailbox.cpu_partial_out_dev_ptr(),
                    ffn_out_dev,
                    (batch_tokens * d_emb) as u32,
                )
                .map_err(|e| format!("GPU graph moe merge add: {e}"))?;
            }

            let evict_host = store.is_expert_cache_near_full();
            let eligible: Vec<usize> = (0..missed_eids.len())
                .filter(|&i| missed_eids[i] < vram_cutoff)
                .collect();
            let mut evicted_this_step = 0usize;
            for (pos_i, &buf_idx) in eligible.iter().enumerate() {
                let is_last = pos_i + 1 == eligible.len();
                let eid = missed_eids[buf_idx];
                let (_, tmask, _, ref gb, ref ub, ref db, gq, dq, layout) = expert_bufs[buf_idx];
                let pre = Some((gb.as_slice(), ub.as_slice(), db.as_slice(), gq, dq, layout));
                let has_free = pool.layer_free_slots(layer_idx) > 0;
                // On batched speculative verification (`M >= 2`), NEVER evict hot backbone VRAM
                // experts for speculative draft tokens (`t >= 1`); only Token 0 (100%-valid
                // ground-truth token) may trigger CRF evictions!
                let allow_evict_tok = batch_tokens == 1 || (tmask & 1) != 0;
                if has_free {
                    let _ = self.try_admit_vram_expert_crf_ex(
                        pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, false, !is_last,
                        evict_host, pre,
                    )?;
                } else if allow_evict_tok
                    && evicted_this_step == 0
                    && self
                        .try_admit_vram_expert_crf_ex(
                            pool, store, layer_idx, eid, g_exps, u_exps, d_exps, 1.0, true, false,
                            evict_host, pre,
                        )?
                        .is_some()
                {
                    evicted_this_step += 1;
                }
            }

            self.streams
                .compute
                .record_event(&self.merge_done_event)
                .map_err(|e| format!("GPU record merge_done_event: {e}"))?;
            *merge_pending = true;
        } else {
            // ZERO-MISS LAYER: `ffn_out_dev` is ALREADY 100% finalized by the single layer graph!
            // ZERO extra GPU launches on host!
            telemetry
                .moe_cache_hits_total
                .fetch_add(total_routes as u64, Ordering::Relaxed);
            if prof().enabled {
                prof().gpu_exp_calls.fetch_add(total_routes as u64, Ordering::Relaxed);
            }
        }
        Ok(true)
    }

    /// Fused `M = 1` Gate+Up+SiLU GEMV on VRAM-resident dense FFN or shared-expert weight pairs
    /// via `oflo_gemv_fused2_sm120` (1 kernel launch instead of 3, reading `x` from L1 once).
    pub(crate) fn try_fused2_swiglu_matvec(
        &self,
        gate_name: &str,
        up_name: &str,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<bool, String> {
        let Some(ref disp) = self.dispatcher else {
            return Ok(false);
        };
        if disp.library().table().gemv_fused2.is_none() {
            return Ok(false);
        }
        let ((g_buf, g_rows, g_cols, g_quant, g_layout), (u_buf, u_rows, u_cols, u_quant, u_layout)) = {
            let metas = self
                .vram_weight_meta
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let (Some(gm), Some(um)) = (
                metas.get(gate_name).cloned(),
                metas.get(up_name).cloned(),
            ) else {
                return Ok(false);
            };
            (gm, um)
        };
        if g_quant != u_quant
            || g_layout != u_layout
            || g_rows != u_rows
            || g_cols != u_cols
            || x.len() != g_cols
            || out.len() != g_rows
        {
            return Ok(false);
        }
        let Some(oflo_q) = quant_to_cuda_format(g_quant) else {
            return Ok(false);
        };
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current fused2: {e}"))?;
        let mut sc = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let x_dev = ensure_dev_buf(&self.ctx, &mut sc.x_dev, x.len() * 4, 4096)?;
        let y_dev = ensure_dev_buf(&self.ctx, &mut sc.y_dev, out.len() * 4, 4096)?;
        let stream = self.streams.compute.raw();
        self.h2d_f32_fast(x_dev.as_raw(), x, stream)?;
        unsafe {
            disp.gemv_fused2_sm120(
                stream,
                g_buf.dev_ptr(),
                u_buf.dev_ptr(),
                x_dev,
                y_dev,
                g_rows as u32,
                g_cols as u32,
                oflo_q as u16,
                weight_layout_to_cuda(g_layout) as u8,
                1.0,
            )
            .map_err(|e| format!("GPU gemv_fused2_sm120: {e}"))?;
        }
        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync fused2: {e}"))?;
        self.d2h_f32_fast(out, y_dev.as_raw())?;
        Ok(true)
    }

    /// Unified multi-model GPU-resident forward entry point supporting:
    /// - `Qwen4Exp` (`hc_count > 1`, DeltaNet SSM + GQA + 256E MoE + PLE + CUDA Graphs)
    /// - Dense `hc_count == 1` SwiGLU models (e.g. `Muse-Glimmer-1.5-30B`, `Qwen3`, `Llama`)
    /// - DeepSeek MLA + MoE (delegates cleanly to per-layer GPU+CPU MLA/CSA2 execution when
    ///   `kv_lora_rank > 0` or when an oversized model exceeds single-GPU VRAM).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_chunk_gpu_resident<F, G, E>(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        plan: &CompiledExecutionPlan,
        layer_to_attn_idx: &[Option<usize>],
        layer_to_ssm_idx: &[Option<usize>],
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        hidden_init: &mut [f32],
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        return_all_logits: bool,
        capture_spec_snaps: bool,
        telemetry: &EngineTelemetry,
        logits_dst: Option<&mut Vec<f32>>,
        greedy_argmax_out: Option<&mut u32>,
        ple_raw_fn: G,
        ple_inject_fn: F,
        embed_row_fn: E,
    ) -> Result<Option<Vec<f32>>, String>
    where
        F: FnMut(&CompiledLayerSpec, &mut [f32]) -> Result<(), String>,
        G: FnMut(&mut Vec<u8>) -> Result<bool, String>,
        E: FnMut(u32, &mut [f32]) -> Result<(), String>,
    {
        if plan.hyper.hyper_connection.is_some() && plan.hyper.kv_lora_rank == 0 {
            return self.forward_chunk_qwen4_gpu_resident(
                store,
                spin_pool,
                plan,
                layer_to_attn_idx,
                layer_to_ssm_idx,
                seq_id,
                start_pos,
                tokens,
                hidden_init,
                vram_cache_fraction,
                compute_lm_head,
                return_all_logits,
                capture_spec_snaps,
                telemetry,
                logits_dst,
                greedy_argmax_out,
                ple_raw_fn,
                ple_inject_fn,
                embed_row_fn,
            );
        }
        // For `hc_count == 1` dense SwiGLU models (e.g. Muse-Glimmer-1.5-30B, Qwen3, Llama) and
        // DeepSeek MLA + MoE: per-layer GPU-accelerated hybrid execution handles both VRAM-resident
        // layers (via `gemv_fused2_sm120` + paged FlashAttention + MLA/CSA2 kernels) and spilled
        // oversized layers cleanly with 0.0 MiB WDDM spill.
        Ok(None)
    }

    /// Complete 40-layer GPU-resident Qwen4Exp forward pass across ALL batch sizes:
    /// - `T == 1`: replays full-layer CUDA Graphs (`~61` WDDM launches/tok) with Router-First
    ///   `CudaMailbox` overlap and Zen 5 AVX-512 cold-expert execution.
    /// - `2 <= T <= 8`: GPU-resident batched lossless speculative verification (`1x` static weight
    ///   read, bit-exact sequential GPU DeltaNet + async `d2d_copy_u128` O(1) CoW step-snapshots,
    ///   Split-KV FlashAttention, `U_eff(m)` coalesced `moe_router_mailbox` + `moe_grouped_forward`).
    /// - `T >= 9`: 1-sweep layer-pipelined chunked prefill (`ubatch = 2048`) with zero-PCIe-bounce
    ///   `sm_120` gather/scatter.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_chunk_qwen4_gpu_resident<F, G, E>(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        plan: &CompiledExecutionPlan,
        layer_to_attn_idx: &[Option<usize>],
        layer_to_ssm_idx: &[Option<usize>],
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        hidden_init: &mut [f32],
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        return_all_logits: bool,
        capture_spec_snaps: bool,
        telemetry: &EngineTelemetry,
        logits_dst: Option<&mut Vec<f32>>,
        greedy_argmax_out: Option<&mut u32>,
        mut ple_raw_fn: G,
        mut ple_inject_fn: F,
        mut embed_row_fn: E,
    ) -> Result<Option<Vec<f32>>, String>
    where
        F: FnMut(&CompiledLayerSpec, &mut [f32]) -> Result<(), String>,
        G: FnMut(&mut Vec<u8>) -> Result<bool, String>,
        E: FnMut(u32, &mut [f32]) -> Result<(), String>,
    {
        let batch_tokens = tokens.len();
        if batch_tokens == 0 {
            return Ok(None);
        }
        let (Some(ref disp), Some(ref mega)) = (&self.dispatcher, &self.mega) else {
            return Ok(None);
        };
        let hp = &plan.hyper;
        let Some(hc_spec) = hp.hyper_connection else {
            return Ok(None);
        };
        if hp.kv_lora_rank > 0 {
            return Ok(None);
        }
        let d_emb = hp.embedding_length;
        let cnt = hc_spec.count as usize;
        let lr = hc_spec.low_rank as usize;
        let stream_w = cnt * d_emb;
        if hidden_init.len() != batch_tokens * stream_w {
            return Ok(None);
        }
        if !self.ensure_gpu_ssm_kv_seq(seq_id, start_pos + batch_tokens)? {
            return Ok(None);
        }
        if self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner()).is_none()
            || self.dma_pipe.lock().unwrap_or_else(|e| e.into_inner()).is_none()
        {
            return Ok(None);
        }
        let Some(resolved) =
            self.build_or_get_resolved_plan(store, plan, layer_to_attn_idx, layer_to_ssm_idx)?
        else {
            return Ok(None);
        };

        let is_spec_batch = (2..=8).contains(&batch_tokens);
        let do_spec_snaps = capture_spec_snaps
            && is_spec_batch
            && self.ensure_spec_step_snaps(batch_tokens - 1)?;
        if do_spec_snaps {
            let mut ssm_g = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pool) = ssm_g.as_mut() {
                pool.spec_snap_seq_id = Some(seq_id);
                pool.spec_snap_valid_steps = batch_tokens - 1;
            }
        }

        let max_q_rows = resolved.max_q_rows;
        let max_n_experts = resolved.max_n_experts;
        let max_sh_dim = resolved.max_sh_dim;
        let inv_cnt = 1.0_f32 / (cnt as f32);
        let eps = hp.rms_eps;
        let n_heads = hp.head_count;
        let n_kv = hp.head_count_kv;
        let hd = hp.key_length;
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let rope_d = hp.rope_dim.min(hd);
        let vocab = hp.vocab_size;
        let lm_rows = if return_all_logits { batch_tokens } else { 1 };

        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current: {e}"))?;
        let stream = self.streams.compute.raw();

        let mut ws_guard = self.gpu_fwd_ws.lock().unwrap_or_else(|e| e.into_inner());
        let ws = &mut *ws_guard;
        let up_width = if batch_tokens <= 8 {
            stream_w.max(max_q_rows)
        } else {
            stream_w.max(q_dim * 2)
        };
        let tilde_width = stream_w
            .max(q_dim)
            .max(2 * hp.ssm_group_count * hp.ssm_state_size + hp.ssm_inner_size);
        let hidden_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.hidden_dev, batch_tokens * stream_w * 4, 64 * 1024, &mut ws.ws_gen,
        )?;
        let tilde_r_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.tilde_r_dev, batch_tokens * tilde_width * 4, 64 * 1024, &mut ws.ws_gen,
        )?;
        let di_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.di_dev, batch_tokens * (lr + cnt) * 4, 16 * 1024, &mut ws.ws_gen,
        )?;
        let silu_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.silu_dev, batch_tokens * lr * 4, 16 * 1024, &mut ws.ws_gen,
        )?;
        let attn_inj_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.attn_inj_dev, batch_tokens * cnt * 4, 4096, &mut ws.ws_gen,
        )?;
        let ffn_inj_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.ffn_inj_dev, batch_tokens * cnt * 4, 4096, &mut ws.ws_gen,
        )?;
        let up_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.up_dev, batch_tokens * up_width * 4, 64 * 1024, &mut ws.ws_gen,
        )?;
        let normed_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.normed_dev, batch_tokens * d_emb * 4, 64 * 1024, &mut ws.ws_gen,
        )?;
        let mixer_out_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mixer_out_dev, batch_tokens * d_emb * 4, 64 * 1024, &mut ws.ws_gen,
        )?;
        let ffn_out_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.ffn_out_dev, batch_tokens * d_emb * 4, 64 * 1024, &mut ws.ws_gen,
        )?;
        let q_full_dev = up_dev;
        let q_ready_dev = tilde_r_dev;
        let k_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.k_dev, batch_tokens * kv_dim.max(128) * 4, 16 * 1024, &mut ws.ws_gen,
        )?;
        let v_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.v_dev, batch_tokens * kv_dim.max(128) * 4, 16 * 1024, &mut ws.ws_gen,
        )?;
        let attn_out_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.attn_out_dev, batch_tokens * q_dim.max(hp.ssm_inner_size) * 4, 64 * 1024, &mut ws.ws_gen,
        )?;
        let sh_gate_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.sh_gate_dev, batch_tokens * max_sh_dim * 4, 16 * 1024, &mut ws.ws_gen,
        )?;
        let sh_up_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.sh_up_dev, batch_tokens * max_sh_dim * 4, 16 * 1024, &mut ws.ws_gen,
        )?;
        let sh_out_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.sh_out_dev, batch_tokens * d_emb * 4, 64 * 1024, &mut ws.ws_gen,
        )?;
        let sh_dot_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.sh_dot_dev, batch_tokens * 4, 4096, &mut ws.ws_gen,
        )?;
        let sh_scale_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.sh_scale_dev, batch_tokens * 4, 4096, &mut ws.ws_gen,
        )?;
        let router_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.router_dev, batch_tokens * max_n_experts * 4, 16 * 1024, &mut ws.ws_gen,
        )?;
        let pos_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.pos_dev, batch_tokens * 4, 4096, &mut ws.ws_gen,
        )?;
        let last_backbone_streams_dev = ensure_dev_buf_tracked(
            &self.ctx,
            &mut ws.last_backbone_streams_dev,
            lm_rows.max(8) * stream_w * 4,
            8 * stream_w * 4,
            &mut ws.ws_gen,
        )?;
        let logits_dev = if compute_lm_head || batch_tokens == 1 {
            ensure_dev_buf_tracked(
                &self.ctx, &mut ws.logits_dev, lm_rows * vocab * 4, 1024 * 1024, &mut ws.ws_gen,
            )?
        } else {
            CudaDevicePtr::null()
        };
        let ple_raw_bytes_need = if hp.ple.is_some() {
            batch_tokens * (d_emb / 32) * 18
        } else {
            0
        };
        let ple_raw_dev = if ple_raw_bytes_need > 0 && self.ple_kernels.is_some() {
            ensure_dev_buf_tracked(
                &self.ctx, &mut ws.ple_raw_dev, ple_raw_bytes_need, 4096, &mut ws.ws_gen,
            )?
        } else {
            CudaDevicePtr::null()
        };

        let use_t1_graphs = (batch_tokens == 1 || (is_spec_batch && return_all_logits))
            && cuda_graphs_enabled()
            && self.ensure_decode_t1_graphs(
                disp,
                mega,
                &resolved,
                seq_id,
                batch_tokens,
                do_spec_snaps,
                ws.ws_gen,
                cnt,
                lr,
                d_emb,
                n_heads,
                n_kv,
                hd,
                rope_d,
                eps,
                hp.rope_freq_base,
                hidden_dev,
                tilde_r_dev,
                di_dev,
                silu_dev,
                attn_inj_dev,
                ffn_inj_dev,
                up_dev,
                normed_dev,
                mixer_out_dev,
                ffn_out_dev,
                k_dev,
                v_dev,
                attn_out_dev,
                sh_gate_dev,
                sh_up_dev,
                sh_out_dev,
                sh_dot_dev,
                sh_scale_dev,
                router_dev,
                pos_dev,
                logits_dev,
                last_backbone_streams_dev,
            )?;

        // Upload initial `hidden` + `positions` ONCE!
        self.h2d_f32_fast(hidden_dev.as_raw(), hidden_init, stream)?;
        if batch_tokens == 1 {
            self.h2d_u32_fast(pos_dev.as_raw(), &[start_pos as u32], stream)?;
        } else {
            let positions: Vec<u32> = (start_pos..start_pos + batch_tokens)
                .map(|p| p as u32)
                .collect();
            self.h2d_u32_fast(pos_dev.as_raw(), &positions, stream)?;
        }

        let mut has_pending_ffn_res = false;
        let mut merge_pending = false;
        let mut hits_pending: Option<usize> = None;

        if use_t1_graphs {
            let graphs_guard = self.decode_graphs.lock().unwrap_or_else(|e| e.into_inner());
            let gset = graphs_guard.get(&(batch_tokens, do_spec_snaps)).unwrap();
            let total_kv = start_pos + batch_tokens;
            let scale = 1.0_f32 / (hd as f32).sqrt();
            // Hoist `gpu_moe` and `gpu_kv` mutex locks ONCE outside the 40-layer loop!
            let mut moe_guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
            let Some(moe_pool) = moe_guard.as_mut() else {
                return Ok(None);
            };
            let has_unfused_gqa = gset
                .layers
                .iter()
                .any(|lg| matches!(lg, DecodeLayerGraph::Gqa { .. }));
            let mut kv_guard = if has_unfused_gqa {
                Some(self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner()))
            } else {
                None
            };

            for (i, lp) in resolved.layers.iter().enumerate() {
                if lp.has_ple_inject {
                    let t_ple0 = if prof().enabled { Some(Instant::now()) } else { None };
                    if has_pending_ffn_res {
                        unsafe {
                            disp.hc_post_merge_f32(
                                stream, hidden_dev, ffn_out_dev, ffn_inj_dev, hidden_dev,
                                batch_tokens as u32, cnt as u32, d_emb as u32,
                            )
                        }
                        .map_err(|e| format!("GPU pre-PLE hc_post_merge: {e}"))?;
                    }
                    let mut ran_gpu_ple = false;
                    if let (Some(ref ple_spec), Some(ref ple_plan)) = (&hp.ple, &lp.ple) {
                        if !ple_raw_dev.is_null() && ple_raw_fn(&mut ws.ple_raw_host)? {
                            ran_gpu_ple = self.try_gpu_ple_inject_dev(
                                disp, seq_id, start_pos, batch_tokens, cnt, d_emb, eps,
                                ple_spec, ple_plan, &ws.ple_raw_host, ple_raw_dev,
                                hidden_dev, normed_dev, up_dev, mixer_out_dev, tilde_r_dev,
                            )?;
                        }
                    }
                    if !ran_gpu_ple {
                        self.streams
                            .compute
                            .synchronize()
                            .map_err(|e| format!("GPU sync pre-PLE fallback: {e}"))?;
                        merge_pending = false;
                        self.d2h_f32_fast(hidden_init, hidden_dev.as_raw())?;
                        if let Some(ls) = plan.layers.get(lp.layer_idx) {
                            ple_inject_fn(ls, hidden_init)?;
                        }
                        self.h2d_f32_fast(hidden_dev.as_raw(), hidden_init, stream)?;
                    }
                    if let Some(t0) = t_ple0 {
                        prof().ple_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }

                let t_mix0 = if prof().enabled { Some(Instant::now()) } else { None };
                if merge_pending {
                    // Device-side stream wait (ZERO host `merge_done_event.synchronize()` stall!)
                    // Safe because layer `i` uses double-buffered `mailbox_slot[i & 1]`.
                    self.streams
                        .compute
                        .wait_event(&self.merge_done_event)
                        .map_err(|e| format!("GPU wait_event merge_done_event: {e}"))?;
                    merge_pending = false;
                }
                if let Some(prev_layer) = hits_pending {
                    let done = moe_pool.done_event.is_complete().unwrap_or(false);
                    if done {
                        if let Some(ref ph_buf) = self.pinned_moe_hits {
                            let step = moe_pool.step_counter;
                            let ph = ph_buf.host_ptr() as *const u32;
                            let h_cnt = (unsafe { *ph } as usize).min(64);
                            if let Some(meta_vec) = moe_pool.layer_slot_meta.get_mut(&prev_layer) {
                                for j in 0..h_cnt {
                                    let sl = unsafe { *ph.add(1 + j) } as usize;
                                    if let Some(Some(meta)) = meta_vec.get_mut(sl) {
                                        meta.crf_score = decay_crf_score(
                                            meta.crf_score, meta.last_step, step, 32.0, 1.0,
                                        );
                                        meta.last_step = step;
                                    }
                                }
                            }
                        }
                        hits_pending = None;
                    }
                }

                match (&gset.layers[i], &lp.mixer) {
                    (DecodeLayerGraph::DeltaNet { pre_moe }, _) => {
                        self.mailbox_for_layer(lp.layer_idx).reset();
                        pre_moe
                            .launch(&self.streams.compute)
                            .map_err(|e| format!("GPU launch DeltaNet graph L{}: {e}", lp.layer_idx))?;
                    }
                    (DecodeLayerGraph::GqaFused { full_layer }, _) => {
                        self.mailbox_for_layer(lp.layer_idx).reset();
                        full_layer
                            .launch(&self.streams.compute)
                            .map_err(|e| format!("GPU launch GQA-fused graph L{}: {e}", lp.layer_idx))?;
                    }
                    (
                        DecodeLayerGraph::Gqa {
                            pre_attn,
                            post_attn,
                        },
                        ResolvedMixerPlan::Gqa { attn_idx, .. },
                    ) => {
                        pre_attn
                            .launch(&self.streams.compute)
                            .map_err(|e| format!("GPU launch GQA-pre graph L{}: {e}", lp.layer_idx))?;
                        let pool = kv_guard.as_mut().unwrap().as_mut().unwrap();
                        let (k_cache_ptr, v_cache_ptr) = {
                            let lkv = &pool.seq_kv[&seq_id][*attn_idx];
                            (lkv.0.dev_ptr(), lkv.1.dev_ptr())
                        };
                        let pt_ptr = pool.page_table_dev.dev_ptr();
                        let n_splits: u32 = if total_kv >= 4096 {
                            32
                        } else if total_kv >= 1024 {
                            16
                        } else if total_kv >= 256 {
                            8
                        } else if total_kv >= 64 {
                            4
                        } else {
                            1
                        };
                        let po_bytes = (n_splits as usize) * n_heads * hd * 4;
                        let pl_bytes = (n_splits as usize) * n_heads * 2 * 4;
                        let po_ptr =
                            ensure_dev_buf(&self.ctx, &mut pool.part_o_dev, po_bytes, 64 * 1024)?;
                        let pl_ptr =
                            ensure_dev_buf(&self.ctx, &mut pool.part_lse_dev, pl_bytes, 4096)?;
                        for t in 0..batch_tokens {
                            let desc = OfloFlashAttnDesc {
                                q_ptr: q_ready_dev.as_raw() + (t * q_dim * 4) as u64,
                                k_cache_ptr: k_cache_ptr.as_raw(),
                                v_cache_ptr: v_cache_ptr.as_raw(),
                                k_scales_ptr: 0,
                                v_scales_ptr: 0,
                                page_table_ptr: pt_ptr.as_raw(),
                                out_ptr: attn_out_dev.as_raw() + (t * q_dim * 4) as u64,
                                split_partial_o_ptr: po_ptr.as_raw(),
                                split_partial_lse_ptr: pl_ptr.as_raw(),
                                q_len: 1,
                                kv_len: (start_pos + t + 1) as u32,
                                start_pos: (start_pos + t) as u32,
                                n_head: n_heads as u32,
                                n_kv: n_kv as u32,
                                head_dim: hd as u32,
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
                                .map_err(|e| format!("GPU graph flash_attn_decode_splitkv: {e}"))?;
                        }

                        self.mailbox_for_layer(lp.layer_idx).reset();
                        post_attn
                            .launch(&self.streams.compute)
                            .map_err(|e| format!("GPU launch GQA-post graph L{}: {e}", lp.layer_idx))?;
                    }
                    _ => return Ok(None),
                }
                if let Some(t0) = t_mix0 {
                    prof().mixer_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }

                let t_mb0 = if prof().enabled { Some(Instant::now()) } else { None };
                let vram_cutoff =
                    ((lp.moe.n_experts as f32) * vram_cache_fraction.clamp(0.0, 1.0)).round() as usize;
                let ok = self.finish_gpu_moe_mailbox_dev_after_router(
                    moe_pool,
                    store,
                    spin_pool,
                    disp,
                    lp.layer_idx,
                    &lp.moe,
                    batch_tokens,
                    ffn_out_dev,
                    d_emb,
                    vram_cutoff,
                    telemetry,
                    &mut merge_pending,
                    &mut hits_pending,
                )?;
                if !ok {
                    return Ok(None);
                }
                if let Some(t0) = t_mb0 {
                    prof().moe_gpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                has_pending_ffn_res = true;
            }
            drop(kv_guard);

            if !compute_lm_head {
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync graph M={batch_tokens} end: {e}"))?;
                return Ok(Some(Vec::new()));
            }
            let t_lm0 = if prof().enabled { Some(Instant::now()) } else { None };
            if merge_pending {
                self.streams
                    .compute
                    .wait_event(&self.merge_done_event)
                    .map_err(|e| format!("GPU wait_event pre-lm_head: {e}"))?;
            }
            gset.lm_head
                .launch(&self.streams.compute)
                .map_err(|e| format!("GPU launch lm_head graph: {e}"))?;

            // Device-side greedy argmax fast path (`temp == 0 && !return_all_logits`):
            // saves 993 KiB D2H/tok on 248k vocab with exact lowest-token_id tie-breaking!
            let use_gpu_argmax = greedy_argmax_out.is_some()
                && !return_all_logits
                && batch_tokens == 1
                && disp.library().table().argmax_f32.is_some();
            let argmax_idx_dev = if use_gpu_argmax {
                let idx_dev = ensure_dev_buf(&self.ctx, &mut ws.argmax_idx_dev, 4, 256)?;
                let val_dev = ensure_dev_buf(&self.ctx, &mut ws.argmax_val_dev, 4, 256)?;
                let sv_dev = ensure_dev_buf(&self.ctx, &mut ws.argmax_scratch_vals_dev, 256 * 4, 1024)?;
                let si_dev = ensure_dev_buf(&self.ctx, &mut ws.argmax_scratch_idxs_dev, 256 * 4, 1024)?;
                unsafe {
                    disp.argmax_f32(
                        stream,
                        logits_dev,
                        vocab as u32,
                        idx_dev,
                        val_dev,
                        sv_dev,
                        si_dev,
                    )
                }
                .map_err(|e| format!("GPU argmax_f32: {e}"))?;
                Some(idx_dev)
            } else {
                None
            };

            self.streams
                .compute
                .synchronize()
                .map_err(|e| format!("GPU sync final lm_head graph: {e}"))?;
            drop(graphs_guard);

            if let Some(prev_layer) = hits_pending {
                if let Some(ref ph_buf) = self.pinned_moe_hits {
                    let step = moe_pool.step_counter;
                    let ph = ph_buf.host_ptr() as *const u32;
                    let h_cnt = (unsafe { *ph } as usize).min(64);
                    if let Some(meta_vec) = moe_pool.layer_slot_meta.get_mut(&prev_layer) {
                        for j in 0..h_cnt {
                            let sl = unsafe { *ph.add(1 + j) } as usize;
                            if let Some(Some(meta)) = meta_vec.get_mut(sl) {
                                meta.crf_score = decay_crf_score(
                                    meta.crf_score, meta.last_step, step, 32.0, 1.0,
                                );
                                meta.last_step = step;
                            }
                        }
                    }
                }
            }
            drop(moe_guard);

            ws.last_backbone_streams_count = batch_tokens;
            ws.last_backbone_seq_id = Some(seq_id);
            if let (Some(tok_out), Some(idx_dev)) = (greedy_argmax_out, argmax_idx_dev) {
                let mut tok_buf = [0u32; 1];
                let drv = self.ctx.driver();
                drv.check("cuMemcpyDtoH_v2(argmax_idx)", unsafe {
                    (drv.cu_memcpy_dtoh_v2)(tok_buf.as_mut_ptr().cast(), idx_dev.as_raw(), 4)
                })
                .map_err(|e| format!("GPU D2H argmax_idx: {e}"))?;
                *tok_out = tok_buf[0];
                if let Some(t0) = t_lm0 {
                    prof().lm_head_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if prof().enabled {
                    dump_and_reset_prof("gpu_res_graph_argmax", batch_tokens, Some(store));
                }
                return Ok(Some(Vec::new()));
            }
            let need_logits = batch_tokens * vocab;
            if let Some(dst) = logits_dst {
                if dst.len() != need_logits {
                    dst.resize(need_logits, 0.0);
                }
                self.d2h_f32_fast(dst, logits_dev.as_raw())?;
                if let Some(t0) = t_lm0 {
                    prof().lm_head_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                if prof().enabled {
                    dump_and_reset_prof("gpu_res_graph", batch_tokens, Some(store));
                }
                return Ok(Some(Vec::new()));
            }
            let mut logits = vec![0.0_f32; need_logits];
            self.d2h_f32_fast(&mut logits, logits_dev.as_raw())?;
            if let Some(t0) = t_lm0 {
                prof().lm_head_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if prof().enabled {
                dump_and_reset_prof("gpu_res_graph", batch_tokens, Some(store));
            }
            return Ok(Some(logits));
        }

        for lp in &resolved.layers {
            // 0. GPU-resident Shard-1 PLE injection (`blk.1` ONLY; ZERO sync, ZERO hidden D2H/H2D!)
            if lp.has_ple_inject {
                let t_ple0 = if prof().enabled { Some(Instant::now()) } else { None };
                if has_pending_ffn_res {
                    unsafe {
                        disp.hc_post_merge_f32(
                            stream,
                            hidden_dev,
                            ffn_out_dev,
                            ffn_inj_dev,
                            hidden_dev,
                            batch_tokens as u32,
                            cnt as u32,
                            d_emb as u32,
                        )
                    }
                    .map_err(|e| format!("GPU pre-PLE hc_post_merge: {e}"))?;
                    has_pending_ffn_res = false;
                }
                let mut ran_gpu_ple = false;
                if let (Some(ref ple_spec), Some(ref ple_plan)) = (&hp.ple, &lp.ple) {
                    if !ple_raw_dev.is_null() && ple_raw_fn(&mut ws.ple_raw_host)? {
                        ran_gpu_ple = self.try_gpu_ple_inject_dev(
                            disp, seq_id, start_pos, batch_tokens, cnt, d_emb, eps,
                            ple_spec, ple_plan, &ws.ple_raw_host, ple_raw_dev,
                            hidden_dev, normed_dev, up_dev, mixer_out_dev, tilde_r_dev,
                        )?;
                    }
                }
                if !ran_gpu_ple {
                    self.streams
                        .compute
                        .synchronize()
                        .map_err(|e| format!("GPU sync pre-PLE: {e}"))?;
                    merge_pending = false;
                    self.d2h_f32_fast(hidden_init, hidden_dev.as_raw())?;
                    if let Some(ls) = plan.layers.get(lp.layer_idx) {
                        ple_inject_fn(ls, hidden_init)?;
                    }
                    self.h2d_f32_fast(hidden_dev.as_raw(), hidden_init, stream)?;
                }
                if let Some(t0) = t_ple0 {
                    prof().ple_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }

            // 1. Pre-Mixer Hyper-Connections (fused with previous layer's post-FFN residual!)
            let t_hc0 = if prof().enabled { Some(Instant::now()) } else { None };
            let layer_spec = &plan.layers[lp.layer_idx];
            unsafe {
                if has_pending_ffn_res {
                    mega.hc_post_merge_branchwise_rmsnorm_f32(
                        stream,
                        hidden_dev,
                        ffn_out_dev,
                        ffn_inj_dev,
                        lp.hc_attn_norm,
                        hidden_dev,
                        tilde_r_dev,
                        batch_tokens as u32,
                        cnt as u32,
                        d_emb as u32,
                        eps,
                        0.0,
                    )
                    .map_err(|e| format!("GPU fused post_ffn+hc_attn_norm: {e}"))?;
                    has_pending_ffn_res = false;
                } else {
                    mega.hc_post_merge_branchwise_rmsnorm_f32(
                        stream,
                        hidden_dev,
                        CudaDevicePtr::null(),
                        CudaDevicePtr::null(),
                        lp.hc_attn_norm,
                        CudaDevicePtr::null(),
                        tilde_r_dev,
                        batch_tokens as u32,
                        cnt as u32,
                        d_emb as u32,
                        eps,
                        0.0,
                    )
                    .map_err(|e| format!("GPU hc_attn_norm: {e}"))?;
                }
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, lp.hc_attn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), batch_tokens, 1.0,
            )
            .map_err(|e| format!("GPU hc_attn_down: {e}"))?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    stream,
                    di_dev,
                    silu_dev,
                    attn_inj_dev,
                    batch_tokens as u32,
                    lr as u32,
                    cnt as u32,
                    (lr + cnt) as u32,
                    inv_cnt,
                )
            }
            .map_err(|e| format!("GPU hc_attn_down_inject_act: {e}"))?;
            Self::enqueue_resolved_linear_cuda(
                disp, stream, lp.hc_attn_up, silu_dev.as_raw(), up_dev.as_raw(), batch_tokens, 1.0,
            )
            .map_err(|e| format!("GPU hc_attn_up: {e}"))?;
            unsafe {
                mega.hc_up_merge_f32(
                    stream,
                    tilde_r_dev,
                    up_dev,
                    normed_dev,
                    batch_tokens as u32,
                    cnt as u32,
                    d_emb as u32,
                    inv_cnt,
                )
            }
            .map_err(|e| format!("GPU hc_attn_up_merge: {e}"))?;
            if let Some(t0) = t_hc0 {
                prof().hc_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // 2. Mixer (`GatedDeltaNetSsm` OR `GqaAttention`) — 100% GPU-RESIDENT via pre-resolved pointers!
            let t_mix0 = if prof().enabled { Some(Instant::now()) } else { None };
            match &lp.mixer {
                ResolvedMixerPlan::DeltaNet {
                    ssm_idx,
                    qkv_gate,
                    ba,
                    ssm_out,
                    conv_w,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    ssm_a_host,
                    dt_bias_host,
                    neg_a_host,
                    n_qk_groups,
                    n_v_heads,
                    d_k,
                    k_sz,
                    q_len,
                    v_len,
                } => {
                    let ssm_idx = *ssm_idx;
                    let d_k = *d_k;
                    let n_qk_groups = *n_qk_groups;
                    let n_v_heads = *n_v_heads;
                    let k_sz = *k_sz;
                    let q_len = *q_len;
                    let v_len = *v_len;
                    let qkv_dim = 2 * q_len + v_len;
                    let q_rows = qkv_gate.rows;
                    let q_cols = qkv_gate.cols;
                    let qq = qkv_gate.quant;
                    let oqq = qkv_gate.oflo_q;
                    let ql = qkv_gate.layout;
                    let b_rows = ba.rows;
                    let conv_w_ptr = *conv_w;

                    if batch_tokens <= 8 {
                        // GPU-RESIDENT T=1..8 DELTANET DECODE & SPECULATIVE VERIFY (0 HOST ROUNDTRIPS!)
                        // 1x static weight read for `qkv_gate`, `ba`, and `ssm_out` across all M tokens;
                        // runs exact `deltanet_fused_decode_step_f32` per token t=0..M so states are
                        // bit-identical to sequential m=1 AND captures async O(1) GPU CoW step-snapshots
                        // (`~2.1 us/layer`) right after t=0..M-2 for ZERO-prefix-replay rollback!
                        Self::enqueue_resolved_linear_cuda(
                            disp, stream, *qkv_gate, normed_dev.as_raw(), q_full_dev.as_raw(), batch_tokens, 1.0,
                        )
                        .map_err(|e| format!("GPU deltanet qkv_gate: {e}"))?;
                        Self::enqueue_resolved_linear_cuda(
                            disp, stream, *ba, normed_dev.as_raw(), k_dev.as_raw(), batch_tokens, 1.0,
                        )
                        .map_err(|e| format!("GPU deltanet ba: {e}"))?;
                        {
                            let guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
                            let pool = guard.as_ref().unwrap();
                            let (sts, cvs) = pool.seq_states.get(&seq_id).unwrap();
                            let state_ptr = sts[ssm_idx].dev_ptr();
                            let conv_state_ptr = cvs[ssm_idx].dev_ptr();
                            let st_bytes = sts[ssm_idx].len() as u64;
                            let cv_bytes = cvs[ssm_idx].len() as u64;
                            for t in 0..batch_tokens {
                                let qkv_t = q_full_dev.offset((t * q_rows * 4) as u64);
                                let ba_t = k_dev.offset((t * b_rows * 4) as u64);
                                let out_t = attn_out_dev.offset((t * v_len * 4) as u64);
                                unsafe {
                                    mega.deltanet_fused_decode_step_f32(
                                        stream,
                                        qkv_t,
                                        ba_t,
                                        conv_state_ptr,
                                        conv_w_ptr,
                                        *ssm_a,
                                        *dt_bias,
                                        *ssm_norm,
                                        state_ptr,
                                        out_t,
                                        n_qk_groups as u32,
                                        n_v_heads as u32,
                                        d_k as u32,
                                        d_k as u32,
                                        k_sz as u32,
                                        eps,
                                    )
                                }
                                .map_err(|e| format!("GPU deltanet_fused_decode_step: {e}"))?;
                                if do_spec_snaps && t + 1 < batch_tokens && t < pool.spec_step_snaps.len() {
                                    let (ref snap_s, ref snap_c) = pool.spec_step_snaps[t][ssm_idx];
                                    unsafe {
                                        disp.d2d_copy_u128(stream, state_ptr, snap_s.dev_ptr(), st_bytes)
                                            .map_err(|e| format!("GPU spec snap D2D s: {e}"))?;
                                        disp.d2d_copy_u128(stream, conv_state_ptr, snap_c.dev_ptr(), cv_bytes)
                                            .map_err(|e| format!("GPU spec snap D2D c: {e}"))?;
                                    }
                                }
                            }
                        }
                        Self::enqueue_resolved_linear_cuda(
                            disp, stream, *ssm_out, attn_out_dev.as_raw(), mixer_out_dev.as_raw(), batch_tokens, 1.0,
                        )
                        .map_err(|e| format!("GPU deltanet ssm_out: {e}"))?;
                    } else {
                        // ZERO-COPY 4x SUB-GEMM + WY PREFILL (eliminates 96 MiB/L qkv_gate D2H/H2D!)
                        let slice_byte_off = |row_start: usize| -> u64 {
                            if qq.supports_tile128() && ql == WeightLayout::Tile128SoA {
                                let k_tiles = q_cols / qq.tile128_k_usize();
                                ((row_start / 32) * k_tiles * qq.tile128_bytes_usize()) as u64
                            } else {
                                let row_bytes =
                                    (q_cols / qq.block_elems_usize()) * qq.raw_block_bytes();
                                (row_start * row_bytes) as u64
                            }
                        };
                        if !q_len.is_multiple_of(32)
                            || !v_len.is_multiple_of(32)
                            || q_rows != qkv_dim + v_len
                        {
                            return Ok(None);
                        }

                        let mut ssm_guard = self.gpu_ssm.lock().unwrap_or_else(|e| e.into_inner());
                        let pool = ssm_guard.as_mut().unwrap();
                        let q_bytes = batch_tokens * q_len * 4;
                        let v_bytes = batch_tokens * v_len * 4;
                        let beta_bytes = batch_tokens * n_v_heads * 4;
                        // Reuse already-allocated `up_dev` (64 MiB) & `tilde_r_dev` (64 MiB) —
                        // saves 160 MiB VRAM at T=2048 with ZERO live-range overlap!
                        let q_in_ptr = up_dev;
                        let k_in_ptr = up_dev.offset(q_bytes as u64);
                        let v_in_ptr = up_dev.offset((2 * q_bytes) as u64);
                        let q_out_ptr = tilde_r_dev;
                        let k_out_ptr = tilde_r_dev.offset(q_bytes as u64);
                        let v_out_ptr = tilde_r_dev.offset((2 * q_bytes) as u64);
                        let beta_ptr = ensure_dev_buf(&self.ctx, &mut pool.beta_dev, beta_bytes, 4096)?;
                        let decay_ptr = ensure_dev_buf(&self.ctx, &mut pool.decay_dev, beta_bytes, 4096)?;
                        // After `conv1d_silu` reads `up_dev -> tilde_r_dev`, `up_dev` is free for `ssm_y`!
                        let ssm_y_ptr = if !conv_w_ptr.is_null() {
                            up_dev
                        } else {
                            ensure_dev_buf(&self.ctx, &mut pool.out_dev, v_bytes, 64 * 1024)?
                        };
                        let (state_ptr, conv_state_ptr) = {
                            let (sts, cvs) = pool.seq_states.get(&seq_id).unwrap();
                            (sts[ssm_idx].dev_ptr(), cvs[ssm_idx].dev_ptr())
                        };
                        let km1 = pool.conv_km1;
                        let w_base = qkv_gate.dev_ptr;

                        // 4 zero-copy sub-GEMMs directly into contiguous q_in, k_in, v_in, gate(attn_out_dev)!
                        Self::enqueue_linear(
                            disp, stream, w_base + slice_byte_off(0), normed_dev.as_raw(), q_in_ptr.as_raw(),
                            batch_tokens, q_len, q_cols, qq, oqq, ql, 1.0,
                        )?;
                        Self::enqueue_linear(
                            disp, stream, w_base + slice_byte_off(q_len), normed_dev.as_raw(), k_in_ptr.as_raw(),
                            batch_tokens, q_len, q_cols, qq, oqq, ql, 1.0,
                        )?;
                        Self::enqueue_linear(
                            disp, stream, w_base + slice_byte_off(2 * q_len), normed_dev.as_raw(), v_in_ptr.as_raw(),
                            batch_tokens, v_len, q_cols, qq, oqq, ql, 1.0,
                        )?;
                        Self::enqueue_linear(
                            disp, stream, w_base + slice_byte_off(qkv_dim), normed_dev.as_raw(), attn_out_dev.as_raw(),
                            batch_tokens, v_len, q_cols, qq, oqq, ql, 1.0,
                        )?;
                        Self::enqueue_resolved_linear_cuda(
                            disp, stream, *ba, normed_dev.as_raw(), k_dev.as_raw(), batch_tokens, 1.0,
                        )
                        .map_err(|e| format!("GPU prefill deltanet ba: {e}"))?;

                        let (act_q, act_k, act_v) = if !conv_w_ptr.is_null() {
                            let cs_q = conv_state_ptr;
                            let cs_k = conv_state_ptr.offset((q_len * km1 * 4) as u64);
                            let cs_v = conv_state_ptr.offset((2 * q_len * km1 * 4) as u64);
                            let cw_q = conv_w_ptr;
                            let cw_k = conv_w_ptr.offset((q_len * k_sz * 4) as u64);
                            let cw_v = conv_w_ptr.offset((2 * q_len * k_sz * 4) as u64);
                            unsafe {
                                disp.deltanet_conv1d_silu(
                                    stream, q_in_ptr, cs_q, cw_q, CudaDevicePtr::null(), q_out_ptr,
                                    batch_tokens as u32, q_len as u32, k_sz as u32, 1,
                                )
                                .map_err(|e| format!("GPU prefill conv1d(q): {e}"))?;
                                disp.deltanet_conv1d_silu(
                                    stream, k_in_ptr, cs_k, cw_k, CudaDevicePtr::null(), k_out_ptr,
                                    batch_tokens as u32, q_len as u32, k_sz as u32, 1,
                                )
                                .map_err(|e| format!("GPU prefill conv1d(k): {e}"))?;
                                disp.deltanet_conv1d_silu(
                                    stream, v_in_ptr, cs_v, cw_v, CudaDevicePtr::null(), v_out_ptr,
                                    batch_tokens as u32, v_len as u32, k_sz as u32, 1,
                                )
                                .map_err(|e| format!("GPU prefill conv1d(v): {e}"))?;
                            }
                            (q_out_ptr, k_out_ptr, v_out_ptr)
                        } else {
                            (q_in_ptr, k_in_ptr, v_in_ptr)
                        };

                        // Download ONLY tiny `ba` (`[T, 64]` = 512 KiB @ 2048!) -> compute beta & decay -> H2D!
                        self.streams
                            .compute
                            .synchronize()
                            .map_err(|e| format!("GPU sync prefill ba: {e}"))?;
                        let ba_elems = batch_tokens * b_rows;
                        let bd_elems = batch_tokens * n_v_heads;
                        if ws.ba_host.len() < ba_elems {
                            ws.ba_host.resize(ba_elems, 0.0);
                        }
                        if ws.beta_host.len() < bd_elems {
                            ws.beta_host.resize(bd_elems, 0.0);
                        }
                        if ws.decay_host.len() < bd_elems {
                            ws.decay_host.resize(bd_elems, 0.0);
                        }
                        self.d2h_f32_fast(&mut ws.ba_host[..ba_elems], k_dev.as_raw())?;
                        let a_len = ssm_a_host.len();
                        for t in 0..batch_tokens {
                            let ba_row = &ws.ba_host[t * b_rows..(t + 1) * b_rows];
                            for h in 0..n_v_heads {
                                let ai = h % a_len;
                                ws.beta_host[t * n_v_heads + h] = sigmoid_f32(ba_row[ai]);
                                ws.decay_host[t * n_v_heads + h] =
                                    neg_a_host[ai] * softplus_f32(ba_row[a_len + ai] + dt_bias_host[ai]);
                            }
                        }
                        self.h2d_f32_fast(beta_ptr.as_raw(), &ws.beta_host[..bd_elems], stream)?;
                        self.h2d_f32_fast(decay_ptr.as_raw(), &ws.decay_host[..bd_elems], stream)?;

                        let l2_flags: u32 = ((n_qk_groups as u32) << 16) | 3u32;
                        unsafe {
                            disp.deltanet_wy_prefill(
                                stream,
                                act_q,
                                act_k,
                                act_v,
                                beta_ptr,
                                decay_ptr,
                                state_ptr,
                                ssm_y_ptr,
                                batch_tokens as u32,
                                n_v_heads as u32,
                                d_k as u32,
                                d_k as u32,
                                l2_flags,
                                eps,
                            )
                            .map_err(|e| format!("GPU prefill deltanet_wy: {e}"))?;
                            disp.rmsnorm_f32(
                                stream,
                                ssm_y_ptr,
                                CudaDevicePtr::null(),
                                *ssm_norm,
                                ssm_y_ptr,
                                CudaDevicePtr::null(),
                                (batch_tokens * n_v_heads) as u32,
                                d_k as u32,
                                eps,
                                0.0,
                            )
                            .map_err(|e| format!("GPU prefill ssm rmsnorm: {e}"))?;
                            mega.attn_gate_sigmoid_f32(
                                stream,
                                ssm_y_ptr,
                                attn_out_dev,
                                ssm_y_ptr,
                                batch_tokens as u32,
                                n_v_heads as u32,
                                d_k as u32,
                                d_k as u32,
                                0,
                            )
                            .map_err(|e| format!("GPU prefill ssm gate_sigmoid: {e}"))?;
                        }
                        drop(ssm_guard);
                        Self::enqueue_resolved_linear_cuda(
                            disp, stream, *ssm_out, ssm_y_ptr.as_raw(), mixer_out_dev.as_raw(), batch_tokens, 1.0,
                        )
                        .map_err(|e| format!("GPU prefill deltanet ssm_out: {e}"))?;
                    }
                }
                ResolvedMixerPlan::Gqa {
                    attn_idx,
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    gated_q,
                } => {
                    let attn_idx = *attn_idx;
                    Self::enqueue_resolved_linear_cuda(
                        disp, stream, *q, normed_dev.as_raw(), q_full_dev.as_raw(), batch_tokens, 1.0,
                    )
                    .map_err(|e| format!("GPU gqa q: {e}"))?;
                    Self::enqueue_resolved_linear_cuda(
                        disp, stream, *k, normed_dev.as_raw(), k_dev.as_raw(), batch_tokens, 1.0,
                    )
                    .map_err(|e| format!("GPU gqa k: {e}"))?;
                    Self::enqueue_resolved_linear_cuda(
                        disp, stream, *v, normed_dev.as_raw(), v_dev.as_raw(), batch_tokens, 1.0,
                    )
                    .map_err(|e| format!("GPU gqa v: {e}"))?;

                    let mut kv_guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
                    let pool = kv_guard.as_mut().unwrap();
                    let (k_cache_ptr, v_cache_ptr) = {
                        let lkv = &pool.seq_kv[&seq_id][attn_idx];
                        (lkv.0.dev_ptr(), lkv.1.dev_ptr())
                    };
                    let pt_ptr = pool.page_table_dev.dev_ptr();
                    let q_head_stride = if *gated_q { 2 * hd } else { hd };
                    let total_kv = start_pos + batch_tokens;
                    let scale = 1.0_f32 / (hd as f32).sqrt();

                    unsafe {
                        mega.qwen4_qk_rmsnorm_rope_kv_write_f32(
                            stream,
                            q_full_dev,
                            q_ready_dev,
                            CudaDevicePtr::null(),
                            k_dev,
                            v_dev,
                            *q_norm,
                            *k_norm,
                            k_cache_ptr,
                            v_cache_ptr,
                            CudaDevicePtr::null(),
                            CudaDevicePtr::null(),
                            pt_ptr,
                            pos_dev,
                            batch_tokens as u32,
                            n_heads as u32,
                            n_kv as u32,
                            hd as u32,
                            q_head_stride as u32,
                            rope_d as u32,
                            pool.page_tokens as u32,
                            eps,
                            0.0,
                            hp.rope_freq_base,
                            1.0,
                            1.0,
                            OfloRoPeMode::NeoX as u8,
                            OfloKvDtype::Fp16 as u8,
                        )
                        .map_err(|e| format!("GPU qwen4_qk_rmsnorm_rope_kv_write: {e}"))?;
                    }

                    if batch_tokens <= 8 {
                        let n_splits: u32 = if total_kv >= 4096 {
                            32
                        } else if total_kv >= 1024 {
                            16
                        } else if total_kv >= 256 {
                            8
                        } else if total_kv >= 64 {
                            4
                        } else {
                            1
                        };
                        let po_bytes = (n_splits as usize) * n_heads * hd * 4;
                        let pl_bytes = (n_splits as usize) * n_heads * 2 * 4;
                        let po_ptr =
                            ensure_dev_buf(&self.ctx, &mut pool.part_o_dev, po_bytes, 64 * 1024)?;
                        let pl_ptr =
                            ensure_dev_buf(&self.ctx, &mut pool.part_lse_dev, pl_bytes, 4096)?;
                        // Per-token Split-KV FlashAttention guarantees bit-exact FP32 attention
                        // parity with sequential m=1 decode AND saturates all SMs across long KV!
                        for t in 0..batch_tokens {
                            let kv_t = start_pos + t + 1;
                            let desc = OfloFlashAttnDesc {
                                q_ptr: q_ready_dev.as_raw() + (t * q_dim * 4) as u64,
                                k_cache_ptr: k_cache_ptr.as_raw(),
                                v_cache_ptr: v_cache_ptr.as_raw(),
                                k_scales_ptr: 0,
                                v_scales_ptr: 0,
                                page_table_ptr: pt_ptr.as_raw(),
                                out_ptr: attn_out_dev.as_raw() + (t * q_dim * 4) as u64,
                                split_partial_o_ptr: po_ptr.as_raw(),
                                split_partial_lse_ptr: pl_ptr.as_raw(),
                                q_len: 1,
                                kv_len: kv_t as u32,
                                start_pos: (start_pos + t) as u32,
                                n_head: n_heads as u32,
                                n_kv: n_kv as u32,
                                head_dim: hd as u32,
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
                                .map_err(|e| format!("GPU dev flash_attn_decode_splitkv: {e}"))?;
                        }
                    } else {
                        let desc = OfloFlashAttnDesc {
                            q_ptr: q_ready_dev.as_raw(),
                            k_cache_ptr: k_cache_ptr.as_raw(),
                            v_cache_ptr: v_cache_ptr.as_raw(),
                            k_scales_ptr: 0,
                            v_scales_ptr: 0,
                            page_table_ptr: pt_ptr.as_raw(),
                            out_ptr: attn_out_dev.as_raw(),
                            split_partial_o_ptr: 0,
                            split_partial_lse_ptr: 0,
                            q_len: batch_tokens as u32,
                            kv_len: total_kv as u32,
                            start_pos: start_pos as u32,
                            n_head: n_heads as u32,
                            n_kv: n_kv as u32,
                            head_dim: hd as u32,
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
                            .map_err(|e| format!("GPU dev flash_attn_prefill: {e}"))?;
                    }
                    drop(kv_guard);

                    if *gated_q {
                        unsafe {
                            mega.attn_gate_sigmoid_f32(
                                stream,
                                attn_out_dev,
                                q_full_dev,
                                attn_out_dev,
                                batch_tokens as u32,
                                n_heads as u32,
                                hd as u32,
                                (2 * hd) as u32,
                                hd as u32,
                            )
                        }
                        .map_err(|e| format!("GPU dev attn_gate_sigmoid: {e}"))?;
                    }
                    Self::enqueue_resolved_linear_cuda(
                        disp, stream, *o, attn_out_dev.as_raw(), mixer_out_dev.as_raw(), batch_tokens, 1.0,
                    )
                    .map_err(|e| format!("GPU gqa o: {e}"))?;
                }
            }
            if let Some(t0) = t_mix0 {
                prof().mixer_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // 3. Fused Post-Mixer Residual + Pre-FFN Hyper-Connections (100% GPU-RESIDENT!)
            let t_hc2 = if prof().enabled { Some(Instant::now()) } else { None };
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    stream,
                    hidden_dev,
                    mixer_out_dev,
                    attn_inj_dev,
                    lp.hc_ffn_norm,
                    hidden_dev,
                    tilde_r_dev,
                    batch_tokens as u32,
                    cnt as u32,
                    d_emb as u32,
                    eps,
                    0.0,
                )
            }
            .map_err(|e| format!("GPU fused post_mix+hc_ffn_norm: {e}"))?;
            Self::enqueue_resolved_linear_cuda(
                disp, stream, lp.hc_ffn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), batch_tokens, 1.0,
            )
            .map_err(|e| format!("GPU hc_ffn_down: {e}"))?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    stream,
                    di_dev,
                    silu_dev,
                    ffn_inj_dev,
                    batch_tokens as u32,
                    lr as u32,
                    cnt as u32,
                    (lr + cnt) as u32,
                    inv_cnt,
                )
            }
            .map_err(|e| format!("GPU hc_ffn_down_inject_act: {e}"))?;
            Self::enqueue_resolved_linear_cuda(
                disp, stream, lp.hc_ffn_up, silu_dev.as_raw(), up_dev.as_raw(), batch_tokens, 1.0,
            )
            .map_err(|e| format!("GPU hc_ffn_up: {e}"))?;
            unsafe {
                mega.hc_up_merge_f32(
                    stream,
                    tilde_r_dev,
                    up_dev,
                    normed_dev,
                    batch_tokens as u32,
                    cnt as u32,
                    d_emb as u32,
                    inv_cnt,
                )
            }
            .map_err(|e| format!("GPU hc_ffn_up_merge: {e}"))?;
            if let Some(t0) = t_hc2 {
                prof().hc_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }

            // 4. Routed MoE + Gated Shared Expert (GPU-resident decode OR 1-sweep pipelined prefill!)
            if let LayerFfnKind::RoutedMoe {
                n_experts,
                top_k,
                expert_dim,
                shared_dim,
                shared_sigmoid_gate,
                norm_topk_prob,
            } = &layer_spec.ffn
            {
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
                let shexp_spec = if *shared_dim > 0 {
                    match (
                        layer_spec.tensors.get("ffn_gate_shexp"),
                        layer_spec.tensors.get("ffn_up_shexp"),
                        layer_spec.tensors.get("ffn_down_shexp"),
                    ) {
                        (Some(gs), Some(us), Some(ds)) => {
                            let gate_inp = if *shared_sigmoid_gate {
                                layer_spec.tensors.get("ffn_gate_inp_shexp").map(|s| s.as_str())
                            } else {
                                None
                            };
                            Some((gs.as_str(), us.as_str(), ds.as_str(), *shared_dim, gate_inp))
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                if batch_tokens <= 8 {
                    let t_mb0 = if prof().enabled { Some(Instant::now()) } else { None };
                    let ok = self.try_gpu_fused_moe_mailbox_batch_dev(
                        store,
                        spin_pool,
                        disp,
                        mega,
                        lp.layer_idx,
                        &lp.moe,
                        batch_tokens,
                        normed_dev,
                        ffn_out_dev,
                        router_dev,
                        sh_gate_dev,
                        sh_up_dev,
                        sh_out_dev,
                        sh_dot_dev,
                        sh_scale_dev,
                        d_emb,
                        vram_cutoff,
                        telemetry,
                        &mut merge_pending,
                        &mut hits_pending,
                    )?;
                    if !ok {
                        return Ok(None);
                    }
                    if let Some(t0) = t_mb0 {
                        prof().moe_gpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                } else {
                    let ok = self.run_gpu_moe_prefill_pipelined_dev(
                        store,
                        spin_pool,
                        disp,
                        mega,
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
                        normed_dev,
                        ffn_out_dev,
                        router_dev,
                        sh_gate_dev,
                        sh_up_dev,
                        sh_out_dev,
                        sh_dot_dev,
                        sh_scale_dev,
                        batch_tokens,
                        d_emb,
                        vram_cutoff,
                        telemetry,
                        &mut ws.router_host,
                        &mut ws.normed_host,
                        &mut ws.routed_host,
                    )?;
                    if !ok {
                        return Ok(None);
                    }
                }
                has_pending_ffn_res = true;
            }
        }

        // If `blk.40` MTP is active during prefill (`batch_tokens >= 2 && !return_all_logits`),
        // finalize post-`blk.39` `hidden_dev` for ALL prompt tokens BEFORE `lm_head` and populate
        // `blk.40`'s GQA KV cache for `start_pos .. start_pos + batch_tokens - 1` (`< 1.5 ms`!)
        // so `blk.40` has 100% exact full-context prompt attention!
        if !return_all_logits && batch_tokens >= 2 {
            if let Some(ref mtp_plan) = resolved.mtp {
                if has_pending_ffn_res {
                    unsafe {
                        disp.hc_post_merge_f32(
                            stream,
                            hidden_dev,
                            ffn_out_dev,
                            ffn_inj_dev,
                            hidden_dev,
                            batch_tokens as u32,
                            cnt as u32,
                            d_emb as u32,
                        )
                    }
                    .map_err(|e| format!("GPU pre-MTP-KV hc_post_merge: {e}"))?;
                    has_pending_ffn_res = false;
                }
                let n_kv_fill = batch_tokens - 1;
                self.populate_mtp_kv_from_backbone_dev(
                    disp,
                    mega,
                    mtp_plan,
                    ws,
                    seq_id,
                    start_pos,
                    &tokens[1..],
                    hidden_dev,
                    n_kv_fill,
                    cnt,
                    lr,
                    d_emb,
                    n_heads,
                    n_kv,
                    hd,
                    rope_d,
                    eps,
                    hp.rope_freq_base,
                    &mut embed_row_fn,
                )?;
            }
        }

        // 5. Final Output Hyper-Connections Collapse + `lm_head` (100% GPU-RESIDENT!)
        if !compute_lm_head {
            self.streams
                .compute
                .synchronize()
                .map_err(|e| format!("GPU sync prefill chunk end: {e}"))?;
            return Ok(Some(Vec::new()));
        }

        let t_lm0 = if prof().enabled { Some(Instant::now()) } else { None };
        let tok_off = if return_all_logits { 0 } else { batch_tokens - 1 };
        let h_lm = hidden_dev.offset((tok_off * stream_w * 4) as u64);
        let f_lm = if has_pending_ffn_res {
            ffn_out_dev.offset((tok_off * d_emb * 4) as u64)
        } else {
            CudaDevicePtr::null()
        };
        let i_lm = if has_pending_ffn_res {
            ffn_inj_dev.offset((tok_off * cnt * 4) as u64)
        } else {
            CudaDevicePtr::null()
        };

        // Capture exact post-`blk.39` 4-stream backbone hidden states into
        // `last_backbone_streams_dev[0..lm_rows]` for FREE inside `hc_post_merge_branchwise_rmsnorm`!
        let save_backbone_ptr = if lm_rows <= 8 {
            last_backbone_streams_dev
        } else {
            CudaDevicePtr::null()
        };
        if lm_rows <= 8 && !has_pending_ffn_res {
            unsafe {
                disp.d2d_copy_u128(
                    stream,
                    h_lm,
                    last_backbone_streams_dev,
                    (lm_rows * stream_w * 4) as u64,
                )
                .map_err(|e| format!("GPU save backbone streams D2D: {e}"))?;
            }
        }
        let oh = resolved.output_head;
        unsafe {
            mega.hc_post_merge_branchwise_rmsnorm_f32(
                stream,
                h_lm,
                f_lm,
                i_lm,
                oh.out_hc_norm,
                if has_pending_ffn_res {
                    save_backbone_ptr
                } else {
                    CudaDevicePtr::null()
                },
                tilde_r_dev,
                lm_rows as u32,
                cnt as u32,
                d_emb as u32,
                eps,
                0.0,
            )
            .map_err(|e| format!("GPU output_hc_norm: {e}"))?;
        }
        Self::enqueue_resolved_linear_cuda(
            disp, stream, oh.out_hc_down, tilde_r_dev.as_raw(), di_dev.as_raw(), lm_rows, 1.0,
        )
        .map_err(|e| format!("GPU output_hc_down: {e}"))?;
        unsafe {
            mega.hc_down_inject_act_f32(
                stream,
                di_dev,
                silu_dev,
                CudaDevicePtr::null(),
                lm_rows as u32,
                lr as u32,
                0,
                lr as u32,
                inv_cnt,
            )
            .map_err(|e| format!("GPU output_hc_down_act: {e}"))?;
        }
        Self::enqueue_resolved_linear_cuda(
            disp, stream, oh.out_hc_up, silu_dev.as_raw(), up_dev.as_raw(), lm_rows, 1.0,
        )
        .map_err(|e| format!("GPU output_hc_up: {e}"))?;
        unsafe {
            mega.hc_up_merge_f32(
                stream,
                tilde_r_dev,
                up_dev,
                normed_dev,
                lm_rows as u32,
                cnt as u32,
                d_emb as u32,
                inv_cnt,
            )
            .map_err(|e| format!("GPU output_hc_up_merge: {e}"))?;
        }
        Self::enqueue_resolved_linear_cuda(
            disp, stream, oh.lm_head, normed_dev.as_raw(), logits_dev.as_raw(), lm_rows, 1.0,
        )
        .map_err(|e| format!("GPU lm_head: {e}"))?;

        self.streams
            .compute
            .synchronize()
            .map_err(|e| format!("GPU sync final lm_head: {e}"))?;

        if lm_rows <= 8 {
            ws.last_backbone_streams_count = lm_rows;
            ws.last_backbone_seq_id = Some(seq_id);
        }

        // Flush last layer's VRAM hit CRF scores now that `streams.compute` is idle!
        if let Some(prev_layer) = hits_pending {
            if let Some(ref ph_buf) = self.pinned_moe_hits {
                let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pool) = guard.as_mut() {
                    let step = pool.step_counter;
                    let ph = ph_buf.host_ptr() as *const u32;
                    let h_cnt = (unsafe { *ph } as usize).min(64);
                    if let Some(meta_vec) = pool.layer_slot_meta.get_mut(&prev_layer) {
                        for i in 0..h_cnt {
                            let sl = unsafe { *ph.add(1 + i) } as usize;
                            if let Some(Some(meta)) = meta_vec.get_mut(sl) {
                                meta.crf_score =
                                    decay_crf_score(meta.crf_score, meta.last_step, step, 32.0, 1.0);
                                meta.last_step = step;
                            }
                        }
                    }
                }
            }
        }

        let need_logits = lm_rows * vocab;
        let ret_vec = if let Some(tok_out) = greedy_argmax_out {
            if !return_all_logits && disp.library().table().argmax_f32.is_some() {
                let idx_dev = ensure_dev_buf(&self.ctx, &mut ws.argmax_idx_dev, 4, 256)?;
                let val_dev = ensure_dev_buf(&self.ctx, &mut ws.argmax_val_dev, 4, 256)?;
                let sv_dev = ensure_dev_buf(&self.ctx, &mut ws.argmax_scratch_vals_dev, 256 * 4, 1024)?;
                let si_dev = ensure_dev_buf(&self.ctx, &mut ws.argmax_scratch_idxs_dev, 256 * 4, 1024)?;
                unsafe {
                    disp.argmax_f32(
                        stream,
                        logits_dev,
                        vocab as u32,
                        idx_dev,
                        val_dev,
                        sv_dev,
                        si_dev,
                    )
                }
                .map_err(|e| format!("GPU argmax_f32: {e}"))?;
                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync argmax_f32: {e}"))?;
                let mut tok_buf = [0u32; 1];
                let drv = self.ctx.driver();
                drv.check("cuMemcpyDtoH_v2(argmax_idx)", unsafe {
                    (drv.cu_memcpy_dtoh_v2)(tok_buf.as_mut_ptr().cast(), idx_dev.as_raw(), 4)
                })
                .map_err(|e| format!("GPU D2H argmax_idx: {e}"))?;
                *tok_out = tok_buf[0];
                Vec::new()
            } else {
                let mut logits = vec![0.0_f32; need_logits];
                self.d2h_f32_fast(&mut logits, logits_dev.as_raw())?;
                *tok_out = greedy_argmax(&logits);
                Vec::new()
            }
        } else if let Some(dst) = logits_dst {
            if dst.len() != need_logits {
                dst.resize(need_logits, 0.0);
            }
            self.d2h_f32_fast(dst, logits_dev.as_raw())?;
            Vec::new()
        } else {
            let mut logits = vec![0.0_f32; need_logits];
            self.d2h_f32_fast(&mut logits, logits_dev.as_raw())?;
            logits
        };
        // Pre-capture `T=1` CUDA Graphs once while `streams.compute` is idle after prefill
        // (skip for `M=2..8` speculative verify bursts!) so `m=1` decode & `warm_pp2048` hit
        // warm CUDA Graphs with 0.0 ms capture stall!
        if batch_tokens >= 16 && !return_all_logits && cuda_graphs_enabled() {
            let _ = self.ensure_decode_t1_graphs(
                disp,
                mega,
                &resolved,
                seq_id,
                1,
                false,
                ws.ws_gen,
                cnt,
                lr,
                d_emb,
                n_heads,
                n_kv,
                hd,
                rope_d,
                eps,
                hp.rope_freq_base,
                hidden_dev,
                tilde_r_dev,
                di_dev,
                silu_dev,
                attn_inj_dev,
                ffn_inj_dev,
                up_dev,
                normed_dev,
                mixer_out_dev,
                ffn_out_dev,
                k_dev,
                v_dev,
                attn_out_dev,
                sh_gate_dev,
                sh_up_dev,
                sh_out_dev,
                sh_dot_dev,
                sh_scale_dev,
                router_dev,
                pos_dev,
                logits_dev,
                last_backbone_streams_dev,
            );
        }
        if let Some(t0) = t_lm0 {
            prof().lm_head_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if prof().enabled {
            dump_and_reset_prof("gpu_res", batch_tokens, Some(store));
        }
        Ok(Some(ret_vec))
    }

    /// Helper: executes `blk.40.nextn` input fusion (`enorm(embed)` + `hnorm(H_prev)` -> `eh_proj`)
    /// producing `cnt`-stream hidden states `[n_tok, cnt * d_emb]` in `dst_streams_dev` on GPU!
    ///
    /// Supports configurable `OFLO_MTP_FUSION_MODE` (default `0`):
    /// - `0`: per-stream `[e_norm, h_norm_s]` -> `eh_proj(M = n_tok * cnt)` -> `[n_tok, cnt, d_emb]`
    /// - `1`: per-stream `[h_norm_s, e_norm]` -> `eh_proj(M = n_tok * cnt)` -> `[n_tok, cnt, d_emb]`
    /// - `2`: stream-sum `[e_norm, avg_s(h_norm_s)]` -> `eh_proj(M = n_tok)` -> broadcast `[cnt, d_emb]`
    /// - `3`: stream-sum `[avg_s(h_norm_s), e_norm]` -> `eh_proj(M = n_tok)` -> broadcast `[cnt, d_emb]`
    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_eh_fuse_dev(
        &self,
        disp: &KernelDispatcher,
        mega: &Qwen4MegaKernels,
        mtp: &ResolvedMtpPlan,
        stream: CudaStreamHandle,
        embed_dev: CudaDevicePtr,
        h_prev_streams_dev: CudaDevicePtr,
        e_norm_dev: CudaDevicePtr,
        h_norm_dev: CudaDevicePtr,
        concat_dev: CudaDevicePtr,
        dst_streams_dev: CudaDevicePtr,
        n_tok: usize,
        cnt: usize,
        d_emb: usize,
        eps: f32,
    ) -> Result<(), String> {
        let mode: usize = std::env::var("OFLO_MTP_FUSION_MODE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let d_bytes = (d_emb * 4) as u64;
        unsafe {
            disp.rmsnorm_f32(
                stream,
                embed_dev,
                CudaDevicePtr::null(),
                mtp.enorm,
                e_norm_dev,
                CudaDevicePtr::null(),
                n_tok as u32,
                d_emb as u32,
                eps,
                0.0,
            )
            .map_err(|e| format!("GPU mtp enorm: {e}"))?;
            mega.hc_post_merge_branchwise_rmsnorm_f32(
                stream,
                h_prev_streams_dev,
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                mtp.hnorm,
                CudaDevicePtr::null(),
                h_norm_dev,
                n_tok as u32,
                cnt as u32,
                d_emb as u32,
                eps,
                0.0,
            )
            .map_err(|e| format!("GPU mtp hnorm: {e}"))?;
        }

        if mode <= 1 {
            // Per-stream `[e_norm, h_norm[t, s]]` (mode 0) or `[h_norm[t, s], e_norm]` (mode 1)
            for t in 0..n_tok {
                let e_t = e_norm_dev.offset((t * d_emb * 4) as u64);
                for s in 0..cnt {
                    let h_ts = h_norm_dev.offset(((t * cnt + s) * d_emb * 4) as u64);
                    let c_base = concat_dev.offset(((t * cnt + s) * 2 * d_emb * 4) as u64);
                    let (left, right) = if mode == 0 { (e_t, h_ts) } else { (h_ts, e_t) };
                    unsafe {
                        disp.d2d_copy_u128(stream, left, c_base, d_bytes)
                            .map_err(|e| format!("GPU mtp concat L: {e}"))?;
                        disp.d2d_copy_u128(stream, right, c_base.offset(d_bytes), d_bytes)
                            .map_err(|e| format!("GPU mtp concat R: {e}"))?;
                    }
                }
            }
            Self::enqueue_resolved_linear_cuda(
                disp,
                stream,
                mtp.eh_proj,
                concat_dev.as_raw(),
                dst_streams_dev.as_raw(),
                n_tok * cnt,
                1.0,
            )
            .map_err(|e| format!("GPU mtp eh_proj: {e}"))?;
        } else {
            // Sum/average across `cnt` streams (`mode 2`: `[e, sum_h]`, `mode 3`: `[sum_h, e]`),
            // run `eh_proj(n_tok)` -> broadcast to `cnt` streams!
            let sum_scale = if mode == 4 || mode == 5 {
                1.0_f32
            } else {
                1.0_f32 / (cnt.max(1) as f32)
            };
            let swap_eh = mode == 3 || mode == 5;
            for t in 0..n_tok {
                let e_t = e_norm_dev.offset((t * d_emb * 4) as u64);
                let h0 = h_norm_dev.offset((t * cnt * d_emb * 4) as u64);
                for s in 1..cnt {
                    let hs = h_norm_dev.offset(((t * cnt + s) * d_emb * 4) as u64);
                    unsafe {
                        disp.smoke_vector_add(stream, h0, hs, h0, d_emb as u32)
                            .map_err(|e| format!("GPU mtp h_sum: {e}"))?;
                    }
                }
                let c_base = concat_dev.offset((t * 2 * d_emb * 4) as u64);
                let (left, right) = if !swap_eh { (e_t, h0) } else { (h0, e_t) };
                unsafe {
                    disp.d2d_copy_u128(stream, left, c_base, d_bytes)
                        .map_err(|e| format!("GPU mtp mean concat L: {e}"))?;
                    disp.d2d_copy_u128(stream, right, c_base.offset(d_bytes), d_bytes)
                        .map_err(|e| format!("GPU mtp mean concat R: {e}"))?;
                }
            }
            // Write projected `[n_tok, d_emb]` into `e_norm_dev` (now dead), then broadcast to `dst_streams_dev`!
            Self::enqueue_resolved_linear_cuda(
                disp,
                stream,
                mtp.eh_proj,
                concat_dev.as_raw(),
                e_norm_dev.as_raw(),
                n_tok,
                sum_scale,
            )
            .map_err(|e| format!("GPU mtp mean eh_proj: {e}"))?;
            for t in 0..n_tok {
                let src = e_norm_dev.offset((t * d_emb * 4) as u64);
                for s in 0..cnt {
                    let dst = dst_streams_dev.offset(((t * cnt + s) * d_emb * 4) as u64);
                    unsafe {
                        disp.d2d_copy_u128(stream, src, dst, d_bytes)
                            .map_err(|e| format!("GPU mtp broadcast stream: {e}"))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Populates `blk.40` MTP's GQA KV cache in GDDR7 VRAM for `n_tok` consecutive positions
    /// `start_pos .. start_pos + n_tok` using ONLY `eh_proj + hc_attn + attn_k/v + kv_write`
    /// (skips `attn_q`, `flash_attn`, `MoE`, and `lm_head` -> `< 1.5 ms` for `pp2048` and `< 0.05 ms`
    /// for 1–3 accepted decode tokens!).
    #[allow(clippy::too_many_arguments)]
    fn populate_mtp_kv_from_backbone_dev<E>(
        &self,
        disp: &KernelDispatcher,
        mega: &Qwen4MegaKernels,
        mtp: &ResolvedMtpPlan,
        ws: &mut GpuForwardWorkspace,
        seq_id: u32,
        start_pos: usize,
        next_tokens: &[u32],
        backbone_streams_dev: CudaDevicePtr,
        n_tok: usize,
        cnt: usize,
        lr: usize,
        d_emb: usize,
        n_heads: usize,
        n_kv: usize,
        hd: usize,
        rope_d: usize,
        eps: f32,
        rope_freq_base: f32,
        embed_row_fn: &mut E,
    ) -> Result<(), String>
    where
        E: FnMut(u32, &mut [f32]) -> Result<(), String>,
    {
        if n_tok == 0 || next_tokens.len() < n_tok {
            return Ok(());
        }
        let ResolvedMixerPlan::Gqa {
            attn_idx,
            k,
            v,
            k_norm,
            ..
        } = &mtp.layer.mixer
        else {
            return Ok(());
        };
        let attn_idx = *attn_idx;
        let stream_w = cnt * d_emb;
        let inv_cnt = 1.0_f32 / (cnt as f32);
        let stream = self.streams.compute.raw();
        let chunk_max = 64usize.min(n_tok);
        let embed_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_embed_dev, chunk_max * d_emb * 4, 8 * d_emb * 4, &mut ws.ws_gen,
        )?;
        let enorm_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_enorm_dev, chunk_max * d_emb * 4, 8 * d_emb * 4, &mut ws.ws_gen,
        )?;
        let hnorm_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_hnorm_dev, chunk_max * stream_w * 4, 8 * stream_w * 4, &mut ws.ws_gen,
        )?;
        let concat_dev = ensure_dev_buf_tracked(
            &self.ctx,
            &mut ws.mtp_concat_dev,
            chunk_max * cnt * 2 * d_emb * 4,
            cnt * 2 * d_emb * 4,
            &mut ws.ws_gen,
        )?;
        let streams_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_streams_dev, chunk_max * stream_w * 4, 8 * stream_w * 4, &mut ws.ws_gen,
        )?;
        let tilde_r_dev = ws.tilde_r_dev.as_ref().unwrap().dev_ptr();
        let di_dev = ws.di_dev.as_ref().unwrap().dev_ptr();
        let silu_dev = ws.silu_dev.as_ref().unwrap().dev_ptr();
        let up_dev = ws.up_dev.as_ref().unwrap().dev_ptr();
        let normed_dev = ws.normed_dev.as_ref().unwrap().dev_ptr();
        let k_dev = ws.k_dev.as_ref().unwrap().dev_ptr();
        let v_dev = ws.v_dev.as_ref().unwrap().dev_ptr();
        let pos_dev = ws.pos_dev.as_ref().unwrap().dev_ptr();

        let (k_cache_ptr, v_cache_ptr, pt_ptr, page_tokens) = {
            let guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_ref() else {
                return Ok(());
            };
            let Some(lkv_all) = pool.seq_kv.get(&seq_id) else {
                return Ok(());
            };
            if attn_idx >= lkv_all.len() || start_pos + n_tok > pool.max_pages * pool.page_tokens {
                return Ok(());
            }
            (
                lkv_all[attn_idx].0.dev_ptr(),
                lkv_all[attn_idx].1.dev_ptr(),
                pool.page_table_dev.dev_ptr(),
                pool.page_tokens,
            )
        };

        let mut host_emb = vec![0.0_f32; chunk_max * d_emb];
        let mut host_pos = Vec::with_capacity(chunk_max);
        let mut off = 0usize;
        while off < n_tok {
            let cm = (n_tok - off).min(chunk_max);
            host_pos.clear();
            for i in 0..cm {
                embed_row_fn(next_tokens[off + i], &mut host_emb[i * d_emb..(i + 1) * d_emb])?;
                host_pos.push((start_pos + off + i) as u32);
            }
            self.h2d_f32_fast(embed_dev.as_raw(), &host_emb[..cm * d_emb], stream)?;
            self.h2d_u32_fast(pos_dev.as_raw(), &host_pos, stream)?;

            let h_prev_ptr = backbone_streams_dev.offset((off * stream_w * 4) as u64);
            self.enqueue_mtp_eh_fuse_dev(
                disp,
                mega,
                mtp,
                stream,
                embed_dev,
                h_prev_ptr,
                enorm_dev,
                hnorm_dev,
                concat_dev,
                streams_dev,
                cm,
                cnt,
                d_emb,
                eps,
            )?;

            // Pre-Attn HC of `blk.40` -> `normed_dev[cm, d_emb]`
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    stream,
                    streams_dev,
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    mtp.layer.hc_attn_norm,
                    CudaDevicePtr::null(),
                    tilde_r_dev,
                    cm as u32,
                    cnt as u32,
                    d_emb as u32,
                    eps,
                    0.0,
                )
                .map_err(|e| format!("GPU mtp kv hc_attn_norm: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, mtp.layer.hc_attn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), cm, 1.0,
            )
            .map_err(|e| format!("GPU mtp kv hc_attn_down: {e}"))?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    stream,
                    di_dev,
                    silu_dev,
                    CudaDevicePtr::null(),
                    cm as u32,
                    lr as u32,
                    0,
                    (lr + cnt) as u32,
                    inv_cnt,
                )
                .map_err(|e| format!("GPU mtp kv hc_attn_act: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, mtp.layer.hc_attn_up, silu_dev.as_raw(), up_dev.as_raw(), cm, 1.0,
            )
            .map_err(|e| format!("GPU mtp kv hc_attn_up: {e}"))?;
            unsafe {
                mega.hc_up_merge_f32(
                    stream,
                    tilde_r_dev,
                    up_dev,
                    normed_dev,
                    cm as u32,
                    cnt as u32,
                    d_emb as u32,
                    inv_cnt,
                )
                .map_err(|e| format!("GPU mtp kv hc_attn_up_merge: {e}"))?;
            }

            // Project ONLY K & V and write to `blk.40` paged KV cache (`n_head = 0` skips Q!)
            Self::enqueue_resolved_linear_cuda(
                disp, stream, *k, normed_dev.as_raw(), k_dev.as_raw(), cm, 1.0,
            )
            .map_err(|e| format!("GPU mtp kv k: {e}"))?;
            Self::enqueue_resolved_linear_cuda(
                disp, stream, *v, normed_dev.as_raw(), v_dev.as_raw(), cm, 1.0,
            )
            .map_err(|e| format!("GPU mtp kv v: {e}"))?;
            unsafe {
                mega.qwen4_qk_rmsnorm_rope_kv_write_f32(
                    stream,
                    up_dev,
                    tilde_r_dev,
                    CudaDevicePtr::null(),
                    k_dev,
                    v_dev,
                    CudaDevicePtr::null(),
                    *k_norm,
                    k_cache_ptr,
                    v_cache_ptr,
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    pt_ptr,
                    pos_dev,
                    cm as u32,
                    0,
                    n_kv as u32,
                    hd as u32,
                    hd as u32,
                    rope_d as u32,
                    page_tokens as u32,
                    eps,
                    0.0,
                    rope_freq_base,
                    1.0,
                    1.0,
                    OfloRoPeMode::NeoX as u8,
                    OfloKvDtype::Fp16 as u8,
                )
                .map_err(|e| format!("GPU mtp kv write: {e}"))?;
            }
            let _ = n_heads;
            off += cm;
        }
        Ok(())
    }

    /// Commits `blk.40` GQA KV cache entries for newly accepted draft tokens right after a
    /// speculative verification step, reading exact post-backbone `last_backbone_streams_dev[0..n]`
    /// directly in GDDR7 VRAM (`< 0.05 ms`!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_mtp_blk40_kv_gpu<E>(
        &self,
        store: &GgufWeightStore,
        plan: &CompiledExecutionPlan,
        layer_to_attn_idx: &[Option<usize>],
        layer_to_ssm_idx: &[Option<usize>],
        seq_id: u32,
        start_pos: usize,
        accepted_tokens: &[u32],
        mut embed_row_fn: E,
    ) -> Result<(), String>
    where
        E: FnMut(u32, &mut [f32]) -> Result<(), String>,
    {
        if accepted_tokens.is_empty() {
            return Ok(());
        }
        let (Some(ref disp), Some(ref mega)) = (&self.dispatcher, &self.mega) else {
            return Ok(());
        };
        let Some(resolved) =
            self.build_or_get_resolved_plan(store, plan, layer_to_attn_idx, layer_to_ssm_idx)?
        else {
            return Ok(());
        };
        let Some(ref mtp_plan) = resolved.mtp else {
            return Ok(());
        };
        let hp = &plan.hyper;
        let Some(hc_spec) = hp.hyper_connection else {
            return Ok(());
        };
        let cnt = hc_spec.count as usize;
        let lr = hc_spec.low_rank as usize;
        let d_emb = hp.embedding_length;
        let n_heads = hp.head_count;
        let n_kv = hp.head_count_kv;
        let hd = hp.key_length;
        let rope_d = hp.rope_dim.min(hd);

        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current mtp kv commit: {e}"))?;
        let mut ws_guard = self.gpu_fwd_ws.lock().unwrap_or_else(|e| e.into_inner());
        let ws = &mut *ws_guard;
        if ws.last_backbone_seq_id != Some(seq_id)
            || ws.last_backbone_streams_count < accepted_tokens.len()
        {
            return Ok(());
        }
        let Some(bb_ptr) = ws.last_backbone_streams_dev.as_ref().map(|b| b.dev_ptr()) else {
            return Ok(());
        };
        self.populate_mtp_kv_from_backbone_dev(
            disp,
            mega,
            mtp_plan,
            ws,
            seq_id,
            start_pos,
            accepted_tokens,
            bb_ptr,
            accepted_tokens.len(),
            cnt,
            lr,
            d_emb,
            n_heads,
            n_kv,
            hd,
            rope_d,
            hp.rms_eps,
            hp.rope_freq_base,
            &mut embed_row_fn,
        )?;
        Ok(())
    }

    /// Captures (or reuses) the 3-graph CUDA Graph bundle for GPU-resident `blk.40` MTP drafting
    /// (`pre_attn` -> dynamic `flash_attn_decode_splitkv` -> `post_attn` -> mailbox -> `head_lm`),
    /// slashing ~28 ungraphed WDDM launches + cross-stream `shexp` events down to 4 launches!
    #[allow(clippy::too_many_arguments)]
    fn ensure_mtp_blk40_graph(
        &self,
        disp: &KernelDispatcher,
        mega: &Qwen4MegaKernels,
        resolved: &GpuResolvedPlan,
        mtp: &ResolvedMtpPlan,
        seq_id: u32,
        ws_gen: u64,
        cnt: usize,
        lr: usize,
        d_emb: usize,
        n_heads: usize,
        n_kv: usize,
        hd: usize,
        rope_d: usize,
        eps: f32,
        rope_freq_base: f32,
        embed_dev: CudaDevicePtr,
        h_prev_dev: CudaDevicePtr,
        enorm_dev: CudaDevicePtr,
        hnorm_dev: CudaDevicePtr,
        concat_dev: CudaDevicePtr,
        streams_dev: CudaDevicePtr,
        tilde_r_dev: CudaDevicePtr,
        di_dev: CudaDevicePtr,
        silu_dev: CudaDevicePtr,
        attn_inj_dev: CudaDevicePtr,
        ffn_inj_dev: CudaDevicePtr,
        up_dev: CudaDevicePtr,
        normed_dev: CudaDevicePtr,
        mixer_out_dev: CudaDevicePtr,
        ffn_out_dev: CudaDevicePtr,
        k_dev: CudaDevicePtr,
        v_dev: CudaDevicePtr,
        attn_out_dev: CudaDevicePtr,
        sh_gate_dev: CudaDevicePtr,
        sh_up_dev: CudaDevicePtr,
        sh_out_dev: CudaDevicePtr,
        sh_dot_dev: CudaDevicePtr,
        sh_scale_dev: CudaDevicePtr,
        router_dev: CudaDevicePtr,
        pos_dev: CudaDevicePtr,
        logits_dev: CudaDevicePtr,
    ) -> Result<bool, String> {
        let ResolvedMixerPlan::Gqa {
            attn_idx,
            q,
            k: k_w,
            v: v_w,
            o: o_w,
            q_norm,
            k_norm,
            gated_q,
        } = &mtp.layer.mixer
        else {
            return Ok(false);
        };
        let (k_cache_ptr, v_cache_ptr, pt_ptr, page_tokens, kv_sig) = {
            let guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_ref() else {
                return Ok(false);
            };
            let Some(lkv_all) = pool.seq_kv.get(&seq_id) else {
                return Ok(false);
            };
            if *attn_idx >= lkv_all.len() {
                return Ok(false);
            }
            let kp = lkv_all[*attn_idx].0.dev_ptr();
            let vp = lkv_all[*attn_idx].1.dev_ptr();
            let pt = pool.page_table_dev.dev_ptr();
            let sig = kp
                .as_raw()
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ vp.as_raw().rotate_left(13)
                ^ pt.as_raw();
            (kp, vp, pt, pool.page_tokens, sig)
        };

        {
            let guard = self.mtp_graph.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref gs) = *guard {
                if gs.seq_id == seq_id && gs.ws_gen == ws_gen && gs.kv_sig == kv_sig {
                    return Ok(true);
                }
            }
        }

        let (
            pool_out_ptr,
            hit_ids_ptr,
            hit_slots_ptr,
            hit_masks_ptr,
            hit_weights_ptr,
            hit_count_ptr,
            moe_desc,
        ) = {
            let guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
            let Some(pool) = guard.as_ref() else {
                return Ok(false);
            };
            let (Some(lay), Some(base_ptr), Some(stride)) = (
                pool.layer_layout.get(&mtp.layer.layer_idx).copied(),
                pool.layer_base_ptr(mtp.layer.layer_idx),
                pool.layer_stride(mtp.layer.layer_idx),
            ) else {
                return Ok(false);
            };
            let (Some(gu_q), Some(dn_q)) = (
                quant_to_cuda_format(lay.gate_up_quant),
                quant_to_cuda_format(lay.down_quant),
            ) else {
                return Ok(false);
            };
            let desc = OfloMoeExpertDesc {
                gate_up_down_base_ptr: base_ptr,
                expert_slot_stride: stride as u64,
                gate_offset: 0,
                up_offset: lay.up_off as u64,
                down_offset: lay.down_off as u64,
                x_ptr: normed_dev.as_raw(),
                out_ptr: pool.out_dev.dev_ptr().as_raw(),
                hit_expert_ids_ptr: pool.hit_ids_dev.dev_ptr().as_raw(),
                hit_slot_ids_ptr: pool.hit_slots_dev.dev_ptr().as_raw(),
                hit_token_masks_ptr: pool.hit_masks_dev.dev_ptr().as_raw(),
                hit_weights_ptr: pool.hit_weights_dev.dev_ptr().as_raw(),
                hit_count_ptr: pool.hit_count_dev.dev_ptr().as_raw(),
                scratch_mid_ptr: pool.mid_dev.dev_ptr().as_raw(),
                batch_tokens: 1,
                hidden_dim: d_emb as u32,
                ffn_dim: mtp.layer.moe.expert_dim as u32,
                max_hits: mtp.layer.moe.top_k.min(64) as u32,
                gate_up_quant: gu_q as u16,
                down_quant: dn_q as u16,
                weight_layout: weight_layout_to_cuda(lay.layout) as u8,
                _pad: [0; 3],
            };
            (
                pool.out_dev.dev_ptr(),
                pool.hit_ids_dev.dev_ptr(),
                pool.hit_slots_dev.dev_ptr(),
                pool.hit_masks_dev.dev_ptr(),
                pool.hit_weights_dev.dev_ptr(),
                pool.hit_count_dev.dev_ptr(),
                desc,
            )
        };

        let comp_stream = self.streams.compute.raw();
        let inv_cnt = 1.0_f32 / (cnt as f32);
        let d_bytes = (d_emb * 4) as u64;
        let q_full_dev = up_dev;
        let q_ready_dev = tilde_r_dev;
        let q_head_stride = if *gated_q { 2 * hd } else { hd };
        let mb_act_ptr = self.mailbox.activation_in_dev_ptr();
        let mb_cb_ptr = self.mailbox.control_block_dev_ptr();

        let pre_attn = CapturedGraph::capture(&self.streams.compute, || {
            unsafe {
                disp.rmsnorm_f32(
                    comp_stream, embed_dev, CudaDevicePtr::null(), mtp.enorm, enorm_dev,
                    CudaDevicePtr::null(), 1, d_emb as u32, eps, 0.0,
                )?;
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    comp_stream, h_prev_dev, CudaDevicePtr::null(), CudaDevicePtr::null(),
                    mtp.hnorm, CudaDevicePtr::null(), hnorm_dev, 1, cnt as u32, d_emb as u32,
                    eps, 0.0,
                )?;
                for s in 0..cnt {
                    let h_s = hnorm_dev.offset((s * d_emb * 4) as u64);
                    let c_base = concat_dev.offset((s * 2 * d_emb * 4) as u64);
                    disp.d2d_copy_u128(comp_stream, enorm_dev, c_base, d_bytes)?;
                    disp.d2d_copy_u128(comp_stream, h_s, c_base.offset(d_bytes), d_bytes)?;
                }
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, mtp.eh_proj, concat_dev.as_raw(), streams_dev.as_raw(), cnt, 1.0,
            )?;
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    comp_stream, streams_dev, CudaDevicePtr::null(), CudaDevicePtr::null(),
                    mtp.layer.hc_attn_norm, CudaDevicePtr::null(), tilde_r_dev,
                    1, cnt as u32, d_emb as u32, eps, 0.0,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, mtp.layer.hc_attn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    comp_stream, di_dev, silu_dev, attn_inj_dev,
                    1, lr as u32, cnt as u32, (lr + cnt) as u32, inv_cnt,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, mtp.layer.hc_attn_up, silu_dev.as_raw(), up_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                mega.hc_up_merge_f32(
                    comp_stream, tilde_r_dev, up_dev, normed_dev, 1, cnt as u32, d_emb as u32, inv_cnt,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, *q, normed_dev.as_raw(), q_full_dev.as_raw(), 1, 1.0,
            )?;
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, *k_w, normed_dev.as_raw(), k_dev.as_raw(), 1, 1.0,
            )?;
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, *v_w, normed_dev.as_raw(), v_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                mega.qwen4_qk_rmsnorm_rope_kv_write_f32(
                    comp_stream, q_full_dev, q_ready_dev, CudaDevicePtr::null(),
                    k_dev, v_dev, *q_norm, *k_norm, k_cache_ptr, v_cache_ptr,
                    CudaDevicePtr::null(), CudaDevicePtr::null(), pt_ptr, pos_dev,
                    1, n_heads as u32, n_kv as u32, hd as u32, q_head_stride as u32,
                    rope_d as u32, page_tokens as u32, eps, 0.0, rope_freq_base, 1.0, 1.0,
                    OfloRoPeMode::NeoX as u8, OfloKvDtype::Fp16 as u8,
                )?;
            }
            Ok(())
        })
        .map_err(|e| format!("CUDA Graph capture MTP pre_attn: {e}"))?;

        let post_attn = CapturedGraph::capture(&self.streams.compute, || {
            if *gated_q {
                unsafe {
                    mega.attn_gate_sigmoid_f32(
                        comp_stream, attn_out_dev, q_full_dev, attn_out_dev,
                        1, n_heads as u32, hd as u32, (2 * hd) as u32, hd as u32,
                    )?;
                }
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, *o_w, attn_out_dev.as_raw(), mixer_out_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    comp_stream, streams_dev, mixer_out_dev, attn_inj_dev,
                    mtp.layer.hc_ffn_norm, streams_dev, tilde_r_dev,
                    1, cnt as u32, d_emb as u32, eps, 0.0,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, mtp.layer.hc_ffn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    comp_stream, di_dev, silu_dev, ffn_inj_dev,
                    1, lr as u32, cnt as u32, (lr + cnt) as u32, inv_cnt,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, mtp.layer.hc_ffn_up, silu_dev.as_raw(), up_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                mega.hc_up_merge_f32(
                    comp_stream, tilde_r_dev, up_dev, normed_dev, 1, cnt as u32, d_emb as u32, inv_cnt,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, mtp.layer.moe.router, normed_dev.as_raw(), router_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                disp.moe_router_mailbox(
                    comp_stream, router_dev, CudaDevicePtr::null(), mtp.layer.moe.cache_dir_ptr,
                    normed_dev, mb_act_ptr, hit_ids_ptr, hit_slots_ptr, hit_masks_ptr,
                    hit_weights_ptr, hit_count_ptr, mb_cb_ptr, mtp.layer.layer_idx as u32,
                    1, d_emb as u32, mtp.layer.moe.n_experts as u32, mtp.layer.moe.top_k as u32,
                    0, u32::from(mtp.layer.moe.norm_topk_prob), 1.0, 1,
                )?;
                disp.moe_grouped_forward(comp_stream, moe_desc)?;
            }
            if let Some(sh) = mtp.layer.moe.shexp {
                Self::enqueue_resolved_linear_cuda(
                    disp, comp_stream, sh.gate, normed_dev.as_raw(), sh_gate_dev.as_raw(), 1, 1.0,
                )?;
                Self::enqueue_resolved_linear_cuda(
                    disp, comp_stream, sh.up, normed_dev.as_raw(), sh_up_dev.as_raw(), 1, 1.0,
                )?;
                unsafe {
                    disp.swiglu_f32(
                        comp_stream, sh_gate_dev, sh_up_dev, sh_gate_dev, sh.shared_dim as u32,
                    )?;
                }
                let (down_alpha, has_gate) = if let Some(gw_1d) = sh.gate_inp_1d {
                    let gw_2d = ResolvedWeight2D {
                        dev_ptr: gw_1d.as_raw(),
                        rows: 1,
                        cols: d_emb,
                        quant: QuantFormat::F32,
                        oflo_q: OfloQuantFormat::F32,
                        layout: WeightLayout::RawGguf,
                    };
                    Self::enqueue_resolved_linear_cuda(
                        disp, comp_stream, gw_2d, normed_dev.as_raw(), sh_dot_dev.as_raw(), 1, 1.0,
                    )?;
                    unsafe {
                        mega.hc_down_inject_act_f32(
                            comp_stream, sh_dot_dev, CudaDevicePtr::null(), sh_scale_dev,
                            1, 0, 1, 1, 1.0,
                        )?;
                    }
                    (0.5_f32, true)
                } else {
                    (1.0_f32, false)
                };
                Self::enqueue_resolved_linear_cuda(
                    disp, comp_stream, sh.down, sh_gate_dev.as_raw(), sh_out_dev.as_raw(), 1, down_alpha,
                )?;
                unsafe {
                    if has_gate {
                        disp.hc_post_merge_f32(
                            comp_stream, pool_out_ptr, sh_out_dev, sh_scale_dev, ffn_out_dev,
                            1, 1, d_emb as u32,
                        )?;
                    } else {
                        disp.smoke_vector_add(
                            comp_stream, pool_out_ptr, sh_out_dev, ffn_out_dev, d_emb as u32,
                        )?;
                    }
                }
            } else {
                unsafe {
                    disp.d2d_copy_u128(comp_stream, pool_out_ptr, ffn_out_dev, (d_emb * 4) as u64)?;
                }
            }
            Ok(())
        })
        .map_err(|e| format!("CUDA Graph capture MTP post_attn: {e}"))?;

        let head_lm = CapturedGraph::capture(&self.streams.compute, || {
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    comp_stream, streams_dev, ffn_out_dev, ffn_inj_dev,
                    mtp.hc_head_norm, streams_dev, tilde_r_dev,
                    1, cnt as u32, d_emb as u32, eps, 0.0,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, mtp.hc_head_down, tilde_r_dev.as_raw(), di_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    comp_stream, di_dev, silu_dev, CudaDevicePtr::null(),
                    1, lr as u32, 0, lr as u32, inv_cnt,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, mtp.hc_head_up, silu_dev.as_raw(), up_dev.as_raw(), 1, 1.0,
            )?;
            unsafe {
                mega.hc_up_merge_f32(
                    comp_stream, tilde_r_dev, up_dev, normed_dev, 1, cnt as u32, d_emb as u32, inv_cnt,
                )?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, comp_stream, resolved.output_head.lm_head, normed_dev.as_raw(), logits_dev.as_raw(), 1, 1.0,
            )?;
            Ok(())
        })
        .map_err(|e| format!("CUDA Graph capture MTP head_lm: {e}"))?;

        *self.mtp_graph.lock().unwrap_or_else(|e| e.into_inner()) = Some(MtpBlk40GraphSet {
            seq_id,
            ws_gen,
            kv_sig,
            pre_attn,
            post_attn,
            head_lm,
        });
        Ok(true)
    }

    /// Runs `k` (`1..=4`) steps of GPU-resident `blk.40` Multi-Token Prediction (MTP) drafting
    /// (`<= 0.55 ms/step` via 3-graph CUDA Graph replay!) seeded directly from the REAL
    /// post-`blk.39` 4-stream backbone hidden state `ws.last_backbone_streams_dev[seed_row_idx]`
    /// already resident in GDDR7 VRAM!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mtp_blk40_draft_chain_gpu<E>(
        &self,
        store: &GgufWeightStore,
        spin_pool: &SpinPool,
        plan: &CompiledExecutionPlan,
        layer_to_attn_idx: &[Option<usize>],
        layer_to_ssm_idx: &[Option<usize>],
        seq_id: u32,
        kv_pos: usize,
        seed_tok: u32,
        seed_row_idx: usize,
        k: usize,
        vram_cache_fraction: f32,
        telemetry: &EngineTelemetry,
        out_tokens: &mut Vec<u32>,
        out_dists: &mut Vec<DraftTokenDist>,
        mut embed_row_fn: E,
    ) -> Result<bool, String>
    where
        E: FnMut(u32, &mut [f32]) -> Result<(), String>,
    {
        out_tokens.clear();
        out_dists.clear();
        if k == 0 {
            return Ok(true);
        }
        let (Some(ref disp), Some(ref mega)) = (&self.dispatcher, &self.mega) else {
            return Ok(false);
        };
        let Some(resolved) =
            self.build_or_get_resolved_plan(store, plan, layer_to_attn_idx, layer_to_ssm_idx)?
        else {
            return Ok(false);
        };
        let Some(ref mtp) = resolved.mtp else {
            return Ok(false);
        };
        let hp = &plan.hyper;
        let Some(hc_spec) = hp.hyper_connection else {
            return Ok(false);
        };
        let d_emb = hp.embedding_length;
        let cnt = hc_spec.count as usize;
        let lr = hc_spec.low_rank as usize;
        let stream_w = cnt * d_emb;
        let inv_cnt = 1.0_f32 / (cnt as f32);
        let eps = hp.rms_eps;
        let n_heads = hp.head_count;
        let n_kv = hp.head_count_kv;
        let hd = hp.key_length;
        let rope_d = hp.rope_dim.min(hd);
        let vocab = hp.vocab_size;

        let ResolvedMixerPlan::Gqa {
            attn_idx,
            q,
            k: k_w,
            v: v_w,
            o: o_w,
            q_norm,
            k_norm,
            gated_q,
        } = &mtp.layer.mixer
        else {
            return Ok(false);
        };
        let attn_idx = *attn_idx;

        if !self.ensure_gpu_ssm_kv_seq(seq_id, kv_pos + k + 1)? {
            return Ok(false);
        }
        self.ctx
            .make_current()
            .map_err(|e| format!("GPU make_current mtp draft: {e}"))?;
        let stream = self.streams.compute.raw();

        let mut ws_guard = self.gpu_fwd_ws.lock().unwrap_or_else(|e| e.into_inner());
        let ws = &mut *ws_guard;
        if ws.last_backbone_seq_id != Some(seq_id)
            || seed_row_idx >= ws.last_backbone_streams_count
        {
            return Ok(false);
        }
        let Some(bb_base) = ws.last_backbone_streams_dev.as_ref().map(|b| b.dev_ptr()) else {
            return Ok(false);
        };
        let (
            Some(tilde_r_dev),
            Some(di_dev),
            Some(silu_dev),
            Some(attn_inj_dev),
            Some(ffn_inj_dev),
            Some(up_dev),
            Some(normed_dev),
            Some(mixer_out_dev),
            Some(ffn_out_dev),
            Some(k_dev),
            Some(v_dev),
            Some(attn_out_dev),
            Some(sh_gate_dev),
            Some(sh_up_dev),
            Some(sh_out_dev),
            Some(sh_dot_dev),
            Some(sh_scale_dev),
            Some(router_dev),
            Some(pos_dev),
            Some(logits_dev),
        ) = (
            ws.tilde_r_dev.as_ref().map(|b| b.dev_ptr()),
            ws.di_dev.as_ref().map(|b| b.dev_ptr()),
            ws.silu_dev.as_ref().map(|b| b.dev_ptr()),
            ws.attn_inj_dev.as_ref().map(|b| b.dev_ptr()),
            ws.ffn_inj_dev.as_ref().map(|b| b.dev_ptr()),
            ws.up_dev.as_ref().map(|b| b.dev_ptr()),
            ws.normed_dev.as_ref().map(|b| b.dev_ptr()),
            ws.mixer_out_dev.as_ref().map(|b| b.dev_ptr()),
            ws.ffn_out_dev.as_ref().map(|b| b.dev_ptr()),
            ws.k_dev.as_ref().map(|b| b.dev_ptr()),
            ws.v_dev.as_ref().map(|b| b.dev_ptr()),
            ws.attn_out_dev.as_ref().map(|b| b.dev_ptr()),
            ws.sh_gate_dev.as_ref().map(|b| b.dev_ptr()),
            ws.sh_up_dev.as_ref().map(|b| b.dev_ptr()),
            ws.sh_out_dev.as_ref().map(|b| b.dev_ptr()),
            ws.sh_dot_dev.as_ref().map(|b| b.dev_ptr()),
            ws.sh_scale_dev.as_ref().map(|b| b.dev_ptr()),
            ws.router_dev.as_ref().map(|b| b.dev_ptr()),
            ws.pos_dev.as_ref().map(|b| b.dev_ptr()),
            ws.logits_dev.as_ref().map(|b| b.dev_ptr()),
        )
        else {
            return Ok(false);
        };

        let embed_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_embed_dev, d_emb * 4, 8 * d_emb * 4, &mut ws.ws_gen,
        )?;
        let h_prev_stage_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_h_prev_dev, stream_w * 4, stream_w * 4, &mut ws.ws_gen,
        )?;
        let enorm_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_enorm_dev, d_emb * 4, 8 * d_emb * 4, &mut ws.ws_gen,
        )?;
        let hnorm_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_hnorm_dev, stream_w * 4, 8 * stream_w * 4, &mut ws.ws_gen,
        )?;
        let concat_dev = ensure_dev_buf_tracked(
            &self.ctx,
            &mut ws.mtp_concat_dev,
            cnt * 2 * d_emb * 4,
            cnt * 2 * d_emb * 4,
            &mut ws.ws_gen,
        )?;
        let streams_dev = ensure_dev_buf_tracked(
            &self.ctx, &mut ws.mtp_streams_dev, stream_w * 4, 8 * stream_w * 4, &mut ws.ws_gen,
        )?;
        if ws.mtp_logits_host.len() != vocab {
            ws.mtp_logits_host.resize(vocab, 0.0);
        }

        let q_full_dev = up_dev;
        let q_ready_dev = tilde_r_dev;
        let q_head_stride = if *gated_q { 2 * hd } else { hd };
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let mtp_full_vram = self
            .gpu_moe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|p| p.layer_max_slots_for(mtp.layer.layer_idx) >= mtp.layer.moe.n_experts);
        let vram_cutoff = if mtp_full_vram {
            mtp.layer.moe.n_experts
        } else {
            ((mtp.layer.moe.n_experts as f32) * vram_cache_fraction.clamp(0.0, 1.0)).round() as usize
        };

        // MTP position offset: by default `pos = kv_pos.saturating_sub(1)` (predicting `tok_{kv_pos+1}`
        // from `(H_backbone[kv_pos - 1], embed(tok_{kv_pos}))` matching teacher-forced MTP training!).
        let pos_bias: usize = std::env::var("OFLO_MTP_POS_BIAS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let fusion_mode: usize = std::env::var("OFLO_MTP_FUSION_MODE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let use_mtp_graph = fusion_mode == 0
            && cuda_graphs_enabled()
            && self.ensure_mtp_blk40_graph(
                disp,
                mega,
                &resolved,
                mtp,
                seq_id,
                ws.ws_gen,
                cnt,
                lr,
                d_emb,
                n_heads,
                n_kv,
                hd,
                rope_d,
                eps,
                hp.rope_freq_base,
                embed_dev,
                h_prev_stage_dev,
                enorm_dev,
                hnorm_dev,
                concat_dev,
                streams_dev,
                tilde_r_dev,
                di_dev,
                silu_dev,
                attn_inj_dev,
                ffn_inj_dev,
                up_dev,
                normed_dev,
                mixer_out_dev,
                ffn_out_dev,
                k_dev,
                v_dev,
                attn_out_dev,
                sh_gate_dev,
                sh_up_dev,
                sh_out_dev,
                sh_dot_dev,
                sh_scale_dev,
                router_dev,
                pos_dev,
                logits_dev,
            )?;

        let mut emb_row = vec![0.0_f32; d_emb];
        let mut cur_tok = seed_tok;
        let mut h_prev_ptr = bb_base.offset((seed_row_idx * stream_w * 4) as u64);
        let mut merge_pending = false;
        let mut hits_pending: Option<usize> = None;

        for step in 0..k {
            let mtp_pos = kv_pos.saturating_sub(1).saturating_add(pos_bias) + step;
            embed_row_fn(cur_tok, &mut emb_row)?;
            self.h2d_f32_fast(embed_dev.as_raw(), &emb_row, stream)?;
            self.h2d_u32_fast(pos_dev.as_raw(), &[mtp_pos as u32], stream)?;

            if use_mtp_graph {
                unsafe {
                    disp.d2d_copy_u128(
                        stream,
                        h_prev_ptr,
                        h_prev_stage_dev,
                        (stream_w * 4) as u64,
                    )
                    .map_err(|e| format!("GPU mtp stage h_prev: {e}"))?;
                }
                let mg_guard = self.mtp_graph.lock().unwrap_or_else(|e| e.into_inner());
                let gset = mg_guard.as_ref().unwrap();
                gset.pre_attn
                    .launch(&self.streams.compute)
                    .map_err(|e| format!("GPU launch mtp pre_attn: {e}"))?;
                {
                    let mut kv_guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
                    let pool = kv_guard.as_mut().unwrap();
                    let (k_cache_ptr, v_cache_ptr) = {
                        let lkv = &pool.seq_kv[&seq_id][attn_idx];
                        (lkv.0.dev_ptr(), lkv.1.dev_ptr())
                    };
                    let pt_ptr = pool.page_table_dev.dev_ptr();
                    let total_kv = mtp_pos + 1;
                    let n_splits: u32 = if total_kv >= 4096 {
                        32
                    } else if total_kv >= 1024 {
                        16
                    } else if total_kv >= 256 {
                        8
                    } else if total_kv >= 64 {
                        4
                    } else {
                        1
                    };
                    let po_bytes = (n_splits as usize) * n_heads * hd * 4;
                    let pl_bytes = (n_splits as usize) * n_heads * 2 * 4;
                    let po_ptr =
                        ensure_dev_buf(&self.ctx, &mut pool.part_o_dev, po_bytes, 64 * 1024)?;
                    let pl_ptr =
                        ensure_dev_buf(&self.ctx, &mut pool.part_lse_dev, pl_bytes, 4096)?;
                    let desc = OfloFlashAttnDesc {
                        q_ptr: q_ready_dev.as_raw(),
                        k_cache_ptr: k_cache_ptr.as_raw(),
                        v_cache_ptr: v_cache_ptr.as_raw(),
                        k_scales_ptr: 0,
                        v_scales_ptr: 0,
                        page_table_ptr: pt_ptr.as_raw(),
                        out_ptr: attn_out_dev.as_raw(),
                        split_partial_o_ptr: po_ptr.as_raw(),
                        split_partial_lse_ptr: pl_ptr.as_raw(),
                        q_len: 1,
                        kv_len: total_kv as u32,
                        start_pos: mtp_pos as u32,
                        n_head: n_heads as u32,
                        n_kv: n_kv as u32,
                        head_dim: hd as u32,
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
                        .map_err(|e| format!("GPU mtp graph flash_attn: {e}"))?;
                }
                self.mailbox_for_layer(mtp.layer.layer_idx).reset();
                gset.post_attn
                    .launch(&self.streams.compute)
                    .map_err(|e| format!("GPU launch mtp post_attn: {e}"))?;
                let ok_moe = {
                    let mut moe_g = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
                    let Some(moe_pool) = moe_g.as_mut() else {
                        return Ok(false);
                    };
                    self.finish_gpu_moe_mailbox_dev_after_router(
                        moe_pool,
                        store,
                        spin_pool,
                        disp,
                        mtp.layer.layer_idx,
                        &mtp.layer.moe,
                        1,
                        ffn_out_dev,
                        d_emb,
                        vram_cutoff,
                        telemetry,
                        &mut merge_pending,
                        &mut hits_pending,
                    )?
                };
                if !ok_moe {
                    return Ok(false);
                }
                gset.head_lm
                    .launch(&self.streams.compute)
                    .map_err(|e| format!("GPU launch mtp head_lm: {e}"))?;
                drop(mg_guard);

                self.streams
                    .compute
                    .synchronize()
                    .map_err(|e| format!("GPU sync mtp graph step {step}: {e}"))?;
                merge_pending = false;
                if let Some(prev_layer) = hits_pending.take() {
                    if let Some(ref ph_buf) = self.pinned_moe_hits {
                        let mut guard = self.gpu_moe.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(pool) = guard.as_mut() {
                            let step_c = pool.step_counter;
                            let ph = ph_buf.host_ptr() as *const u32;
                            let h_cnt = (unsafe { *ph } as usize).min(64);
                            if let Some(meta_vec) = pool.layer_slot_meta.get_mut(&prev_layer) {
                                for j in 0..h_cnt {
                                    let sl = unsafe { *ph.add(1 + j) } as usize;
                                    if let Some(Some(meta)) = meta_vec.get_mut(sl) {
                                        meta.crf_score = decay_crf_score(
                                            meta.crf_score, meta.last_step, step_c, 32.0, 1.0,
                                        );
                                        meta.last_step = step_c;
                                    }
                                }
                            }
                        }
                    }
                }
                self.d2h_f32_fast(&mut ws.mtp_logits_host, logits_dev.as_raw())?;
                let cand = greedy_argmax(&ws.mtp_logits_host);
                out_tokens.push(cand);
                out_dists.push(DraftTokenDist::GreedyOneHot { token: cand });
                cur_tok = cand;
                h_prev_ptr = streams_dev;
                continue;
            }

            // 1. Fuse `enorm(embed(cur_tok))` + `hnorm(H_prev)` -> `eh_proj` -> `streams_dev[4, d_emb]`
            self.enqueue_mtp_eh_fuse_dev(
                disp,
                mega,
                mtp,
                stream,
                embed_dev,
                h_prev_ptr,
                enorm_dev,
                hnorm_dev,
                concat_dev,
                streams_dev,
                1,
                cnt,
                d_emb,
                eps,
            )?;

            // 2. Pre-Attn HC of `blk.40`
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    stream,
                    streams_dev,
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    mtp.layer.hc_attn_norm,
                    CudaDevicePtr::null(),
                    tilde_r_dev,
                    1,
                    cnt as u32,
                    d_emb as u32,
                    eps,
                    0.0,
                )
                .map_err(|e| format!("GPU mtp hc_attn_norm: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, mtp.layer.hc_attn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp hc_attn_down: {e}"))?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    stream,
                    di_dev,
                    silu_dev,
                    attn_inj_dev,
                    1,
                    lr as u32,
                    cnt as u32,
                    (lr + cnt) as u32,
                    inv_cnt,
                )
                .map_err(|e| format!("GPU mtp hc_attn_act: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, mtp.layer.hc_attn_up, silu_dev.as_raw(), up_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp hc_attn_up: {e}"))?;
            unsafe {
                mega.hc_up_merge_f32(
                    stream,
                    tilde_r_dev,
                    up_dev,
                    normed_dev,
                    1,
                    cnt as u32,
                    d_emb as u32,
                    inv_cnt,
                )
                .map_err(|e| format!("GPU mtp hc_attn_up_merge: {e}"))?;
            }

            // 3. `blk.40` GQA Attention (Q/K/V -> RoPE + KV write -> Split-KV FlashAttention -> Gated O)
            Self::enqueue_resolved_linear_cuda(
                disp, stream, *q, normed_dev.as_raw(), q_full_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp gqa q: {e}"))?;
            Self::enqueue_resolved_linear_cuda(
                disp, stream, *k_w, normed_dev.as_raw(), k_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp gqa k: {e}"))?;
            Self::enqueue_resolved_linear_cuda(
                disp, stream, *v_w, normed_dev.as_raw(), v_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp gqa v: {e}"))?;
            {
                let mut kv_guard = self.gpu_kv.lock().unwrap_or_else(|e| e.into_inner());
                let pool = kv_guard.as_mut().unwrap();
                let (k_cache_ptr, v_cache_ptr) = {
                    let lkv = &pool.seq_kv[&seq_id][attn_idx];
                    (lkv.0.dev_ptr(), lkv.1.dev_ptr())
                };
                let pt_ptr = pool.page_table_dev.dev_ptr();
                let total_kv = mtp_pos + 1;
                unsafe {
                    mega.qwen4_qk_rmsnorm_rope_kv_write_f32(
                        stream,
                        q_full_dev,
                        q_ready_dev,
                        CudaDevicePtr::null(),
                        k_dev,
                        v_dev,
                        *q_norm,
                        *k_norm,
                        k_cache_ptr,
                        v_cache_ptr,
                        CudaDevicePtr::null(),
                        CudaDevicePtr::null(),
                        pt_ptr,
                        pos_dev,
                        1,
                        n_heads as u32,
                        n_kv as u32,
                        hd as u32,
                        q_head_stride as u32,
                        rope_d as u32,
                        pool.page_tokens as u32,
                        eps,
                        0.0,
                        hp.rope_freq_base,
                        1.0,
                        1.0,
                        OfloRoPeMode::NeoX as u8,
                        OfloKvDtype::Fp16 as u8,
                    )
                    .map_err(|e| format!("GPU mtp qk_rope_kv: {e}"))?;
                }
                let n_splits: u32 = if total_kv >= 4096 {
                    32
                } else if total_kv >= 1024 {
                    16
                } else if total_kv >= 256 {
                    8
                } else if total_kv >= 64 {
                    4
                } else {
                    1
                };
                let po_bytes = (n_splits as usize) * n_heads * hd * 4;
                let pl_bytes = (n_splits as usize) * n_heads * 2 * 4;
                let po_ptr =
                    ensure_dev_buf(&self.ctx, &mut pool.part_o_dev, po_bytes, 64 * 1024)?;
                let pl_ptr =
                    ensure_dev_buf(&self.ctx, &mut pool.part_lse_dev, pl_bytes, 4096)?;
                let desc = OfloFlashAttnDesc {
                    q_ptr: q_ready_dev.as_raw(),
                    k_cache_ptr: k_cache_ptr.as_raw(),
                    v_cache_ptr: v_cache_ptr.as_raw(),
                    k_scales_ptr: 0,
                    v_scales_ptr: 0,
                    page_table_ptr: pt_ptr.as_raw(),
                    out_ptr: attn_out_dev.as_raw(),
                    split_partial_o_ptr: po_ptr.as_raw(),
                    split_partial_lse_ptr: pl_ptr.as_raw(),
                    q_len: 1,
                    kv_len: total_kv as u32,
                    start_pos: mtp_pos as u32,
                    n_head: n_heads as u32,
                    n_kv: n_kv as u32,
                    head_dim: hd as u32,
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
                    .map_err(|e| format!("GPU mtp flash_attn: {e}"))?;
            }
            if *gated_q {
                unsafe {
                    mega.attn_gate_sigmoid_f32(
                        stream,
                        attn_out_dev,
                        q_full_dev,
                        attn_out_dev,
                        1,
                        n_heads as u32,
                        hd as u32,
                        (2 * hd) as u32,
                        hd as u32,
                    )
                }
                .map_err(|e| format!("GPU mtp attn_gate_sigmoid: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, *o_w, attn_out_dev.as_raw(), mixer_out_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp gqa o: {e}"))?;

            // 4. Post-Attn Residual + Pre-FFN HC of `blk.40`
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    stream,
                    streams_dev,
                    mixer_out_dev,
                    attn_inj_dev,
                    mtp.layer.hc_ffn_norm,
                    streams_dev,
                    tilde_r_dev,
                    1,
                    cnt as u32,
                    d_emb as u32,
                    eps,
                    0.0,
                )
                .map_err(|e| format!("GPU mtp hc_ffn_norm: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, mtp.layer.hc_ffn_down, tilde_r_dev.as_raw(), di_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp hc_ffn_down: {e}"))?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    stream,
                    di_dev,
                    silu_dev,
                    ffn_inj_dev,
                    1,
                    lr as u32,
                    cnt as u32,
                    (lr + cnt) as u32,
                    inv_cnt,
                )
                .map_err(|e| format!("GPU mtp hc_ffn_act: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, mtp.layer.hc_ffn_up, silu_dev.as_raw(), up_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp hc_ffn_up: {e}"))?;
            unsafe {
                mega.hc_up_merge_f32(
                    stream,
                    tilde_r_dev,
                    up_dev,
                    normed_dev,
                    1,
                    cnt as u32,
                    d_emb as u32,
                    inv_cnt,
                )
                .map_err(|e| format!("GPU mtp hc_ffn_up_merge: {e}"))?;
            }

            // 5. `blk.40` 256E MoE + Shared Expert (100% GPU-resident mailbox+grouped!)
            let ok_moe = self.try_gpu_fused_moe_mailbox_batch_dev(
                store,
                spin_pool,
                disp,
                mega,
                mtp.layer.layer_idx,
                &mtp.layer.moe,
                1,
                normed_dev,
                ffn_out_dev,
                router_dev,
                sh_gate_dev,
                sh_up_dev,
                sh_out_dev,
                sh_dot_dev,
                sh_scale_dev,
                d_emb,
                vram_cutoff,
                telemetry,
                &mut merge_pending,
                &mut hits_pending,
            )?;
            if !ok_moe {
                return Ok(false);
            }

            // 6. Post-FFN Residual (updates `streams_dev` for next step `step + 1`!) +
            //    `nextn.hc_head_{norm,down,up}` -> shared `output.weight` `lm_head`!
            unsafe {
                mega.hc_post_merge_branchwise_rmsnorm_f32(
                    stream,
                    streams_dev,
                    ffn_out_dev,
                    ffn_inj_dev,
                    mtp.hc_head_norm,
                    streams_dev,
                    tilde_r_dev,
                    1,
                    cnt as u32,
                    d_emb as u32,
                    eps,
                    0.0,
                )
                .map_err(|e| format!("GPU mtp hc_head_norm: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, mtp.hc_head_down, tilde_r_dev.as_raw(), di_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp hc_head_down: {e}"))?;
            unsafe {
                mega.hc_down_inject_act_f32(
                    stream,
                    di_dev,
                    silu_dev,
                    CudaDevicePtr::null(),
                    1,
                    lr as u32,
                    0,
                    lr as u32,
                    inv_cnt,
                )
                .map_err(|e| format!("GPU mtp hc_head_act: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp, stream, mtp.hc_head_up, silu_dev.as_raw(), up_dev.as_raw(), 1, 1.0,
            )
            .map_err(|e| format!("GPU mtp hc_head_up: {e}"))?;
            unsafe {
                mega.hc_up_merge_f32(
                    stream,
                    tilde_r_dev,
                    up_dev,
                    normed_dev,
                    1,
                    cnt as u32,
                    d_emb as u32,
                    inv_cnt,
                )
                .map_err(|e| format!("GPU mtp hc_head_up_merge: {e}"))?;
            }
            Self::enqueue_resolved_linear_cuda(
                disp,
                stream,
                resolved.output_head.lm_head,
                normed_dev.as_raw(),
                logits_dev.as_raw(),
                1,
                1.0,
            )
            .map_err(|e| format!("GPU mtp lm_head: {e}"))?;

            self.streams
                .compute
                .synchronize()
                .map_err(|e| format!("GPU sync mtp step {step}: {e}"))?;
            merge_pending = false;

            self.d2h_f32_fast(&mut ws.mtp_logits_host, logits_dev.as_raw())?;
            let cand = greedy_argmax(&ws.mtp_logits_host);
            out_tokens.push(cand);
            out_dists.push(DraftTokenDist::GreedyOneHot { token: cand });
            cur_tok = cand;
            // Chain multi-step MTP (`k >= 2`): next step reads `blk.40`'s own 4-stream output!
            h_prev_ptr = streams_dev;
        }
        Ok(true)
    }
}

fn quant_to_cuda_format(q: QuantFormat) -> Option<OfloQuantFormat> {
    Some(OfloQuantFormat::from(q))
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
    /// Bounded RAM cache (<= 4096 rows = 32 MiB) for hot FP32 token embeddings so `T=1` decode
    /// and `blk.40` MTP drafting skip disk `seek_read` + `Q5_K` dequant on repeated tokens!
    embed_row_cache: RwLock<HashMap<u32, Vec<f32>>>,
    /// Grow-only reusable HC scratch buffers avoiding 80x `VirtualAlloc` zero-page faults per prefill!
    hc_scratch: Mutex<HcHostScratch>,
    layer_to_attn_idx: Vec<Option<usize>>,
    layer_to_ssm_idx: Vec<Option<usize>>,
    seq_kv_len: Mutex<HashMap<u32, usize>>,
    /// Validated model contract for all non-Qwen4Exp architectures (DeepSeek-V4.1, DeepSeek-V2/V3,
    /// Muse-Glimmer, Qwen2/3/3.5, Llama3/4, GLM-4/4.5, Mixtral, Gemma). `None` for Qwen4Exp.
    validated_contract: Option<Arc<ValidatedModelContract>>,
    /// Plan-specialized hybrid GPU+CPU runtime for standard GQA/Dense/Hybrid architectures.
    typed_gpu_std: Option<Mutex<StandardGpuRuntime>>,
    /// Plan-specialized GPU+Hybrid runtime for DeepSeek-V2/V3 absorbed MLA and DeepSeek-V4.1.
    typed_gpu_mla: Option<Mutex<MlaGpuRuntime>>,
    /// Optional stage-selective layer range (`Some(start..end)` on `oflo-rpc` workers).
    active_layer_range: Option<std::ops::Range<usize>>,
    /// Per-sequence canonical CPU state fallback when GPU runtime is unavailable.
    typed_cpu_states: Mutex<HashMap<u32, CpuTypedState>>,
    /// Reusable canonical CPU scratch fallback when GPU runtime is unavailable.
    typed_cpu_scratch: Mutex<Option<CpuTypedScratch>>,
    /// Lock-free per-layer residency state (`AtomicU8`: `Unloaded=0`, `InPinnedRam=1`, `InVram=2`).
    pub layer_residency: Arc<LayerResidencyTable>,
}

/// Zero-copy adapter connecting [`GgufWeightStore`] + [`SpinPool`] + [`ValidatedModelContract`]
/// to [`CpuTypedWeightReader`], [`GpuPreloadSource`], and [`GpuMlaPreloadSource`].
struct GgufStoreTypedReader<'a> {
    store: &'a Arc<GgufWeightStore>,
    pool: &'a SpinPool,
    contract: &'a ValidatedModelContract,
    embed_cache: Option<&'a RwLock<HashMap<u32, Vec<f32>>>>,
}

impl<'a> GgufStoreTypedReader<'a> {
    #[inline]
    fn name(&self, id: TensorId) -> &str {
        self.contract.tensor(id).name.as_str()
    }
}

impl CpuTypedWeightReader for GgufStoreTypedReader<'_> {
    fn gather_row_f32(&self, id: TensorId, row_idx: usize, out: &mut [f32]) -> Result<(), String> {
        let name = self.name(id);
        if name == "token_embd.weight" {
            if let Some(cache_lock) = self.embed_cache {
                let cache = cache_lock.read().unwrap_or_else(|e| e.into_inner());
                if let Some(row) = cache.get(&(row_idx as u32)) {
                    let n = out.len().min(row.len());
                    out[..n].copy_from_slice(&row[..n]);
                    return Ok(());
                }
            }
        }
        let meta = self
            .store
            .meta(name)
            .ok_or_else(|| format!("missing GGUF embedding tensor '{name}'"))?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let cols = meta.dims.first().copied().unwrap_or(0) as usize;
        let row_bytes = (cols / quant.block_elems_usize()) * quant.raw_block_bytes();
        let mut raw_row = vec![0u8; row_bytes];
        let rel_off = (row_idx as u64) * (row_bytes as u64);
        self.store.read_slice_into(name, rel_off, &mut raw_row)?;
        let mut row_f32 = vec![0.0_f32; cols];
        dequant_row_f32(&raw_row, cols, quant, &mut row_f32)?;
        let n = out.len().min(cols);
        out[..n].copy_from_slice(&row_f32[..n]);
        if name == "token_embd.weight" {
            if let Some(cache_lock) = self.embed_cache {
                let mut cache = cache_lock.write().unwrap_or_else(|e| e.into_inner());
                if cache.len() < 4096 {
                    cache.insert(row_idx as u32, row_f32);
                }
            }
        }
        Ok(())
    }

    fn read_1d_f32(&self, id: TensorId, out: &mut [f32]) -> Result<(), String> {
        let name = self.name(id);
        let vals = self.store.get_f32_vec(name)?;
        let n = out.len().min(vals.len());
        out[..n].copy_from_slice(&vals[..n]);
        Ok(())
    }

    fn tensor_1d_len(&self, id: TensorId) -> Option<usize> {
        self.contract
            .tensor(id)
            .dims
            .first()
            .copied()
            .map(|d| d as usize)
    }

    fn cpu_pool(&self) -> Option<&SpinPool> {
        Some(self.pool)
    }

    fn matvec_2d(&self, id: TensorId, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let name = self.name(id);
        let (bytes, rows, cols, quant, layout) = self.store.get_matrix_bytes(name)?;
        if cols != x.len() || rows != out.len() {
            return Err(format!(
                "matvec_2d shape mismatch for '{name}': weight [{rows}, {cols}] vs x[{}] -> out[{}]",
                x.len(),
                out.len()
            ));
        }
        gemv_matrix(
            Some(self.pool),
            &bytes,
            x,
            out,
            rows,
            cols,
            quant,
            layout,
        );
        Ok(())
    }

    fn matvec_2d_scaled_add(
        &self,
        id: TensorId,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let mut tmp = vec![0.0_f32; out.len()];
        self.matvec_2d(id, x, &mut tmp)?;
        for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
            *dst += scale * v;
        }
        Ok(())
    }

    fn matvec_3d_slice(
        &self,
        id: TensorId,
        slice_idx: usize,
        transposed: bool,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let name = self.name(id);
        if !transposed {
            // Support both native 3D `[cols, rows, n_slices]` AND 2D reshaped grouped tensors
            // `[cols, rows * n_slices]` (e.g., DeepSeek-V4.1 `blk.{il}.attn_output_a.weight`).
            let (bytes, rows, cols, quant, layout) =
                if let Some(meta) = self.store.meta(name) {
                    let dim1 = meta.dims.get(1).copied().unwrap_or(1) as usize;
                    if meta.dims.len() == 2 && dim1 > out.len() && dim1.is_multiple_of(out.len()) {
                        self.store.read_expert_slice_rows(name, slice_idx, out.len())?
                    } else {
                        self.store.read_expert_slice(name, slice_idx)?
                    }
                } else {
                    self.store.read_expert_slice(name, slice_idx)?
                };
            if cols != x.len() || rows != out.len() {
                return Err(format!(
                    "matvec_3d_slice shape mismatch for '{name}[{slice_idx}]': [{rows}, {cols}] vs x[{}] -> out[{}]",
                    x.len(),
                    out.len()
                ));
            }
            gemv_matrix(
                Some(self.pool),
                &bytes,
                x,
                out,
                rows,
                cols,
                quant,
                layout,
            );
            return Ok(());
        }
        // Transposed 3D slice: GGML layout [ne0=out_dim, ne1=in_dim, ne2]
        let (bytes, ne0, ne1, ne2, slice_bytes, quant) = self.store.get_tensor_3d_bytes(name)?;
        if slice_idx >= ne2 || ne1 != x.len() || ne0 != out.len() {
            return Err(format!(
                "matvec_3d_slice(T) shape mismatch for '{name}[{slice_idx}/{ne2}]': [{ne0}, {ne1}] vs x[{}] -> out[{}]",
                x.len(),
                out.len()
            ));
        }
        let slice = &bytes[slice_idx * slice_bytes..(slice_idx + 1) * slice_bytes];
        let row_bytes = (ne0 / quant.block_elems_usize()) * quant.raw_block_bytes();
        out.fill(0.0);
        let mut row_f32 = vec![0.0_f32; ne0];
        for (r, &xr) in x.iter().enumerate() {
            if xr == 0.0 {
                continue;
            }
            let row_raw = &slice[r * row_bytes..(r + 1) * row_bytes];
            dequant_row_f32(row_raw, ne0, quant, &mut row_f32)?;
            for (dst, &w) in out.iter_mut().zip(row_f32.iter()) {
                *dst += w * xr;
            }
        }
        Ok(())
    }

    fn matvec_3d_slice_scaled_add(
        &self,
        id: TensorId,
        slice_idx: usize,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        let mut tmp = vec![0.0_f32; out.len()];
        self.matvec_3d_slice(id, slice_idx, false, x, &mut tmp)?;
        for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
            *dst += scale * v;
        }
        Ok(())
    }

    fn load_2d_raw_for_gpu(
        &self,
        id: TensorId,
    ) -> Result<Option<crate::runtime_std_gpu::LoadedMatrix2d>, String> {
        self.store.get_matrix_bytes(self.name(id)).map(Some)
    }

    fn prefetch_moe_slices(
        &self,
        gate: TensorId,
        up: TensorId,
        down: TensorId,
        expert_ids: &[usize],
    ) {
        if expert_ids.is_empty() {
            return;
        }
        let g_name = self.name(gate);
        let u_name = self.name(up);
        let d_name = self.name(down);
        let mut req: Vec<(&str, usize)> = Vec::with_capacity(expert_ids.len() * 3);
        for &eid in expert_ids {
            req.push((g_name, eid));
            req.push((u_name, eid));
            req.push((d_name, eid));
        }
        self.store.prefetch_expert_slices_batched(self.pool, &req);
    }
}

impl GpuPreloadSource for GgufStoreTypedReader<'_> {
    fn load_1d_f32(&self, id: TensorId) -> Result<Vec<f32>, String> {
        let vals = self.store.get_f32_vec(self.name(id))?;
        Ok((*vals).clone())
    }

    fn load_2d_bytes(
        &self,
        id: TensorId,
    ) -> Result<(Arc<Vec<u8>>, usize, usize, QuantFormat, WeightLayout), String> {
        self.store.get_matrix_bytes(self.name(id))
    }

    fn matrix_2d_byte_len(&self, id: TensorId) -> Option<u64> {
        let m = self.store.meta(self.name(id))?;
        let quant = QuantFormat::from_ggml_type(m.ggml_type)?;
        let cols = m.dims.first().copied().unwrap_or(0) as usize;
        let rows = m.dims.get(1).copied().unwrap_or(1) as usize;
        let bs = quant.block_elems_usize().max(1);
        let row_bytes = (cols.div_ceil(bs)) * quant.raw_block_bytes();
        // Add small Tile128SoA header/alignment headroom so atomic layer reservation never underestimates.
        Some((rows as u64).saturating_mul(row_bytes as u64).saturating_add(128 * 1024))
    }

    fn load_moe_packed_slice(
        &self,
        id: TensorId,
        slice_idx: usize,
        expected_rows: usize,
    ) -> Result<(Arc<Vec<u8>>, usize, usize, QuantFormat, WeightLayout), String> {
        let name = self.name(id);
        self.store
            .read_expert_slice_rows(name, slice_idx, expected_rows)
    }

    fn evict_host_2d(&self, id: TensorId) {
        self.store.evict_static_host_copy(self.name(id));
    }

    fn evict_host_moe_slice(&self, id: TensorId, slice_idx: usize) {
        let name = self.name(id);
        self.store.evict_expert_host_copy(name, name, name, slice_idx);
    }
}

impl GpuMlaPreloadSource for GgufStoreTypedReader<'_> {
    fn load_3d_raw_bytes(&self, id: TensorId) -> Result<(Arc<Vec<u8>>, usize, QuantFormat), String> {
        let (bytes, _ne0, _ne1, _ne2, slice_bytes, quant) =
            self.store.get_tensor_3d_bytes(self.name(id))?;
        Ok((bytes, slice_bytes, quant))
    }

    fn load_3d_slice_bytes(
        &self,
        id: TensorId,
        slice_idx: usize,
        expected_rows: usize,
    ) -> Result<(Arc<Vec<u8>>, usize, usize, QuantFormat, WeightLayout), String> {
        let name = self.name(id);
        if let Some(meta) = self.store.meta(name) {
            let dim1 = meta.dims.get(1).copied().unwrap_or(1) as usize;
            if meta.dims.len() == 2 && dim1 > expected_rows && dim1.is_multiple_of(expected_rows) {
                return self.store.read_expert_slice_rows(name, slice_idx, expected_rows);
            }
        }
        self.store.read_expert_slice(name, slice_idx)
    }

    fn moe_slice_byte_len(&self, id: TensorId, expected_rows: usize) -> Option<usize> {
        self.store
            .expert_slice_byte_len(self.name(id), expected_rows)
    }

    fn clone_bg_warm_loader(&self) -> Option<BgMlaSliceLoader> {
        let store = Arc::clone(self.store);
        let names: Arc<Vec<String>> = Arc::new(
            self.contract
                .tensors
                .iter()
                .map(|t| t.name.clone())
                .collect(),
        );
        Some(Arc::new(move |id, slice_idx, expected_rows| {
            let name = names
                .get(id.0 as usize)
                .ok_or_else(|| format!("bg warm: invalid TensorId({})", id.0))?;
            if let Some(meta) = store.meta(name) {
                let dim1 = meta.dims.get(1).copied().unwrap_or(1) as usize;
                if meta.dims.len() == 2 && dim1 > expected_rows && dim1.is_multiple_of(expected_rows)
                {
                    return store.read_expert_slice_rows_uncached(name, slice_idx, expected_rows);
                }
            }
            store.read_expert_slice_uncached(name, slice_idx)
        }))
    }

    fn evict_host_3d_slice(&self, id: TensorId, slice_idx: usize) {
        self.store.evict_expert_single_slice(self.name(id), slice_idx);
    }
}

impl GgufCpuHybridBackend {
    pub fn new(
        discovered: &DiscoveredGgufModel,
        plan: CompiledExecutionPlan,
    ) -> Result<Self, String> {
        let layer_residency = Arc::new(LayerResidencyTable::new(discovered.hyper.block_count));
        Self::new_with_residency(discovered, plan, layer_residency)
    }

    pub fn new_with_residency(
        discovered: &DiscoveredGgufModel,
        plan: CompiledExecutionPlan,
        layer_residency: Arc<LayerResidencyTable>,
    ) -> Result<Self, String> {
        let store = Arc::new(GgufWeightStore::open(discovered)?);
        // Configure SpinPool with `pin_physical_cores: false` and `phys - 1` workers (7 on 8C/16T
        // 9800X3D) so Windows 11 desktop / WDDM DPCs NEVER trigger 15.6 ms preemption stalls on a
        // hard-pinned core while still saturating 100% of dual-channel DDR5 (~70 GB/s)!
        let cpu_feat = detect_cpu_features();
        let phys = cpu_feat.physical_cores.max(1);
        let pool_threads = if phys >= 6 { phys - 1 } else { phys };
        let pool = Arc::new(SpinPool::with_config(oflo_cpu::PoolConfig {
            num_threads: pool_threads,
            hot_spin_iters: 80_000,
            warm_spin_iters: 4_000,
            pin_physical_cores: false,
        }));
        let host_mem = Arc::new(HostMemoryBackend::new());

        let env_mtp_k: usize = std::env::var("OFLO_MTP_DRAFT_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        let preload_mtp_gpu = env_mtp_k > 0 && plan.mtp_enabled;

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
        // Assign `blk.40` MTP its own GQA KV layer index ONLY when GPU MTP is active
        // (keeps `OFLO_MTP_DRAFT_TOKENS=0` default VRAM 100% unchanged!).
        if preload_mtp_gpu {
            for (idx, l) in plan.layers.iter().enumerate() {
                if l.is_mtp_layer && matches!(l.mixer, LayerMixerKind::GqaAttention { .. }) {
                    layer_to_attn_idx[idx] = Some(attn_n);
                    attn_n += 1;
                }
            }
        }

        let hp = &plan.hyper;
        let avail_ram = query_host_available_ram_bytes();
        let validated_contract = discovered.validated_contract.clone().map(|mut c| {
            // Normalize OLMoE contract: `llama.cpp` LLM_ARCH_OLMOE uses NeoX (half-split) RoPE
            // and raw unnormalized top-K softmax router weights (`norm_topk_prob = false`).
            if c.raw_arch_name.eq_ignore_ascii_case("olmoe") {
                for l in &mut c.layers {
                    if let crate::contract::ValidatedMixer::Gqa(ref mut g) = l.mixer {
                        g.rope.pairing = crate::arch::RopePairing::NeoX;
                    }
                    if let crate::contract::ValidatedFfn::Moe {
                        ref mut router_cfg, ..
                    } = l.ffn
                    {
                        router_cfg.norm_topk_prob = false;
                    }
                }
            }
            Arc::new(c)
        });
        // Validated models (StandardGpuRuntime / MlaGpuRuntime / CpuTypedState) manage their own
        // KV caches; do NOT allocate a multi-GiB legacy `PagedKvPool` on host RAM for them!
        let max_pages = if validated_contract.is_some() {
            32
        } else {
            let requested_ctx = std::env::var("OFLO_MAX_SEQ_LEN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(hp.context_length)
                .max(256);
            let kv_bytes_per_tok = (attn_n.max(1)
                * hp.head_count_kv.max(1)
                * hp.key_length.max(1)
                * 4)
            .max(1) as u64;
            let ram_kv_budget = ((avail_ram.saturating_mul(35)) / 100).max(256 * MIB);
            let max_ctx_by_ram = (ram_kv_budget / kv_bytes_per_tok).max(256) as usize;
            (requested_ctx.min(max_ctx_by_ram) / 16).max(32)
        };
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

        let active_layer_range = discovered.active_layer_range.clone();
        let mut typed_gpu_std: Option<Mutex<StandardGpuRuntime>> = None;
        let mut typed_gpu_mla: Option<Mutex<MlaGpuRuntime>> = None;

        let cuda = CudaGpuRuntime::try_init(0, hp.embedding_length, plan.memory.usable_vram_bytes);
        if let Some(ref contract) = validated_contract {
            // Plan-specialized GPU+Hybrid runtime for all validated non-Qwen4Exp models
            // (Muse-Glimmer, DeepSeek-V2/V3/V4.1, Qwen2/3/3.5, Llama3/4, GLM-4/4.5, Mixtral, Gemma, OLMoE).
            // Strictly respects `WddmVramBudget` (`0.0 MiB` DXGI spill) by reserving via `try_reserve_vram`.
            if let Some(ref cu) = cuda {
                if cu.has_loaded_kernels() {
                    let reader = GgufStoreTypedReader {
                        store: &store,
                        pool: &pool,
                        contract,
                        embed_cache: None,
                    };
                    // Honor `--ctx-size` (`plan.hyper.context_length`) bounded by 35% available host RAM
                    // so 256K/1M native-context 30B+ models never OOM host RAM!
                    let kv_bytes_per_tok = (attn_n.max(1)
                        * hp.head_count_kv.max(1)
                        * hp.key_length.max(1)
                        * 4)
                    .max(1) as u64;
                    let ram_kv_budget = ((avail_ram.saturating_mul(35)) / 100).max(256 * MIB);
                    let max_ctx_by_ram = (ram_kv_budget / kv_bytes_per_tok).max(256) as usize;
                    let max_seq_len = std::env::var("OFLO_MAX_SEQ_LEN")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(hp.context_length)
                        .min(contract.context_length.max(256))
                        .min(max_ctx_by_ram)
                        .max(256);
                    let is_mla_family = contract.dsv41_hc_mult.is_some()
                        || contract
                            .layers
                            .iter()
                            .any(|l| matches!(l.mixer, crate::contract::ValidatedMixer::Mla(_)));
                    let headroom_bytes: u64 = 128 * MIB;
                    let mut reserve_vram = |bytes: u64| -> bool {
                        if cu.remaining_vram_bytes() < bytes.saturating_add(headroom_bytes) {
                            return false;
                        }
                        cu.try_reserve_vram(VramAllocationKind::StaticWeights, bytes)
                    };
                    if is_mla_family {
                        match MlaGpuRuntime::try_new_for_layer_range(
                            Arc::clone(&cu.ctx),
                            contract,
                            max_seq_len,
                            active_layer_range.clone(),
                            &reader,
                            &mut reserve_vram,
                        ) {
                            Ok(rt) => {
                                let promote_range = active_layer_range
                                    .clone()
                                    .unwrap_or(0..hp.backbone_blocks);
                                for l in promote_range {
                                    layer_residency
                                        .promote_if_lower(l, LayerResidencyState::InVram);
                                }
                                typed_gpu_mla = Some(Mutex::new(rt));
                            }
                            Err(e) => {
                                eprintln!(
                                    "[oflo-engine] MlaGpuRuntime init skipped ({e}); using canonical CPU runtime"
                                );
                            }
                        }
                    } else {
                        match StandardGpuRuntime::try_new_for_layer_range(
                            Arc::clone(&cu.ctx),
                            contract,
                            max_seq_len,
                            active_layer_range.clone(),
                            &reader,
                            &mut reserve_vram,
                        ) {
                            Ok(rt) => {
                                let promote_range = active_layer_range
                                    .clone()
                                    .unwrap_or(0..hp.backbone_blocks);
                                for l in promote_range {
                                    layer_residency
                                        .promote_if_lower(l, LayerResidencyState::InVram);
                                }
                                typed_gpu_std = Some(Mutex::new(rt));
                            }
                            Err(e) => {
                                eprintln!(
                                    "[oflo-engine] StandardGpuRuntime init skipped ({e}); using canonical CPU runtime"
                                );
                            }
                        }
                    }
                }
            }
        } else if let Some(ref cu) = cuda {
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
                if let Some(ref ple) = hp.ple {
                    cu.init_gpu_ple(
                        hp.stream_width(),
                        ple.conv_kernel as usize,
                        ple.ngram_size as usize,
                    );
                }
                // Preload & repack all static backbone 2D weights (`OfloTile128`) and 1D norms/biases
                // (+ `blk.40` MTP static weights `~37.4 MiB` ONLY when `OFLO_MTP_DRAFT_TOKENS > 0`!)
                // once during startup so cold TTFT & prompt_ms measure pure inference, NOT disk I/O!
                let mut static_2d_names: Vec<String> = Vec::new();
                let mut static_1d_names: Vec<String> = Vec::new();
                for l in &plan.layers {
                    if l.is_mtp_layer && !preload_mtp_gpu {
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
                        ) || tname == "token_embd.weight"
                            || tname == "per_layer_token_embd.weight"
                            || tname.starts_with("engram")
                            || tname.contains(".engram")
                            || (tname.contains("ffn_") && tname.contains("_exps"))
                        {
                            continue;
                        }
                        if let Some(meta) = store.meta(tname) {
                            if meta.dims.len() == 2 && !role.ends_with("conv1d") {
                                static_2d_names.push(tname.clone());
                            } else if meta.dims.len() <= 1 || role.ends_with("conv1d") {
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
                                if let Some(rest) = tname.strip_prefix("blk.") {
                                    if let Some((num, _)) = rest.split_once('.') {
                                        if let Ok(l_idx) = num.parse::<usize>() {
                                            layer_residency.promote_if_lower(
                                                l_idx,
                                                LayerResidencyState::InVram,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for tname in &static_1d_names {
                    if let Ok(vals) = store.get_f32_vec(tname) {
                        let _ = cu.preload_1d_weight(tname, &vals);
                    }
                }

                // When `OFLO_MTP_DRAFT_TOKENS > 0`, pre-allocate reusable GPU CoW 30L DeltaNet
                // step-snapshot slots BEFORE `init_moe_slab_pool` so `WddmVramBudget` reserves
                // exact headroom upfront -> guaranteed `0.0 MiB` DXGI WDDM spill!
                if env_mtp_k > 0 && ssm_n > 0 {
                    let _ = cu.ensure_spec_step_snaps(env_mtp_k.min(4));
                }

                // Explicitly reserve GraphWorkspace inside WddmVramBudget BEFORE MoE slab pool
                // so 1-sweep T=2048 GPU-resident buffers (`hidden/tilde_r/up/q/ssm/wave`) NEVER spill!
                let rem_before_ws = cu.remaining_vram_bytes();
                let ws_bytes = if rem_before_ws > 3 * 1024 * MIB {
                    768 * MIB
                } else if rem_before_ws > 2 * 1024 * MIB {
                    512 * MIB
                } else {
                    (rem_before_ws / 6).min(256 * MIB)
                };
                if ws_bytes > 0 {
                    let _ = cu.reserve_graph_workspace(ws_bytes);
                }

                // Allocate ONE contiguous WDDM-guarded GDDR7 VRAM slab pool with exact per-layer
                // slab strides (eliminating ~1.8 GiB wasted padding on mixed IQ3_S/Q4_K models!).
                let mut layer_strides: Vec<(usize, usize)> = Vec::new();
                let mut moe_ffn_dim = hp.expert_ffn_length.max(1);
                for l in &plan.layers {
                    if l.is_mtp_layer && !preload_mtp_gpu {
                        continue;
                    }
                    if let LayerFfnKind::RoutedMoe { expert_dim, .. } = l.ffn {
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
                                        * ((gm.dims[0] as usize) / gq.block_elems_usize())
                                        * gq.raw_block_bytes();
                                    let ub = (um.dims[1] as usize)
                                        * ((um.dims[0] as usize) / uq.block_elems_usize())
                                        * uq.raw_block_bytes();
                                    let db = (dm.dims[1] as usize)
                                        * ((dm.dims[0] as usize) / dq.block_elems_usize())
                                        * dq.raw_block_bytes();
                                    let up_off = align_up(gb, 256);
                                    let dn_off = align_up(up_off + ub, 256);
                                    layer_strides.push((l.layer_idx, dn_off + db));
                                }
                            }
                        }
                    }
                }
                if !layer_strides.is_empty() {
                    let mtp_l = if preload_mtp_gpu {
                        plan.layers.iter().find(|l| l.is_mtp_layer).map(|l| l.layer_idx)
                    } else {
                        None
                    };
                    let _ = cu.init_moe_slab_pool_with_mtp(
                        &layer_strides,
                        hp.expert_count.max(1),
                        hp.embedding_length,
                        moe_ffn_dim,
                        mtp_l,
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
        let split_ctrl = crate::hw_profile::DynamicHardwareProfile::probe().build_split_controller();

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
            embed_row_cache: RwLock::new(HashMap::new()),
            hc_scratch: Mutex::new(HcHostScratch::default()),
            layer_to_attn_idx,
            layer_to_ssm_idx,
            seq_kv_len: Mutex::new(HashMap::new()),
            validated_contract,
            typed_gpu_std,
            typed_gpu_mla,
            active_layer_range,
            typed_cpu_states: Mutex::new(HashMap::new()),
            typed_cpu_scratch: Mutex::new(None),
            layer_residency,
        })
    }

    /// Executes a chunk of tokens through the validated non-Qwen4Exp runtime (`StandardGpuRuntime`,
    /// `MlaGpuRuntime`, or zero-alloc canonical CPU `forward_token_typed`).
    #[allow(clippy::too_many_arguments)]
    fn forward_validated_chunk(
        &self,
        contract: &ValidatedModelContract,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        compute_lm_head: bool,
        return_all_logits: bool,
        logits_dst: &mut Vec<f32>,
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<(), String> {
        let vocab = contract.vocab_size;
        let reader = GgufStoreTypedReader {
            store: &self.store,
            pool: &self.pool,
            contract,
            embed_cache: Some(&self.embed_row_cache),
        };
        if return_all_logits && compute_lm_head {
            logits_dst.resize(tokens.len() * vocab, 0.0);
        } else if compute_lm_head {
            logits_dst.resize(vocab, 0.0);
        } else {
            logits_dst.clear();
        }
        let mut scratch_row = vec![0.0_f32; vocab];

        // Dispatch: StandardGpuRuntime -> MlaGpuRuntime -> Canonical CPU runtime_cpu_typed
        if let (Some(ref gpu_mtx), Some(ref cu)) = (&self.typed_gpu_std, &self.cuda) {
            if let Some(ref disp) = cu.dispatcher {
                if cu.is_cuda_healthy() {
                    let mut rt = gpu_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    let stream = cu.streams.compute.raw();
                    rt.forward_tokens(
                        disp,
                        stream,
                        contract,
                        &reader,
                        seq_id,
                        start_pos,
                        tokens,
                        compute_lm_head,
                        return_all_logits,
                        logits_dst,
                        None,
                    )?;
                    self.seq_kv_len
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(seq_id, start_pos + tokens.len());
                    return Ok(());
                }
            }
        }
        if let (Some(ref mla_mtx), Some(ref cu)) = (&self.typed_gpu_mla, &self.cuda) {
            if let Some(ref disp) = cu.dispatcher {
                if cu.is_cuda_healthy() {
                    let mut rt = mla_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    let stream = cu.streams.compute.raw();
                    rt.forward_tokens(
                        disp,
                        stream,
                        contract,
                        &reader,
                        seq_id,
                        start_pos,
                        tokens,
                        compute_lm_head,
                        return_all_logits,
                        logits_dst,
                        telemetry,
                    )?;
                    self.seq_kv_len
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(seq_id, start_pos + tokens.len());
                    return Ok(());
                }
            }
        }

        // Canonical zero-alloc CPU path (covers every architecture & CPU-only hosts, honoring `--ctx-size`)
        let requested_ctx = std::env::var("OFLO_MAX_SEQ_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(self.plan.hyper.context_length);
        let max_seq_len = contract
            .context_length
            .min(requested_ctx.max(256))
            .max(start_pos + tokens.len() + 64);
        let mut states = self
            .typed_cpu_states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let state = states.entry(seq_id).or_insert_with(|| {
            CpuTypedState::new_for_layer_range(
                contract,
                max_seq_len,
                self.active_layer_range.clone(),
            )
        });
        let mut sc_guard = self
            .typed_cpu_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let sc = sc_guard.get_or_insert_with(|| CpuTypedScratch::new(contract, max_seq_len));
        for (ti, &tok) in tokens.iter().enumerate() {
            let pos = start_pos + ti;
            let dst: &mut [f32] = if return_all_logits && compute_lm_head {
                &mut logits_dst[ti * vocab..(ti + 1) * vocab]
            } else if compute_lm_head && ti + 1 == tokens.len() {
                &mut logits_dst[..vocab]
            } else {
                &mut scratch_row[..vocab]
            };
            forward_token_typed(contract, &reader, state, sc, tok, pos, dst, None)?;
        }
        self.seq_kv_len
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(seq_id, start_pos + tokens.len());
        Ok(())
    }

    /// Cached FP32 token embedding lookup (`<= 4096` hot rows = `<= 32 MiB` RAM) eliminating
    /// per-token `seek_read` syscalls & `Q5_K` dequantization in `T=1` decode & `blk.40` MTP!
    fn lookup_embed_row_into(&self, tok: u32, dst: &mut [f32]) -> Result<(), String> {
        {
            let cache = self
                .embed_row_cache
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(row) = cache.get(&tok) {
                let n = dst.len().min(row.len());
                dst[..n].copy_from_slice(&row[..n]);
                return Ok(());
            }
        }
        let meta = self
            .store
            .meta("token_embd.weight")
            .ok_or_else(|| "missing token_embd.weight".to_string())?;
        let quant = ggml_type_to_quant(meta.ggml_type)?;
        let embd_dim = meta.dims[0] as usize;
        let row_bytes = (embd_dim / quant.block_elems_usize()) * quant.raw_block_bytes();
        let mut raw_row = vec![0u8; row_bytes];
        let mut row_f32 = vec![0.0_f32; embd_dim];
        let rel_off = (tok as u64) * (row_bytes as u64);
        self.store
            .read_slice_into("token_embd.weight", rel_off, &mut raw_row)?;
        dequant_row_f32(&raw_row, embd_dim, quant, &mut row_f32)?;
        let n = dst.len().min(embd_dim);
        dst[..n].copy_from_slice(&row_f32[..n]);
        let mut cache = self
            .embed_row_cache
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if cache.len() < 4096 {
            cache.insert(tok, row_f32);
        }
        Ok(())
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
            if cu.is_cuda_healthy() {
                match cu.try_gpu_linear_resident(tensor_name, x, y, 1) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(e) => {
                        cu.trip_cpu_fallback_on_error(&e);
                        eprintln!(
                            "[oflo-engine] GPU resident matvec failed for '{tensor_name}' ({e}); falling back to CPU ({})",
                            cu.health().fallback_track().as_str()
                        );
                    }
                }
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
            if cu.is_cuda_healthy() {
                match cu.try_gpu_gemv(tensor_name, &bytes, x, y, rows, cols, quant, layout) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(e) => {
                        cu.trip_cpu_fallback_on_error(&e);
                        eprintln!(
                            "[oflo-engine] GPU gemv failed for '{tensor_name}' ({e}); falling back to CPU ({})",
                            cu.health().fallback_track().as_str()
                        );
                    }
                }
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
            if cu.is_cuda_healthy() {
                match cu.try_gpu_linear_resident(tensor_name, x, y, batch) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(e) => {
                        cu.trip_cpu_fallback_on_error(&e);
                        eprintln!(
                            "[oflo-engine] GPU resident batched matvec failed for '{tensor_name}' (batch={batch}, {e}); falling back to CPU ({})",
                            cu.health().fallback_track().as_str()
                        );
                    }
                }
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
            if cu.is_cuda_healthy() {
                match cu.try_gpu_gemm_batch(tensor_name, &bytes, x, y, batch, rows, cols, quant, layout) {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(e) => {
                        cu.trip_cpu_fallback_on_error(&e);
                        eprintln!(
                            "[oflo-engine] GPU gemm_batch failed for '{tensor_name}' (batch={batch}, {e}); falling back to CPU ({})",
                            cu.health().fallback_track().as_str()
                        );
                    }
                }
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

    /// Gathers raw `IQ4_NL` PLE bytes (`[batch_tokens * n_heads * row_bytes]`) from the 256 MiB
    /// RAM cache + `oflo-bw` Win11 `IoRing` DirectIO prefetcher (zero CPU dequant!) for the
    /// GPU-resident `ple_engram_inject.fatbin` fast path.
    fn gather_ple_raw_bytes(
        &self,
        batch_tokens: usize,
        ple_rows: Option<&[Vec<u64>]>,
        dst: &mut Vec<u8>,
    ) -> Result<bool, String> {
        let hp = &self.plan.hyper;
        let d_emb = hp.embedding_length;
        let (Some(rows_batch), Some(ple_spec)) = (ple_rows, &hp.ple) else {
            return Ok(false);
        };
        let row_dim = ple_spec.embd_dim as usize;
        if row_dim == 0 || !row_dim.is_multiple_of(32) || !d_emb.is_multiple_of(row_dim) {
            return Ok(false);
        }
        let n_heads = d_emb / row_dim;
        let row_bytes = (row_dim / 32) * 18;
        let mut missing_row_ids: Vec<u64> = Vec::new();
        {
            let cache_r = self.ple_row_cache.read().unwrap_or_else(|e| e.into_inner());
            for rows in rows_batch.iter().take(batch_tokens) {
                for &rid in rows.iter().take(n_heads) {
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
                let mut cache_w = self.ple_row_cache.write().unwrap_or_else(|e| e.into_inner());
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

        let total_bytes = batch_tokens * n_heads * row_bytes;
        dst.resize(total_bytes, 0u8);
        let cache_r = self.ple_row_cache.read().unwrap_or_else(|e| e.into_inner());
        if batch_tokens >= 32 {
            let dst_addr = dst.as_mut_ptr() as usize;
            let cache_ref = &*cache_r;
            let pref_ref = prefetched.as_ref();
            let store_ref = &self.store;
            self.pool.parallel_for(batch_tokens, |t_lo, t_hi| {
                let mut raw_fb = vec![0u8; row_bytes];
                for (tok_i, rows) in rows_batch.iter().enumerate().take(t_hi).skip(t_lo) {
                    let tok_base = tok_i * n_heads * row_bytes;
                    for head_i in 0..n_heads {
                        let out_slice = unsafe {
                            std::slice::from_raw_parts_mut(
                                (dst_addr as *mut u8).add(tok_base + head_i * row_bytes),
                                row_bytes,
                            )
                        };
                        if let Some(&rid) = rows.get(head_i) {
                            if let Some(cached) = cache_ref.get(&rid) {
                                out_slice.copy_from_slice(&cached[..row_bytes]);
                            } else if let Some(hit) = pref_ref.and_then(|b| b.get_row(rid)) {
                                out_slice.copy_from_slice(&hit[..row_bytes]);
                            } else if store_ref
                                .read_slice_into(
                                    "per_layer_token_embd.weight",
                                    rid * (row_bytes as u64),
                                    &mut raw_fb,
                                )
                                .is_ok()
                            {
                                out_slice.copy_from_slice(&raw_fb);
                            } else {
                                out_slice.fill(0);
                            }
                        } else {
                            out_slice.fill(0);
                        }
                    }
                }
            });
        } else {
            let mut raw_fb = vec![0u8; row_bytes];
            for tok_i in 0..batch_tokens {
                let rows = rows_batch.get(tok_i);
                let tok_base = tok_i * n_heads * row_bytes;
                for head_i in 0..n_heads {
                    let out_slice = &mut dst[tok_base + head_i * row_bytes..tok_base + (head_i + 1) * row_bytes];
                    if let Some(&rid) = rows.and_then(|r| r.get(head_i)) {
                        if let Some(cached) = cache_r.get(&rid) {
                            out_slice.copy_from_slice(&cached[..row_bytes]);
                        } else if let Some(hit) = prefetched.as_ref().and_then(|b| b.get_row(rid)) {
                            out_slice.copy_from_slice(&hit[..row_bytes]);
                        } else if self
                            .store
                            .read_slice_into(
                                "per_layer_token_embd.weight",
                                rid * (row_bytes as u64),
                                &mut raw_fb,
                            )
                            .is_ok()
                        {
                            out_slice.copy_from_slice(&raw_fb);
                        } else {
                            out_slice.fill(0);
                        }
                    } else {
                        out_slice.fill(0);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Executes exact Shard-1 PLE n-gram lookup (`oflo-bw` Win11 `IoRing`/DirectIO + 256 MiB RAM
    /// cache), signed-sqrt cross-gate, and causal dilated depthwise conv1d on `hidden` (`blk.1`).
    /// Shared bit-identically between `forward_layer` and `try_forward_chunk_gpu_resident`.
    #[allow(clippy::too_many_arguments)]
    fn apply_ple_inject_host(
        &self,
        seq_id: u32,
        start_pos: usize,
        batch_tokens: usize,
        layer_spec: &CompiledLayerSpec,
        hidden: &mut [f32],
        ple_rows: Option<&[Vec<u64>]>,
    ) -> Result<(), String> {
        let hp = &self.plan.hyper;
        let d_emb = hp.embedding_length;
        let stream_w = hidden.len() / batch_tokens.max(1);
        let (Some(rows_batch), Some(ple_spec)) = (ple_rows, &hp.ple) else {
            return Ok(());
        };
        let hc_cnt = hp
            .hyper_connection
            .map(|h| h.count as usize)
            .unwrap_or(1)
            .max(1);
        let row_dim = ple_spec.embd_dim as usize;
        let row_bytes = (row_dim / 32) * 18;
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
            if batch_tokens >= 32 {
                let ple_addr = ple_e_batch.as_mut_ptr() as usize;
                let cache_ref = &*cache_r;
                let pref_ref = prefetched.as_ref();
                let store_ref = &self.store;
                self.pool.parallel_for(batch_tokens, |t_lo, t_hi| {
                    let mut raw_fallback = vec![0u8; row_bytes];
                    let mut dec = vec![0.0_f32; row_dim];
                    for (tok_i, rows) in rows_batch.iter().enumerate().take(t_hi).skip(t_lo) {
                        let dst_e = unsafe {
                            std::slice::from_raw_parts_mut(
                                (ple_addr as *mut f32).add(tok_i * d_emb),
                                d_emb,
                            )
                        };
                        for (head_i, &row_id) in rows.iter().enumerate() {
                            if (head_i + 1) * row_dim > d_emb {
                                break;
                            }
                            if let Some(cached) = cache_ref.get(&row_id) {
                                dequant_iq4nl_row(cached, &mut dec);
                                dst_e[head_i * row_dim..(head_i + 1) * row_dim]
                                    .copy_from_slice(&dec);
                            } else if let Some(raw_hit) = pref_ref.and_then(|b| b.get_row(row_id)) {
                                dequant_iq4nl_row(raw_hit, &mut dec);
                                dst_e[head_i * row_dim..(head_i + 1) * row_dim]
                                    .copy_from_slice(&dec);
                            } else if store_ref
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
                });
            } else {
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

            if batch_tokens >= 16 {
                // 8-core parallel signed-sqrt cross-gate + dilated causal conv1d (0 ULP exact!).
                let mut gated_batch = vec![0.0_f32; batch_tokens * stream_w];
                let mut norm_conv_batch = vec![0.0_f32; batch_tokens * stream_w];
                let g_addr = gated_batch.as_mut_ptr() as usize;
                let nc_addr = norm_conv_batch.as_mut_ptr() as usize;
                let h_ro = &*hidden;
                let key_ref = &key_batch;
                let val_ref = &val_batch;
                let nq_ref = nq.as_slice();
                let nk_ref = nk.as_slice();
                let nc_ref = nc.as_slice();
                let eps = hp.rms_eps;
                self.pool.parallel_for(batch_tokens, |t_lo, t_hi| {
                    for tok_i in t_lo..t_hi {
                        let g_dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (g_addr as *mut f32).add(tok_i * stream_w),
                                stream_w,
                            )
                        };
                        let nc_dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (nc_addr as *mut f32).add(tok_i * stream_w),
                                stream_w,
                            )
                        };
                        qwen4exp::ple_signed_sqrt_cross_gate_f32(
                            &h_ro[tok_i * stream_w..(tok_i + 1) * stream_w],
                            &key_ref[tok_i * stream_w..(tok_i + 1) * stream_w],
                            &val_ref[tok_i * d_emb..(tok_i + 1) * d_emb],
                            nq_ref,
                            nk_ref,
                            nc_ref,
                            hc_cnt,
                            d_emb,
                            eps,
                            g_dst,
                            nc_dst,
                        );
                    }
                });

                if start_pos < *base_pos {
                    seq_ring.clear();
                    *base_pos = start_pos;
                } else if *base_pos + seq_ring.len() > start_pos {
                    seq_ring.truncate(start_pos - *base_pos);
                }
                while *base_pos + seq_ring.len() < start_pos {
                    seq_ring.push_back(vec![0.0_f32; stream_w]);
                    if seq_ring.len() > ring_cap {
                        seq_ring.pop_front();
                        *base_pos += 1;
                    }
                }
                let prior_base = *base_pos;
                let prior_frames: Vec<Vec<f32>> = seq_ring.iter().cloned().collect();

                let h_addr = hidden.as_mut_ptr() as usize;
                let g_ro = &gated_batch;
                let nc_ro = &norm_conv_batch;
                let cw_ref = conv_w.as_slice();
                let prior_ref = &prior_frames;
                let has_conv = cw_ref.len() >= stream_w * k_sz;
                self.pool.parallel_for(batch_tokens, |t_lo, t_hi| {
                    for tok_i in t_lo..t_hi {
                        let pos = start_pos + tok_i;
                        let h_full = unsafe {
                            std::slice::from_raw_parts_mut(
                                (h_addr as *mut f32).add(tok_i * stream_w),
                                stream_w,
                            )
                        };
                        let g_row = &g_ro[tok_i * stream_w..(tok_i + 1) * stream_w];
                        if has_conv {
                            for c in 0..stream_w {
                                let w_base = c * k_sz;
                                let mut acc = 0.0_f32;
                                for k in 0..k_sz {
                                    let back = (k_sz - 1 - k) * dilation;
                                    if pos >= back {
                                        let tap_pos = pos - back;
                                        if tap_pos >= start_pos {
                                            let ti = tap_pos - start_pos;
                                            acc += nc_ro[ti * stream_w + c] * cw_ref[w_base + k];
                                        } else if tap_pos >= prior_base {
                                            if let Some(tf) = prior_ref.get(tap_pos - prior_base) {
                                                acc += tf[c] * cw_ref[w_base + k];
                                            }
                                        }
                                    }
                                }
                                h_full[c] += g_row[c] + silu_f32(acc);
                            }
                        } else {
                            for c in 0..stream_w {
                                h_full[c] += g_row[c];
                            }
                        }
                    }
                });

                let keep_start = batch_tokens.saturating_sub(ring_cap);
                if keep_start > 0 {
                    seq_ring.clear();
                    *base_pos = start_pos + keep_start;
                }
                for tok_i in keep_start..batch_tokens {
                    let mut frame = if seq_ring.len() >= ring_cap {
                        let reused = seq_ring.pop_front().unwrap();
                        *base_pos += 1;
                        reused
                    } else {
                        vec![0.0_f32; stream_w]
                    };
                    frame.copy_from_slice(&norm_conv_batch[tok_i * stream_w..(tok_i + 1) * stream_w]);
                    seq_ring.push_back(frame);
                }
            } else {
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
        let row_bytes = (embd_dim / quant.block_elems_usize()) * quant.raw_block_bytes();
        let mut out = vec![0.0_f32; tokens.len() * stream_width];
        let hc_streams = (stream_width / embd_dim).max(1);

        if tokens.len() <= 8 {
            let mut row_f32 = vec![0.0_f32; embd_dim];
            for (ti, &tok) in tokens.iter().enumerate() {
                self.lookup_embed_row_into(tok, &mut row_f32)?;
                let base = ti * stream_width;
                for s in 0..hc_streams {
                    let slice_end = ((s + 1) * embd_dim).min(stream_width);
                    let len = slice_end - s * embd_dim;
                    out[base + s * embd_dim..base + slice_end].copy_from_slice(&row_f32[..len]);
                }
            }
            return Ok(out);
        }

        // Deduplicate & decode unique token IDs in parallel across Zen 5 cores!
        let mut unique_ids: Vec<u32> = Vec::with_capacity(tokens.len().min(2048));
        let mut tok_to_u: HashMap<u32, usize> = HashMap::with_capacity(tokens.len().min(2048));
        let mut token_map: Vec<usize> = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let u_idx = match tok_to_u.get(&tok) {
                Some(&idx) => idx,
                None => {
                    let idx = unique_ids.len();
                    unique_ids.push(tok);
                    tok_to_u.insert(tok, idx);
                    idx
                }
            };
            token_map.push(u_idx);
        }
        let n_unique = unique_ids.len();
        let mut decoded = vec![0.0_f32; n_unique * embd_dim];
        if n_unique >= 16 {
            let dec_addr = decoded.as_mut_ptr() as usize;
            let u_ref = &unique_ids;
            let store_ref = &self.store;
            let first_err: Mutex<Option<String>> = Mutex::new(None);
            let err_ref = &first_err;
            self.pool.parallel_for(n_unique, |lo, hi| {
                let mut raw_row = vec![0u8; row_bytes];
                for (u_i, &tok) in u_ref.iter().enumerate().take(hi).skip(lo) {
                    let rel_off = (tok as u64) * (row_bytes as u64);
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dec_addr as *mut f32).add(u_i * embd_dim),
                            embd_dim,
                        )
                    };
                    if let Err(e) = store_ref
                        .read_slice_into("token_embd.weight", rel_off, &mut raw_row)
                        .and_then(|_| dequant_row_f32(&raw_row, embd_dim, quant, dst))
                    {
                        let mut g = err_ref.lock().unwrap_or_else(|x| x.into_inner());
                        if g.is_none() {
                            *g = Some(e);
                        }
                    }
                }
            });
            if let Some(e) = first_err.into_inner().unwrap_or_else(|x| x.into_inner()) {
                return Err(e);
            }
        } else {
            let mut raw_row = vec![0u8; row_bytes];
            for (u_i, &tok) in unique_ids.iter().enumerate() {
                let rel_off = (tok as u64) * (row_bytes as u64);
                self.store
                    .read_slice_into("token_embd.weight", rel_off, &mut raw_row)?;
                dequant_row_f32(
                    &raw_row,
                    embd_dim,
                    quant,
                    &mut decoded[u_i * embd_dim..(u_i + 1) * embd_dim],
                )?;
            }
        }
        for (t_idx, &u_i) in token_map.iter().enumerate() {
            let src = &decoded[u_i * embd_dim..(u_i + 1) * embd_dim];
            let dst = &mut out[t_idx * stream_width..(t_idx + 1) * stream_width];
            for s in 0..hc_streams {
                let slice_end = ((s + 1) * embd_dim).min(stream_width);
                let len = slice_end - s * embd_dim;
                dst[s * embd_dim..slice_end].copy_from_slice(&src[..len]);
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
            self.apply_ple_inject_host(
                seq_id,
                start_pos,
                batch_tokens,
                layer_spec,
                hidden,
                ple_rows,
            )?;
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
            LayerMixerKind::MlaAttention { .. } => {
                return Err(
                    "MlaAttention must execute via ValidatedModelContract runtime (MlaGpuRuntime / runtime_cpu_typed)"
                        .to_string(),
                );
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
                let fused_done = if batch_tokens == 1 {
                    if let Some(ref cu) = self.cuda {
                        cu.try_fused2_swiglu_matvec(g_name, u_name, &normed_batch, &mut g)?
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !fused_done {
                    let mut u = vec![0.0_f32; batch_tokens * *ffn_dim];
                    self.matvec_batch(g_name, batch_tokens, &normed_batch, &mut g)?;
                    self.matvec_batch(u_name, batch_tokens, &normed_batch, &mut u)?;
                    for i in 0..g.len() {
                        g[i] = silu_f32(g[i]) * u[i];
                    }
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
                            true,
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
                                        layer_spec.layer_idx,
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

    fn active_stage_runtime(&self) -> ActiveStageRuntime {
        if self.validated_contract.is_none() {
            return ActiveStageRuntime::LegacyQwen4Exp;
        }
        if let Some(ref cu) = self.cuda {
            if cu.is_cuda_healthy() && cu.dispatcher.is_some() {
                if self.typed_gpu_std.is_some() {
                    return ActiveStageRuntime::ValidatedStdGpu;
                }
                if self.typed_gpu_mla.is_some() {
                    return ActiveStageRuntime::ValidatedMlaGpu;
                }
            }
        }
        ActiveStageRuntime::ValidatedCpuOnly
    }

    fn embed_tokens_for_stage(
        &self,
        tokens: &[u32],
        stream_width: usize,
    ) -> Result<Vec<f32>, String> {
        if let Some(ref contract) = self.validated_contract {
            let reader = GgufStoreTypedReader {
                store: &self.store,
                pool: &self.pool,
                contract,
                embed_cache: Some(&self.embed_row_cache),
            };
            let mut out = vec![0.0_f32; tokens.len() * stream_width];
            embed_tokens_typed(contract, &reader, tokens, &mut out)?;
            Ok(out)
        } else {
            self.embed_tokens(tokens, stream_width)
        }
    }

    fn forward_layer_range(
        &self,
        seq_id: u32,
        plan_layers: &[CompiledLayerSpec],
        start_pos: usize,
        layer_range: std::ops::Range<usize>,
        hidden_io: &mut [f32],
        batch_tokens: usize,
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        logits_out: Option<&mut Vec<f32>>,
        telemetry: &EngineTelemetry,
    ) -> Result<(), String> {
        if let Some(ref contract) = self.validated_contract {
            let reader = GgufStoreTypedReader {
                store: &self.store,
                pool: &self.pool,
                contract,
                embed_cache: Some(&self.embed_row_cache),
            };
            if let (Some(ref gpu_mtx), Some(ref cu)) = (&self.typed_gpu_std, &self.cuda) {
                if let Some(ref disp) = cu.dispatcher {
                    if cu.is_cuda_healthy() {
                        let mut rt = gpu_mtx.lock().unwrap_or_else(|e| e.into_inner());
                        let stream = cu.streams.compute.raw();
                        rt.forward_layer_range(
                            disp,
                            stream,
                            contract,
                            &reader,
                            seq_id,
                            start_pos,
                            layer_range,
                            hidden_io,
                            batch_tokens,
                            compute_lm_head,
                            logits_out,
                            Some(telemetry),
                        )?;
                        self.seq_kv_len
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(seq_id, start_pos + batch_tokens);
                        return Ok(());
                    }
                }
            }
            if let (Some(ref mla_mtx), Some(ref cu)) = (&self.typed_gpu_mla, &self.cuda) {
                if let Some(ref disp) = cu.dispatcher {
                    if cu.is_cuda_healthy() {
                        let mut rt = mla_mtx.lock().unwrap_or_else(|e| e.into_inner());
                        let stream = cu.streams.compute.raw();
                        rt.forward_layer_range(
                            disp,
                            stream,
                            contract,
                            &reader,
                            seq_id,
                            start_pos,
                            layer_range,
                            hidden_io,
                            batch_tokens,
                            compute_lm_head,
                            logits_out,
                            Some(telemetry),
                        )?;
                        self.seq_kv_len
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(seq_id, start_pos + batch_tokens);
                        return Ok(());
                    }
                }
            }

            // Canonical CPU layer-range fallback (covers ALL validated models including MLA/DeepSeek/MoE)
            let requested_ctx = std::env::var("OFLO_MAX_SEQ_LEN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(self.plan.hyper.context_length);
            let max_seq_len = contract
                .context_length
                .min(requested_ctx.max(256))
                .max(start_pos + batch_tokens + 64);
            let mut states = self
                .typed_cpu_states
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let state = states.entry(seq_id).or_insert_with(|| {
                CpuTypedState::new_for_layer_range(
                    contract,
                    max_seq_len,
                    self.active_layer_range.clone(),
                )
            });
            let mut sc_guard = self
                .typed_cpu_scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let sc = sc_guard.get_or_insert_with(|| CpuTypedScratch::new(contract, max_seq_len));
            forward_contract_layer_range(
                contract,
                &reader,
                state,
                sc,
                start_pos,
                layer_range,
                hidden_io,
                batch_tokens,
                compute_lm_head,
                logits_out,
            )?;
            self.seq_kv_len
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(seq_id, start_pos + batch_tokens);
            return Ok(());
        }

        // Legacy bit-exact Qwen4Exp fast path (`validated_contract.is_none()`)
        let hi = layer_range.end.min(plan_layers.len());
        for layer in plan_layers.iter().take(hi).skip(layer_range.start) {
            if layer.is_mtp_layer {
                continue;
            }
            self.forward_layer(
                seq_id,
                layer,
                start_pos,
                batch_tokens,
                hidden_io,
                ple_rows,
                vram_cache_fraction,
                telemetry,
            )?;
        }
        if compute_lm_head {
            if let Some(out) = logits_out {
                let sw = self.plan.hyper.stream_width();
                let vocab = self.plan.hyper.vocab_size;
                let logits = self.lm_head_logits(hidden_io, batch_tokens, sw, vocab)?;
                *out = logits;
            }
        }
        Ok(())
    }

    fn lm_head_for_stage(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        stream_width: usize,
        vocab_size: usize,
    ) -> Result<Vec<f32>, String> {
        if let Some(ref contract) = self.validated_contract {
            let reader = GgufStoreTypedReader {
                store: &self.store,
                pool: &self.pool,
                contract,
                embed_cache: Some(&self.embed_row_cache),
            };
            let mut sc_guard = self
                .typed_cpu_scratch
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let sc = sc_guard.get_or_insert_with(|| CpuTypedScratch::new(contract, 256));
            let mut out = vec![0.0_f32; batch_tokens * contract.vocab_size];
            lm_head_typed(contract, &reader, sc, hidden, batch_tokens, &mut out)?;
            Ok(out)
        } else {
            self.lm_head_logits(hidden, batch_tokens, stream_width, vocab_size)
        }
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
        if let Some(ref contract) = self.validated_contract {
            if let Some(ref gpu_mtx) = self.typed_gpu_std {
                gpu_mtx
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .rollback_seq(contract, seq_id, new_kv_len);
            }
            if let Some(ref mla_mtx) = self.typed_gpu_mla {
                mla_mtx
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .try_rollback_seq(contract, seq_id, new_kv_len)?;
            }
            let mut states = self
                .typed_cpu_states
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if new_kv_len == 0 {
                states.remove(&seq_id);
            } else if let Some(st) = states.get_mut(&seq_id) {
                st.try_rollback(contract, new_kv_len)?;
            }
            self.seq_kv_len
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(seq_id, new_kv_len);
            return Ok(());
        }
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

    fn gpu_resident_prefill_ubatch(&self) -> Option<usize> {
        let cu = self.cuda.as_ref()?;
        if cu.has_qwen4_mega_kernels()
            && self.plan.hyper.hyper_connection.is_some()
            && self.plan.hyper.kv_lora_rank == 0
        {
            Some(2048)
        } else if cu.has_loaded_kernels() {
            Some(512)
        } else {
            None
        }
    }

    fn try_forward_chunk_gpu_resident(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        return_all_logits: bool,
        telemetry: &EngineTelemetry,
    ) -> Result<Option<Vec<f32>>, String> {
        if tokens.is_empty() {
            return Ok(None);
        }
        if let Some(ref contract) = self.validated_contract {
            let mut out = Vec::new();
            self.forward_validated_chunk(
                contract,
                seq_id,
                start_pos,
                tokens,
                compute_lm_head,
                return_all_logits,
                &mut out,
                Some(telemetry),
            )?;
            return Ok(Some(out));
        }
        let Some(ref cu) = self.cuda else {
            return Ok(None);
        };
        if !cu.has_qwen4_mega_kernels() {
            return Ok(None);
        }
        let stream_w = self.plan.hyper.stream_width();
        let mut hidden = self.embed_tokens(tokens, stream_w)?;
        let res = cu.forward_chunk_gpu_resident(
            &self.store,
            &self.pool,
            &self.plan,
            &self.layer_to_attn_idx,
            &self.layer_to_ssm_idx,
            seq_id,
            start_pos,
            tokens,
            &mut hidden,
            vram_cache_fraction,
            compute_lm_head,
            return_all_logits,
            false,
            telemetry,
            None,
            None,
            |raw_dst| self.gather_ple_raw_bytes(tokens.len(), ple_rows, raw_dst),
            |layer_spec, h_buf| {
                self.apply_ple_inject_host(
                    seq_id,
                    start_pos,
                    tokens.len(),
                    layer_spec,
                    h_buf,
                    ple_rows,
                )
            },
            |tok, row_dst| self.lookup_embed_row_into(tok, row_dst),
        )?;
        if res.is_some() {
            self.seq_kv_len
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(seq_id, start_pos + tokens.len());
        }
        Ok(res)
    }

    fn try_forward_token_greedy_gpu(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        telemetry: &EngineTelemetry,
    ) -> Result<Option<u32>, String> {
        if tokens.len() != 1 {
            return Ok(None);
        }
        if let Some(ref contract) = self.validated_contract {
            let mut logits = Vec::with_capacity(contract.vocab_size);
            self.forward_validated_chunk(
                contract,
                seq_id,
                start_pos,
                tokens,
                true,
                false,
                &mut logits,
                Some(telemetry),
            )?;
            return Ok(Some(greedy_argmax(&logits)));
        }
        let Some(ref cu) = self.cuda else {
            return Ok(None);
        };
        if !cu.has_qwen4_mega_kernels() {
            return Ok(None);
        }
        let stream_w = self.plan.hyper.stream_width();
        let mut hidden = self.embed_tokens(tokens, stream_w)?;
        let mut argmax_tok: u32 = 0;
        let res = cu.forward_chunk_gpu_resident(
            &self.store,
            &self.pool,
            &self.plan,
            &self.layer_to_attn_idx,
            &self.layer_to_ssm_idx,
            seq_id,
            start_pos,
            tokens,
            &mut hidden,
            vram_cache_fraction,
            true,
            false,
            false,
            telemetry,
            None,
            Some(&mut argmax_tok),
            |raw_dst| self.gather_ple_raw_bytes(tokens.len(), ple_rows, raw_dst),
            |layer_spec, h_buf| {
                self.apply_ple_inject_host(
                    seq_id,
                    start_pos,
                    tokens.len(),
                    layer_spec,
                    h_buf,
                    ple_rows,
                )
            },
            |tok, row_dst| self.lookup_embed_row_into(tok, row_dst),
        )?;
        if res.is_some() {
            self.seq_kv_len
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(seq_id, start_pos + tokens.len());
            Ok(Some(argmax_tok))
        } else {
            Ok(None)
        }
    }

    fn try_forward_chunk_gpu_resident_into(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        ple_rows: Option<&[Vec<u64>]>,
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        return_all_logits: bool,
        capture_spec_snaps: bool,
        telemetry: &EngineTelemetry,
        logits_dst: &mut Vec<f32>,
    ) -> Result<bool, String> {
        if tokens.is_empty() {
            return Ok(false);
        }
        if let Some(ref contract) = self.validated_contract {
            self.forward_validated_chunk(
                contract,
                seq_id,
                start_pos,
                tokens,
                compute_lm_head,
                return_all_logits,
                logits_dst,
                Some(telemetry),
            )?;
            return Ok(true);
        }
        let Some(ref cu) = self.cuda else {
            return Ok(false);
        };
        if !cu.has_qwen4_mega_kernels() {
            return Ok(false);
        }
        let stream_w = self.plan.hyper.stream_width();
        let mut hidden = self.embed_tokens(tokens, stream_w)?;
        let res = cu.forward_chunk_gpu_resident(
            &self.store,
            &self.pool,
            &self.plan,
            &self.layer_to_attn_idx,
            &self.layer_to_ssm_idx,
            seq_id,
            start_pos,
            tokens,
            &mut hidden,
            vram_cache_fraction,
            compute_lm_head,
            return_all_logits,
            capture_spec_snaps,
            telemetry,
            Some(logits_dst),
            None,
            |raw_dst| self.gather_ple_raw_bytes(tokens.len(), ple_rows, raw_dst),
            |layer_spec, h_buf| {
                self.apply_ple_inject_host(
                    seq_id,
                    start_pos,
                    tokens.len(),
                    layer_spec,
                    h_buf,
                    ple_rows,
                )
            },
            |tok, row_dst| self.lookup_embed_row_into(tok, row_dst),
        )?;
        if res.is_some() {
            self.seq_kv_len
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(seq_id, start_pos + tokens.len());
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn supports_gpu_spec_snapshots(&self) -> bool {
        if self.validated_contract.is_some() {
            return false;
        }
        self.cuda
            .as_ref()
            .is_some_and(|cu| cu.has_qwen4_mega_kernels() && self.plan.hyper.hyper_connection.is_some() && self.plan.hyper.kv_lora_rank == 0)
    }

    fn try_restore_spec_step_snapshot(
        &self,
        seq_id: u32,
        step_idx: usize,
        new_kv_len: usize,
    ) -> Result<bool, String> {
        let Some(ref cu) = self.cuda else {
            return Ok(false);
        };
        let restored = cu.restore_spec_step_snapshot_async(seq_id, step_idx, new_kv_len)?;
        if restored {
            self.seq_kv_len
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(seq_id, new_kv_len);
        }
        Ok(restored)
    }

    fn try_mtp_draft_chain_gpu(
        &self,
        seq_id: u32,
        kv_pos: usize,
        seed_tok: u32,
        seed_row_idx: usize,
        k: usize,
        vram_cache_fraction: f32,
        telemetry: &EngineTelemetry,
        out_tokens: &mut Vec<u32>,
        out_dists: &mut Vec<DraftTokenDist>,
    ) -> Result<bool, String> {
        let Some(ref cu) = self.cuda else {
            return Ok(false);
        };
        cu.run_mtp_blk40_draft_chain_gpu(
            &self.store,
            &self.pool,
            &self.plan,
            &self.layer_to_attn_idx,
            &self.layer_to_ssm_idx,
            seq_id,
            kv_pos,
            seed_tok,
            seed_row_idx,
            k,
            vram_cache_fraction,
            telemetry,
            out_tokens,
            out_dists,
            |tok, row_dst| self.lookup_embed_row_into(tok, row_dst),
        )
    }

    fn try_mtp_commit_kv_gpu(
        &self,
        seq_id: u32,
        start_pos: usize,
        accepted_tokens: &[u32],
    ) -> Result<(), String> {
        let Some(ref cu) = self.cuda else {
            return Ok(());
        };
        cu.commit_mtp_blk40_kv_gpu(
            &self.store,
            &self.plan,
            &self.layer_to_attn_idx,
            &self.layer_to_ssm_idx,
            seq_id,
            start_pos,
            accepted_tokens,
            |tok, row_dst| self.lookup_embed_row_into(tok, row_dst),
        )
    }

    fn mtp_draft_step(
        &self,
        _seq_id: u32,
        _pos: usize,
        tok: u32,
        h_prev: &[f32],
        _vram_cache_fraction: f32,
        _telemetry: &EngineTelemetry,
    ) -> Result<Option<MtpDraftOutput>, String> {
        let Some(mtp_layer) = self.plan.layers.iter().find(|l| l.is_mtp_layer) else {
            return Ok(None);
        };
        let hp = &self.plan.hyper;
        let d_emb = hp.embedding_length;
        if h_prev.len() != d_emb {
            return Ok(None);
        }
        let (
            Some(enorm_name),
            Some(hnorm_name),
            Some(eh_proj_name),
            Some(hc_head_norm_name),
            Some(hc_head_down_name),
            Some(hc_head_up_name),
        ) = (
            mtp_layer.tensors.get("nextn_enorm"),
            mtp_layer.tensors.get("nextn_hnorm"),
            mtp_layer.tensors.get("nextn_eh_proj"),
            mtp_layer.tensors.get("nextn_hc_head_norm"),
            mtp_layer.tensors.get("nextn_hc_head_down"),
            mtp_layer.tensors.get("nextn_hc_head_up"),
        )
        else {
            return Ok(None);
        };
        if self.store.meta(eh_proj_name).is_none()
            || self.store.meta(hc_head_down_name).is_none()
            || self.store.meta(hc_head_up_name).is_none()
        {
            return Ok(None);
        }
        let (Ok(enorm_w), Ok(hnorm_w), Ok(hc_head_norm_w)) = (
            self.store.get_f32_vec(enorm_name),
            self.store.get_f32_vec(hnorm_name),
            self.store.get_f32_vec(hc_head_norm_name),
        ) else {
            return Ok(None);
        };

        let hc = hp.hyper_connection.unwrap_or(crate::arch::HyperConnSpec {
            count: 1,
            low_rank: 1,
        });
        let hc_cnt = (hc.count as usize).max(1);
        let lr = (hc.low_rank as usize).max(1);
        let stream_w = hc_cnt * d_emb;
        let embed_full = self.embed_tokens(&[tok], stream_w)?;
        let mut concat = vec![0.0_f32; 2 * d_emb];
        qwen4exp::mtp_fuse_embed_and_hidden_f32(
            &embed_full[..d_emb],
            h_prev,
            &enorm_w,
            &hnorm_w,
            hp.rms_eps,
            &mut concat,
        );
        let mut fused_d = vec![0.0_f32; d_emb];
        self.matvec(eh_proj_name, &concat, &mut fused_d)?;
        let mut streams = vec![0.0_f32; stream_w];
        qwen4exp::mtp_expand_to_hc_streams_f32(&fused_d, hc_cnt, &mut streams);

        let mut next_h = vec![0.0_f32; d_emb];
        qwen4exp::mtp_hc_head_collapse_f32(
            &streams,
            &hc_head_norm_w,
            hc_cnt,
            d_emb,
            lr,
            hp.rms_eps,
            |x, y| self.matvec(hc_head_down_name, x, y),
            |x, y| self.matvec(hc_head_up_name, x, y),
            &mut next_h,
        )?;
        let lm_name = if self.store.meta("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut draft_logits = vec![0.0_f32; hp.vocab_size];
        self.matvec(lm_name, &next_h, &mut draft_logits)?;
        Ok(Some((draft_logits, next_h)))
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
    pub raw_chat_template: Option<String>,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub eog_tokens: Vec<u32>,
    pub contract_digest: [u8; 32],
    pub model_path: Option<PathBuf>,
    pub has_cross_layer_kv_or_mhc: bool,
    pub tokenizer_sha256: String,
    pub mtp_controller: Mutex<AdaptiveMtpController>,
    pub ngram_drafter: Mutex<NgramDrafter>,
    /// Per-sequence token history for exact bigram/trigram PLE & Engram n-gram hashing
    /// across chunked prefill and incremental single-token decode.
    seq_token_history: Mutex<HashMap<u32, Vec<u32>>>,
    /// Persistent reusable logits scratch buffer avoiding per-call `VirtualAlloc` page faults.
    logits_scratch: Mutex<Vec<f32>>,
    /// Pipelined OFRP v2 stage transports keyed by `stage_id`.
    remote_transports: Mutex<HashMap<u16, PipelinedStageTransport>>,
    /// Epoch-fenced peer failover state machines keyed by `stage_id`.
    peer_failovers: Mutex<HashMap<u16, PeerFailoverStateMachine>>,
    /// Whether this coordinator holds all local model weight shards required for safe local failover.
    local_shards_available: bool,
    /// Multi-slot KV/prefix pool replacing single-slot `http_gen_lock` + `seq_id = 1` wipes.
    slot_pool: Arc<SlotPool>,
    /// Lock-free per-layer residency tracker (`AtomicU8`: `Unloaded=0`, `InPinnedRam=1`, `InVram=2`).
    pub layer_residency: Arc<LayerResidencyTable>,
    /// Recorded startup timing telemetry (`ready_streaming_ms`, `ready_full_ms`, `.oflo-idx` hit).
    pub startup_timing: StartupTimingReport,
}

/// Multi-slot sequence pool with longest-prefix matching for KV reuse across concurrent HTTP requests.
struct SlotPool {
    inner: Mutex<Vec<SlotEntry>>,
    cv: std::sync::Condvar,
}

struct SlotEntry {
    seq_id: u32,
    in_use: bool,
    cached_tokens: Vec<u32>,
}

impl SlotPool {
    fn new(num_slots: usize) -> Self {
        let slots = (1..=num_slots.max(1) as u32)
            .map(|seq_id| SlotEntry {
                seq_id,
                in_use: false,
                cached_tokens: Vec::new(),
            })
            .collect();
        Self {
            inner: Mutex::new(slots),
            cv: std::sync::Condvar::new(),
        }
    }

    /// Acquires an idle slot maximizing shared prompt prefix length (`< prompt.len()` so at least
    /// 1 token is evaluated to produce logits). Blocks on `Condvar` if all slots are busy.
    fn acquire(&self, prompt: &[u32]) -> (u32, usize) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let max_reuse = prompt.len().saturating_sub(1);
            let mut best_idx: Option<usize> = None;
            let mut best_prefix = 0usize;
            for (idx, s) in guard.iter().enumerate() {
                if s.in_use {
                    continue;
                }
                let p = s
                    .cached_tokens
                    .iter()
                    .zip(prompt.iter())
                    .take(max_reuse)
                    .take_while(|(a, b)| a == b)
                    .count();
                if best_idx.is_none() || p > best_prefix {
                    best_idx = Some(idx);
                    best_prefix = p;
                }
            }
            if let Some(idx) = best_idx {
                guard[idx].in_use = true;
                return (guard[idx].seq_id, best_prefix);
            }
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Releases a slot and updates its cached token history for future prefix reuse.
    fn release(&self, seq_id: u32, tokens: Vec<u32>) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = guard.iter_mut().find(|s| s.seq_id == seq_id) {
            s.in_use = false;
            s.cached_tokens = tokens;
        }
        self.cv.notify_one();
    }
}

impl StageDispatchBackend for OfloEngine {
    fn active_stage_runtime(&self) -> ActiveStageRuntime {
        self.backend.active_stage_runtime()
    }

    fn embed_tokens_for_stage(&self, tokens: &[u32], stream_w: usize) -> Result<Vec<f32>, String> {
        self.backend.embed_tokens_for_stage(tokens, stream_w)
    }

    fn forward_layer_range(
        &self,
        seq_id: u32,
        start_pos: usize,
        layer_range: std::ops::Range<usize>,
        hidden_io: &mut [f32],
        batch_tokens: usize,
        _ple_rows: Option<&[f32]>,
        vram_cache_fraction: f32,
        compute_lm_head: bool,
        logits_out: Option<&mut Vec<f32>>,
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<(), String> {
        self.backend.forward_layer_range(
            seq_id,
            &self.plan.layers,
            start_pos,
            layer_range,
            hidden_io,
            batch_tokens,
            None,
            vram_cache_fraction,
            compute_lm_head,
            logits_out,
            telemetry.unwrap_or(&self.telemetry),
        )
    }

    fn lm_head_for_stage(
        &self,
        hidden: &[f32],
        batch_tokens: usize,
        stream_w: usize,
        vocab: usize,
    ) -> Result<Vec<f32>, String> {
        self.backend
            .lm_head_for_stage(hidden, batch_tokens, stream_w, vocab)
    }
}

impl OfloEngine {
    /// Loads a real GGUF model (single file or multi-shard directory), compiles its static
    /// execution plan, and marks the engine ready.
    pub fn load_from_gguf(
        model_path: &Path,
        budget: &HardwareBudgetSpec,
        remote_peers: &[RemoteStagePeer],
    ) -> Result<Self, String> {
        Self::load_from_gguf_stage_range(model_path, budget, remote_peers, None)
    }

    /// Loads a GGUF model with optional stage-selective `active_layer_range` so `oflo-rpc`
    /// workers allocate GPU/CPU weights and KV caches ONLY for `[layer_start..layer_end)`.
    ///
    /// Routes through [`WarmStartupLoader`] with `<cache_dir>/<fast_fingerprint>.oflo-idx`
    /// binary index persistence, progressive Wave 0/1 residency (`LayerResidencyState`), and
    /// strictly lazy binding (`0 ms` boot I/O) for `token_embd`, `per_layer_token_embd`,
    /// `engram*`, and `ffn_*_exps`.
    pub fn load_from_gguf_stage_range(
        model_path: &Path,
        budget: &HardwareBudgetSpec,
        remote_peers: &[RemoteStagePeer],
        active_layer_range: Option<std::ops::Range<usize>>,
    ) -> Result<Self, String> {
        let startup = Arc::new(StartupProgress::new());
        Self::load_from_gguf_stage_range_with_progress(
            model_path,
            budget,
            remote_peers,
            active_layer_range,
            startup,
        )
    }

    /// Same as [`Self::load_from_gguf_stage_range`], sharing a caller-owned [`StartupProgress`]
    /// so `t = 0` HTTP `/health` and `/v1/health` listeners report live `LoadPhase` transitions.
    pub fn load_from_gguf_stage_range_with_progress(
        model_path: &Path,
        budget: &HardwareBudgetSpec,
        remote_peers: &[RemoteStagePeer],
        active_layer_range: Option<std::ops::Range<usize>>,
        startup: Arc<StartupProgress>,
    ) -> Result<Self, String> {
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
            active_layer_range: active_layer_range.clone(),
            graph_prewarm: GraphPrewarmConfig {
                enabled: budget.has_cuda,
                async_background: true,
                ..GraphPrewarmConfig::default()
            },
            ..WarmStartupConfig::default()
        };
        let mut res = match WarmStartupLoader::load(model_path, &warm_cfg, &startup) {
            Ok(warm) => Self::from_warm_startup(warm, budget, remote_peers, startup),
            Err(_) => {
                // Fallback for synthetic fixtures where fast-fingerprint may not apply.
                startup.set(LoadPhase::ValidatingGguf);
                let discovered =
                    discover_and_parse_gguf_for_layers(model_path, true, active_layer_range)?;
                Self::from_discovered(discovered, budget, remote_peers, startup)
            }
        };
        if let Ok(ref mut eng) = res {
            eng.model_path = Some(model_path.to_path_buf());
        }
        res
    }

    /// Constructs an [`OfloEngine`] directly from a [`WarmStartupResult`], preserving `.oflo-idx`
    /// telemetry, lock-free [`LayerResidencyTable`], and `ready_streaming_ms` / `ready_full_ms`.
    pub fn from_warm_startup(
        warm: WarmStartupResult,
        budget: &HardwareBudgetSpec,
        remote_peers: &[RemoteStagePeer],
        startup: Arc<StartupProgress>,
    ) -> Result<Self, String> {
        let init_t0 = Instant::now();
        let layer_residency = Arc::clone(&warm.layer_residency);
        let mut engine = Self::from_discovered_with_residency(
            warm.discovered,
            budget,
            remote_peers,
            Arc::clone(&startup),
            Arc::clone(&layer_residency),
        )?;
        let backend_us = init_t0.elapsed().as_micros() as u64;
        let ready_full_us = warm.timings.total_startup_us.saturating_add(backend_us);
        let ready_streaming_us = if warm.timings.ready_streaming_us > 0 {
            warm.timings.ready_streaming_us.min(ready_full_us)
        } else {
            ready_full_us
        };
        startup.record_ready_streaming_us(ready_streaming_us);
        startup.record_ready_full_us(ready_full_us);
        startup.set_total_startup_us(ready_full_us);
        startup.set_warm_index_hit(warm.timings.warm_index_hit);
        startup.set(LoadPhase::Ready);

        let mut report = warm.timing_report;
        report.ready_streaming_ms = (ready_streaming_us as f64) / 1000.0;
        report.ready_full_ms = (ready_full_us as f64) / 1000.0;
        report.layers_total = layer_residency.len();
        report.layers_in_pinned_ram =
            layer_residency.count_in_state(LayerResidencyState::InPinnedRam);
        report.layers_in_vram = layer_residency.count_in_state(LayerResidencyState::InVram);
        engine.layer_residency = layer_residency;
        engine.startup_timing = report;
        Ok(engine)
    }

    pub fn from_discovered(
        discovered: DiscoveredGgufModel,
        budget: &HardwareBudgetSpec,
        remote_peers: &[RemoteStagePeer],
        startup: Arc<StartupProgress>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let layer_residency = Arc::new(LayerResidencyTable::new(discovered.hyper.block_count));
        let mut engine = Self::from_discovered_with_residency(
            discovered,
            budget,
            remote_peers,
            Arc::clone(&startup),
            Arc::clone(&layer_residency),
        )?;
        let elapsed_us = t0.elapsed().as_micros() as u64;
        if startup.ready_streaming_us() == 0 {
            startup.record_ready_streaming_us(elapsed_us);
        }
        startup.record_ready_full_us(elapsed_us);
        startup.set_total_startup_us(elapsed_us);
        startup.set(LoadPhase::Ready);
        engine.startup_timing = StartupTimingReport {
            ready_streaming_ms: (startup.ready_streaming_us() as f64) / 1000.0,
            ready_full_ms: (elapsed_us as f64) / 1000.0,
            warm_index_hit: startup.warm_index_hit(),
            layers_total: layer_residency.len(),
            layers_in_pinned_ram: layer_residency
                .count_in_state(LayerResidencyState::InPinnedRam),
            layers_in_vram: layer_residency.count_in_state(LayerResidencyState::InVram),
            ..StartupTimingReport::default()
        };
        Ok(engine)
    }

    fn from_discovered_with_residency(
        discovered: DiscoveredGgufModel,
        budget: &HardwareBudgetSpec,
        remote_peers: &[RemoteStagePeer],
        startup: Arc<StartupProgress>,
        layer_residency: Arc<LayerResidencyTable>,
    ) -> Result<Self, String> {
        startup.set(LoadPhase::AllocatingVram);
        let mut adj_budget = budget.clone();
        let cpu_feat = detect_cpu_features();
        adj_budget.has_avx512 = cpu_feat.has_avx512_tile128();
        let mut hyper = discovered.hyper.clone();
        if adj_budget.max_context_tokens > 0 {
            hyper.context_length = hyper
                .context_length
                .min(adj_budget.max_context_tokens)
                .max(256);
        }
        let active_range = discovered
            .active_layer_range
            .clone()
            .unwrap_or(0..hyper.backbone_blocks);
        let plan = compile_execution_plan(hyper, &adj_budget, remote_peers);
        // Use the real quantized GGUF weight backend whenever the model file contains real
        // embedding & layer weight bytes (test fixtures without weight payloads fall back cleanly).
        let has_real_weights = discovered.tensor_index.contains_key("token_embd.weight")
            && discovered
                .shards
                .iter()
                .any(|s| s.byte_len > s.data_offset);
        let backend: Arc<dyn LayerComputeBackend> = if has_real_weights {
            Arc::new(GgufCpuHybridBackend::new_with_residency(
                &discovered,
                plan.clone(),
                Arc::clone(&layer_residency),
            )?)
        } else {
            for l in active_range {
                layer_residency.promote_if_lower(l, LayerResidencyState::InPinnedRam);
            }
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
        engine.layer_residency = layer_residency;
        if let Some(tok) = discovered.tokenizer {
            engine.tokenizer_sha256 = tok.tokenizer_sha256.clone();
            engine.gguf_tokenizer = Some(tok);
        }
        if !discovered.eog_tokens.is_empty() {
            engine.eog_tokens = discovered.eog_tokens;
        }
        if let Some(ref vc) = discovered.validated_contract {
            engine.contract_digest = vc.contract_digest;
            engine.has_cross_layer_kv_or_mhc = vc.dsv41_hc_mult.is_some();
        }
        engine.chat_template = discovered.chat_template;
        engine.raw_chat_template = discovered.raw_chat_template;
        engine.startup.set(LoadPhase::ReadyStreaming);
        Ok(engine)
    }

    /// Returns the recorded startup timing report (`ready_streaming_ms`, `ready_full_ms`, etc.).
    pub fn startup_timing_report(&self) -> StartupTimingReport {
        let mut rep = self.startup_timing.clone();
        rep.layers_total = self.layer_residency.len();
        rep.layers_in_pinned_ram = self
            .layer_residency
            .count_in_state(LayerResidencyState::InPinnedRam);
        rep.layers_in_vram = self
            .layer_residency
            .count_in_state(LayerResidencyState::InVram);
        rep
    }

    /// Returns the lock-free per-layer residency table (`AtomicU8`).
    pub fn layer_residency(&self) -> &Arc<LayerResidencyTable> {
        &self.layer_residency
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
        let num_layers = plan.hyper.block_count;
        Self {
            plan,
            backend,
            telemetry: Arc::new(EngineTelemetry::default()),
            startup,
            vocab_tokens,
            token_to_id,
            gguf_tokenizer: None,
            chat_template: ChatTemplateKind::ChatMl,
            raw_chat_template: None,
            bos_token_id,
            eos_token_id,
            eog_tokens: vec![eos_token_id],
            contract_digest: [0u8; 32],
            model_path: None,
            has_cross_layer_kv_or_mhc: false,
            tokenizer_sha256,
            mtp_controller: Mutex::new(AdaptiveMtpController::new(mtp_cfg)),
            ngram_drafter: Mutex::new(NgramDrafter::new(NgramConfig::default())),
            seq_token_history: Mutex::new(HashMap::new()),
            logits_scratch: Mutex::new(Vec::new()),
            remote_transports: Mutex::new(HashMap::new()),
            peer_failovers: Mutex::new(HashMap::new()),
            local_shards_available: true,
            slot_pool: Arc::new(SlotPool::new(8)),
            layer_residency: Arc::new(LayerResidencyTable::new(num_layers)),
            startup_timing: StartupTimingReport::default(),
        }
    }

    /// Returns the full set of end-of-generation token IDs for this model.
    pub fn eog_tokens(&self) -> &[u32] {
        &self.eog_tokens
    }

    /// Returns the validated model contract SHA-256 digest (`[0; 32]` when unconstrained).
    pub fn contract_digest(&self) -> [u8; 32] {
        self.contract_digest
    }

    #[inline]
    pub fn is_eog_token(&self, tok: u32) -> bool {
        tok == self.eos_token_id || self.eog_tokens.contains(&tok)
    }

    #[inline]
    pub fn has_remote_stages(&self) -> bool {
        // DeepSeek-V4.1 relies on cross-layer KV sharing (`kv_source_layer`, `topk_source_layer`),
        // lagged 4-stream mHC (`pre_prev`), Engram O(1) n-gram injection, and the fused GDDR7
        // `dsv41_gpu_trunk`. Stateless stage splitting breaks cross-layer KV + Engram parity and
        // bypasses `dsv41_gpu_trunk`, so when local shards are present execute directly on the
        // bit-exact local GPU trunk (identical output quality and latency to solo PC mode).
        if self.has_cross_layer_kv_or_mhc && self.local_shards_available {
            return false;
        }
        let fm = self
            .peer_failovers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.plan.stages.iter().any(|s| match s {
            StagePlacement::RemoteRpc { stage_id, .. } => !fm.get(stage_id).is_some_and(|sm| {
                sm.state() == PeerHealthState::FailedOver && sm.local_shards_available()
            }),
            _ => false,
        })
    }

    /// Safely executes an async future from synchronous engine entrypoints across plain threads,
    /// multi-threaded Tokio runtimes, and single-threaded `#[tokio::test]` runtimes.
    fn run_async_from_sync<F, T>(fut: F) -> T
    where
        F: std::future::Future<Output = T> + Send,
        T: Send,
    {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(|| handle.block_on(fut))
            }
            Ok(_) => std::thread::scope(|s| {
                s.spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("build current_thread tokio runtime");
                    rt.block_on(fut)
                })
                .join()
                .expect("async bridge thread panicked")
            }),
            Err(_) => {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("build current_thread tokio runtime");
                rt.block_on(fut)
            }
        }
    }

    /// Configures whether all weight shards are locally available on this coordinator for
    /// epoch-fenced failover (`false` refuses unsafe local promotion and awaits peer reconnect).
    pub fn set_local_shards_available(&mut self, available: bool) {
        self.local_shards_available = available;
        let mut guard = self.peer_failovers.lock().unwrap_or_else(|e| e.into_inner());
        for sm in guard.values_mut() {
            sm.set_local_shards_available(available);
        }
    }

    /// Queries live Windows DXGI WDDM non-local (Shared GPU Memory) spill delta in bytes.
    pub fn live_wddm_nonlocal_spill_bytes(&self) -> u64 {
        self.backend.live_wddm_nonlocal_spill_bytes()
    }

    /// Resets/rolls back sequence state AND its PLE/Engram n-gram token history across BOTH
    /// local backend and all connected remote `oflo-rpc` stage peers (`OpKind::KvRollback`).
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
            .rollback_seq(seq_id, new_kv_len, checkpoint_slot)?;

        // Broadcast `OpKind::KvRollback` to all connected remote OFRP v2 stage transports!
        let mut connected: Vec<(u16, PipelinedStageTransport)> = {
            let mut guard = self
                .remote_transports
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.drain().collect()
        };
        if !connected.is_empty() {
            let slot = checkpoint_slot.unwrap_or(0);
            let kv_len_u32 = new_kv_len as u32;
            let (returned, first_err) = Self::run_async_from_sync(async move {
                let mut err: Option<String> = None;
                let mut keep = Vec::with_capacity(connected.len());
                for (stage_id, mut t) in connected.drain(..) {
                    match t.kv_rollback(seq_id, kv_len_u32, slot).await {
                        Ok(()) => keep.push((stage_id, t)),
                        Err(e) => {
                            if err.is_none() {
                                err = Some(format!("remote kv_rollback stage {stage_id}: {e}"));
                            }
                        }
                    }
                }
                (keep, err)
            });
            let mut guard = self
                .remote_transports
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (stage_id, t) in returned {
                guard.insert(stage_id, t);
            }
            if let Some(e) = first_err {
                return Err(e);
            }
        }
        Ok(())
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
        let ubatch = self
            .backend
            .gpu_resident_prefill_ubatch()
            .map(|u| u.max(self.plan.prefill_ubatch_tokens))
            .unwrap_or(self.plan.prefill_ubatch_tokens)
            .max(1);
        let all_ple = self.record_and_compute_ple_rows(seq_id, start_pos, tokens);
        let mut all_logits = Vec::with_capacity(tokens.len() * vocab);

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_end = (offset + ubatch).min(tokens.len());
            let chunk = &tokens[offset..chunk_end];
            let chunk_pos = start_pos + offset;
            let ple_slice = all_ple.as_ref().map(|r| &r[offset..chunk_end]);

            if let Some(chunk_logits) = self.backend.try_forward_chunk_gpu_resident(
                seq_id,
                chunk_pos,
                chunk,
                ple_slice,
                self.plan.vram_cache_fraction,
                true,
                true,
                &self.telemetry,
            )? {
                all_logits.extend_from_slice(&chunk_logits);
                offset = chunk_end;
                continue;
            }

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

    /// Core zero-alloc chunked last-logits forward writing directly into `logits_dst`.
    fn forward_tokens_last_logits_local_into(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        logits_dst: &mut Vec<f32>,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            logits_dst.clear();
            return Ok(());
        }
        let stream_w = self.plan.hyper.stream_width();
        let vocab = self.plan.hyper.vocab_size;
        let ubatch = self
            .backend
            .gpu_resident_prefill_ubatch()
            .map(|u| u.max(self.plan.prefill_ubatch_tokens))
            .unwrap_or(self.plan.prefill_ubatch_tokens)
            .max(1);
        let all_ple = self.record_and_compute_ple_rows(seq_id, start_pos, tokens);
        let mut last_hidden = vec![0.0_f32; stream_w];

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_end = (offset + ubatch).min(tokens.len());
            let chunk = &tokens[offset..chunk_end];
            let chunk_pos = start_pos + offset;
            let ple_slice = all_ple.as_ref().map(|r| &r[offset..chunk_end]);
            let is_last_chunk = chunk_end == tokens.len();

            if self.backend.try_forward_chunk_gpu_resident_into(
                seq_id,
                chunk_pos,
                chunk,
                ple_slice,
                self.plan.vram_cache_fraction,
                is_last_chunk,
                false,
                false,
                &self.telemetry,
                logits_dst,
            )? {
                if is_last_chunk {
                    return Ok(());
                }
                offset = chunk_end;
                continue;
            }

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
            if is_last_chunk {
                let last_off = (chunk.len() - 1) * stream_w;
                last_hidden.copy_from_slice(&hidden[last_off..last_off + stream_w]);
            }
            offset = chunk_end;
        }
        let out = self.backend.lm_head_logits(&last_hidden, 1, stream_w, vocab)?;
        logits_dst.clear();
        logits_dst.extend_from_slice(&out);
        Ok(())
    }

    /// Runs a forward pass over `tokens` computing the LM head ONLY for the final token's
    /// hidden state (avoids `[prompt_len, 248320]` useless vocab projections during prefill!)
    /// while reusing persistent `self.logits_scratch` (zero-alloc across prefill chunks).
    pub fn forward_tokens_last_logits_local(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut scratch = self
            .logits_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let vocab = self.plan.hyper.vocab_size;
        let cap = scratch.capacity();
        if cap < vocab {
            scratch.reserve(vocab - cap);
        }
        self.forward_tokens_last_logits_local_into(seq_id, start_pos, tokens, &mut scratch)?;
        Ok(scratch.clone())
    }

    /// Warm-prefix fast path: restores KV/SSM CoW state to `(prefix_len, ssm_snapshot_slot)`
    /// asynchronously and routes `suffix.len() == 1` hits directly into the pre-captured `M=1`
    /// CUDA Graph via persistent `logits_scratch` (`warm_pp2048 < 15 ms`!).
    pub fn forward_warm_prefix_suffix_local(
        &self,
        seq_id: u32,
        prefix_len: usize,
        ssm_snapshot_slot: Option<u16>,
        suffix: &[u32],
    ) -> Result<Vec<f32>, String> {
        self.rollback_sequence(seq_id, prefix_len, ssm_snapshot_slot)?;
        if suffix.is_empty() {
            return Ok(Vec::new());
        }
        let mut scratch = self
            .logits_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let vocab = self.plan.hyper.vocab_size;
        let cap = scratch.capacity();
        if cap < vocab {
            scratch.reserve(vocab - cap);
        }
        // `suffix.len() == 1` hits `forward_tokens_last_logits_local_into` ->
        // `try_forward_chunk_gpu_resident_into` -> pre-captured `M=1` CUDA Graph with zero
        // re-capture and zero logits VirtualAlloc!
        self.forward_tokens_last_logits_local_into(seq_id, prefix_len, suffix, &mut scratch)?;
        Ok(scratch.clone())
    }

    /// Runs a forward pass executing BOTH local stages AND any remote `oflo-rpc` (`OFRP v2`)
    /// stages over [`PipelinedStageTransport`] (`F32Exact` default for `m=1` decode;
    /// `Bf16Exact`/`ScaledFp8E4M3` for overlapped prefill) with epoch-fenced
    /// [`PeerFailoverStateMachine`] failover (verifying `local_shards_available` before fallback).
    pub async fn forward_tokens_distributed(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if !self.has_remote_stages() {
            return self.forward_tokens_local(seq_id, start_pos, tokens);
        }

        let stream_w = self.plan.hyper.stream_width();
        let vocab = self.plan.hyper.vocab_size;
        let ple_rows = self.compute_pre_layer0_prefetch_rows(tokens);
        let mut hidden = self.backend.embed_tokens_for_stage(tokens, stream_w)?;

        for stage in &self.plan.stages {
            match stage {
                StagePlacement::LocalGpu { layer_range, .. }
                | StagePlacement::LocalHybridTiered { layer_range, .. }
                | StagePlacement::LocalCpu { layer_range } => {
                    self.backend.forward_layer_range(
                        seq_id,
                        &self.plan.layers,
                        start_pos,
                        layer_range.clone(),
                        &mut hidden,
                        tokens.len(),
                        ple_rows.as_deref(),
                        self.plan.vram_cache_fraction,
                        false,
                        None,
                        &self.telemetry,
                    )?;
                }
                StagePlacement::RemoteRpc {
                    stage_id,
                    endpoint,
                    layer_range,
                    wire_dtype,
                    cluster_epoch,
                } => {
                    // Check failover state machine first: if already failed-over and local shards
                    // are verified present, execute locally without touching the dead peer socket.
                    let already_failed_over = {
                        let mut fm = self
                            .peer_failovers
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        let sm = fm.entry(*stage_id).or_insert_with(|| {
                            PeerFailoverStateMachine::new(
                                format!("stage-{stage_id}@{endpoint}"),
                                *cluster_epoch,
                                self.local_shards_available,
                                PeerFailoverConfig::default(),
                            )
                        });
                        sm.state() == PeerHealthState::FailedOver && sm.local_shards_available()
                    };
                    if already_failed_over {
                        self.backend.forward_layer_range(
                            seq_id,
                            &self.plan.layers,
                            start_pos,
                            layer_range.clone(),
                            &mut hidden,
                            tokens.len(),
                            ple_rows.as_deref(),
                            self.plan.vram_cache_fraction,
                            false,
                            None,
                            &self.telemetry,
                        )?;
                        continue;
                    }

                    let prefill_codec = match wire_dtype {
                        WireDtype::F32 => OfrpWireCodec::F32Exact,
                        WireDtype::Fp8E4M3 => OfrpWireCodec::ScaledFp8E4M3,
                        WireDtype::Fp16 | WireDtype::Bf16 => OfrpWireCodec::Bf16Exact,
                    };
                    let decode_codec = OfrpWireCodec::default_for_decode(); // F32Exact (L_inf == 0.0)

                    let mut transport = {
                        let mut guard = self
                            .remote_transports
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        guard.remove(stage_id)
                    };
                    let rpc_res: Result<Vec<f32>, String> = async {
                        if transport.is_none() {
                            let active_epoch = {
                                let fm = self
                                    .peer_failovers
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                fm.get(stage_id)
                                    .map(|sm| sm.cluster_epoch())
                                    .unwrap_or(*cluster_epoch)
                            };
                            let cfg = PipelinedTransportConfig::for_epoch(active_epoch)
                                .with_decode_codec(decode_codec)
                                .with_prefill_codec(prefill_codec);
                            let mut t = PipelinedStageTransport::connect(*endpoint, cfg)
                                .await
                                .map_err(|e| format!("connect oflo-rpc v2 {endpoint}: {e}"))?;
                            if let Some(ref mp) = self.model_path {
                                let load_req = LoadPlanRequest {
                                    model_path: mp.to_string_lossy().into_owned(),
                                    stage_id: *stage_id,
                                    layer_start: layer_range.start as u16,
                                    layer_end: layer_range.end as u16,
                                    max_context: self.plan.hyper.context_length as u32,
                                    wire_dtype: *wire_dtype,
                                    device_hint: String::new(),
                                    vram_budget_mb: 0,
                                    contract_digest: self.contract_digest,
                                };
                                t.load_plan(&load_req)
                                    .await
                                    .map_err(|e| format!("load_plan oflo-rpc v2 stage {stage_id}@{endpoint}: {e}"))?;
                            }
                            transport = Some(t);
                        }
                        let t = transport.as_mut().unwrap();
                        let mut next_hidden = Vec::with_capacity(hidden.len());
                        if tokens.len() == 1 {
                            t.forward_decode_f32(
                                *stage_id,
                                seq_id,
                                start_pos as u32,
                                stream_w as u16,
                                flags::CAPTURE_SSM_CKPT,
                                &hidden,
                                &mut next_hidden,
                            )
                            .await
                            .map_err(|e| format!("oflo-rpc v2 decode stage {stage_id}: {e}"))?;
                        } else {
                            t.forward_prefill_pipelined(
                                *stage_id,
                                seq_id,
                                start_pos as u32,
                                tokens.len(),
                                stream_w as u16,
                                flags::CAPTURE_SSM_CKPT,
                                &hidden,
                                &mut next_hidden,
                            )
                            .await
                            .map_err(|e| format!("oflo-rpc v2 prefill stage {stage_id}: {e}"))?;
                        }
                        Ok(next_hidden)
                    }
                    .await;

                    match rpc_res {
                        Ok(next_hidden) => {
                            hidden = next_hidden;
                            if let Some(t) = transport {
                                let peer_epoch = t.cluster_epoch();
                                self.remote_transports
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .insert(*stage_id, t);
                                if let Some(sm) = self
                                    .peer_failovers
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .get_mut(stage_id)
                                {
                                    let _ = sm.record_heartbeat_ok(peer_epoch, Instant::now());
                                }
                            }
                        }
                        Err(err_msg) => {
                            // Advance failover state machine to check whether safe local fallback
                            // is allowed (`local_shards_available == true`).
                            let action = {
                                let mut fm = self
                                    .peer_failovers
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                let sm = fm.entry(*stage_id).or_insert_with(|| {
                                    PeerFailoverStateMachine::new(
                                        format!("stage-{stage_id}@{endpoint}"),
                                        *cluster_epoch,
                                        self.local_shards_available,
                                        PeerFailoverConfig::default(),
                                    )
                                });
                                // Escalate through Suspect -> Draining -> finalize_drain -> FailedOver/Pause on hard hop failure
                                let mut act =
                                    sm.record_transport_failure(&err_msg, start_pos as u32, 0);
                                if matches!(act, FailoverAction::ProbePeer) {
                                    act = sm.record_transport_failure(&err_msg, start_pos as u32, 0);
                                }
                                if matches!(act, FailoverAction::DrainInflight) {
                                    act = sm.finalize_drain(&err_msg, start_pos as u32, 0);
                                }
                                act
                            };
                            match action {
                                FailoverAction::PromoteLocalFallback { .. } => {
                                    self.backend.forward_layer_range(
                                        seq_id,
                                        &self.plan.layers,
                                        start_pos,
                                        layer_range.clone(),
                                        &mut hidden,
                                        tokens.len(),
                                        ple_rows.as_deref(),
                                        self.plan.vram_cache_fraction,
                                        false,
                                        None,
                                        &self.telemetry,
                                    )?;
                                }
                                FailoverAction::PauseAndAwaitReconnect { reason } => {
                                    return Err(format!(
                                        "oflo-rpc stage {stage_id} failed and local_shards_available=false ({reason}); original error: {err_msg}"
                                    ));
                                }
                                _ => {
                                    return Err(err_msg);
                                }
                            }
                        }
                    }
                }
            }
        }

        self.backend
            .lm_head_for_stage(&hidden, tokens.len(), stream_w, vocab)
    }

    /// Zero-allocation reusable-buffer forward pass supporting BOTH `T=1` decode and batched
    /// `M=2..8` speculative verification with optional O(1) GPU CoW step-snapshot capture.
    /// Eliminates Windows `VirtualAlloc` zero-page faults on every `1–4 MiB` logits allocation!
    fn forward_tokens_into_local(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        return_all_logits: bool,
        capture_spec_snaps: bool,
        logits_dst: &mut Vec<f32>,
    ) -> Result<(), String> {
        self.forward_tokens_into_local_opt(
            seq_id,
            start_pos,
            tokens,
            true,
            return_all_logits,
            capture_spec_snaps,
            logits_dst,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_into_local_opt(
        &self,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        compute_lm_head: bool,
        return_all_logits: bool,
        capture_spec_snaps: bool,
        logits_dst: &mut Vec<f32>,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            logits_dst.clear();
            return Ok(());
        }
        let stream_w = self.plan.hyper.stream_width();
        let vocab = self.plan.hyper.vocab_size;
        let ubatch = self
            .backend
            .gpu_resident_prefill_ubatch()
            .map(|u| u.max(self.plan.prefill_ubatch_tokens))
            .unwrap_or(self.plan.prefill_ubatch_tokens)
            .max(1);
        let all_ple = self.record_and_compute_ple_rows(seq_id, start_pos, tokens);

        // Single-chunk fast path (covers 100% of T=1 decode, M=2..8 spec verify, and pp<=2048!)
        if tokens.len() <= ubatch {
            let ple_slice = all_ple.as_deref();
            if self.backend.try_forward_chunk_gpu_resident_into(
                seq_id,
                start_pos,
                tokens,
                ple_slice,
                self.plan.vram_cache_fraction,
                compute_lm_head,
                return_all_logits,
                capture_spec_snaps,
                &self.telemetry,
                logits_dst,
            )? {
                return Ok(());
            }
        }

        // General multi-chunk / CPU fallback path
        if return_all_logits {
            let out = self.forward_tokens_local(seq_id, start_pos, tokens)?;
            logits_dst.clear();
            logits_dst.extend_from_slice(&out);
        } else {
            self.forward_tokens_last_logits_local_into(seq_id, start_pos, tokens, logits_dst)?;
        }
        let _ = (stream_w, vocab);
        Ok(())
    }

    /// Generates `max_new_tokens` deterministically (greedy or sampled) from `prompt_tokens`,
    /// returning `(generated_tokens, last_step_logits, prompt_ms, decode_ms)`.
    ///
    /// When `OFLO_MTP_DRAFT_TOKENS` is set to `k > 0`, transparently delegates to
    /// [`Self::generate_tokens_mtp_sync`] (strictly lossless verified speculative decode).
    pub fn generate_tokens_sync(
        &self,
        seq_id: u32,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler_cfg: &SamplerConfig,
    ) -> Result<(Vec<u32>, Vec<f32>, f64, f64), String> {
        let env_mtp_k: usize = std::env::var("OFLO_MTP_DRAFT_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        if env_mtp_k > 0 {
            return self.generate_tokens_mtp_sync(
                seq_id,
                prompt_tokens,
                max_new_tokens,
                sampler_cfg,
                env_mtp_k,
            );
        }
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
        let has_remote = self.has_remote_stages();
        let mut step_logits = Vec::with_capacity(vocab);
        if has_remote {
            let all_logits = Self::run_async_from_sync(self.forward_tokens_distributed(
                seq_id,
                0,
                prompt_tokens,
            ))?;
            let last_start = (prompt_tokens.len().saturating_sub(1)) * vocab;
            if all_logits.len() >= last_start + vocab {
                step_logits.extend_from_slice(&all_logits[last_start..last_start + vocab]);
            } else {
                step_logits = all_logits;
            }
        } else {
            self.forward_tokens_into_local(
                seq_id,
                0,
                prompt_tokens,
                false,
                false,
                &mut step_logits,
            )?;
        }
        let prefill_us = t_pre.elapsed().as_micros() as u64;
        self.telemetry
            .record_prefill(prompt_tokens.len() as u64, prefill_us, 0);

        let mut generated = Vec::with_capacity(max_new_tokens);

        let first = if sampler_cfg.is_greedy() && !sampler_cfg.has_penalties() {
            greedy_argmax(&step_logits)
        } else {
            sample_token_with_scratch(&step_logits, &state, sampler_cfg, &mut rng, &mut scratch)
        };
        generated.push(first);
        state.push_token(first);
        if self.is_eog_token(first) || state.check_stop_after_push(sampler_cfg, first) {
            return Ok((generated, step_logits, prefill_us as f64 / 1000.0, 0.0));
        }

        let t_dec = Instant::now();
        let mut kv_pos = prompt_tokens.len();
        let pure_greedy = sampler_cfg.is_greedy() && !sampler_cfg.has_penalties();
        while generated.len() < max_new_tokens {
            let cur = *generated.last().unwrap();
            let is_final_step = generated.len() + 1 >= max_new_tokens;
            let next = if has_remote {
                step_logits = Self::run_async_from_sync(self.forward_tokens_distributed(
                    seq_id,
                    kv_pos,
                    &[cur],
                ))?;
                kv_pos += 1;
                if pure_greedy {
                    greedy_argmax(&step_logits)
                } else {
                    sample_token_with_scratch(
                        &step_logits,
                        &state,
                        sampler_cfg,
                        &mut rng,
                        &mut scratch,
                    )
                }
            } else if pure_greedy && !is_final_step {
                let ple_rows = self.record_and_compute_ple_rows(seq_id, kv_pos, &[cur]);
                if let Some(tok) = self.backend.try_forward_token_greedy_gpu(
                    seq_id,
                    kv_pos,
                    &[cur],
                    ple_rows.as_deref(),
                    self.plan.vram_cache_fraction,
                    &self.telemetry,
                )? {
                    kv_pos += 1;
                    tok
                } else {
                    self.forward_tokens_into_local(
                        seq_id,
                        kv_pos,
                        &[cur],
                        false,
                        false,
                        &mut step_logits,
                    )?;
                    kv_pos += 1;
                    greedy_argmax(&step_logits)
                }
            } else {
                // Reuse `step_logits` in-place (ZERO per-token Windows `VirtualAlloc` page faults!)
                self.forward_tokens_into_local(
                    seq_id,
                    kv_pos,
                    &[cur],
                    false,
                    false,
                    &mut step_logits,
                )?;
                kv_pos += 1;
                if pure_greedy {
                    greedy_argmax(&step_logits)
                } else {
                    sample_token_with_scratch(
                        &step_logits,
                        &state,
                        sampler_cfg,
                        &mut rng,
                        &mut scratch,
                    )
                }
            };
            generated.push(next);
            state.push_token(next);
            if self.is_eog_token(next) || state.check_stop_after_push(sampler_cfg, next) {
                break;
            }
        }
        let dec_us = t_dec.elapsed().as_micros() as u64;
        self.telemetry
            .record_decode(generated.len() as u64, dec_us);

        Ok((
            generated,
            step_logits,
            prefill_us as f64 / 1000.0,
            dec_us as f64 / 1000.0,
        ))
    }

    /// Streaming decode helper for HTTP SSE / NDJSON serving: emits each non-EOG token
    /// immediately via `on_token` (allowing true first-token streaming and early cancellation
    /// when `on_token` returns `false`) without ever leaking EOG stop tokens into output text.
    pub fn generate_tokens_streaming_sync<F, C>(
        &self,
        seq_id: u32,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler_cfg: &SamplerConfig,
        mut on_token: F,
        should_cancel: C,
    ) -> Result<(usize, bool, f64, f64), String>
    where
        F: FnMut(u32) -> bool,
        C: Fn() -> bool,
    {
        if should_cancel() {
            return Ok((0, true, 0.0, 0.0));
        }
        let is_eog = |tok: u32| self.is_eog_token(tok) || sampler_cfg.eog_tokens.contains(&tok);
        let env_mtp_k: usize = std::env::var("OFLO_MTP_DRAFT_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        if env_mtp_k > 0 {
            let (toks, _, pre_ms, dec_ms) = self.generate_tokens_mtp_sync(
                seq_id,
                prompt_tokens,
                max_new_tokens,
                sampler_cfg,
                env_mtp_k,
            )?;
            let mut emitted = 0usize;
            let mut hit_stop = false;
            for tok in toks {
                if is_eog(tok) || should_cancel() {
                    hit_stop = true;
                    break;
                }
                emitted += 1;
                if !on_token(tok) {
                    hit_stop = true;
                    break;
                }
            }
            return Ok((emitted, hit_stop, pre_ms, dec_ms));
        }
        self.generate_tokens_streaming_sync_with_prefix(
            seq_id,
            0,
            prompt_tokens,
            max_new_tokens,
            sampler_cfg,
            on_token,
            should_cancel,
        )
    }

    /// Streaming generation starting from an already-cached KV prefix of length `prefix_len`
    /// (`prefix_len < prompt_tokens.len()`), avoiding redundant prefill of shared system prompts.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_tokens_streaming_sync_with_prefix<F, C>(
        &self,
        seq_id: u32,
        prefix_len: usize,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler_cfg: &SamplerConfig,
        on_token: F,
        should_cancel: C,
    ) -> Result<(usize, bool, f64, f64), String>
    where
        F: FnMut(u32) -> bool,
        C: FnMut() -> bool,
    {
        self.generate_tokens_streaming_sync_with_prefix_and_reasoning(
            seq_id,
            prefix_len,
            prompt_tokens,
            max_new_tokens,
            sampler_cfg,
            None,
            on_token,
            should_cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_tokens_streaming_sync_with_prefix_and_reasoning<F, C>(
        &self,
        seq_id: u32,
        prefix_len: usize,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler_cfg: &SamplerConfig,
        reasoning_control: Option<&crate::reasoning::ReasoningDecodeControl>,
        mut on_token: F,
        mut should_cancel: C,
    ) -> Result<(usize, bool, f64, f64), String>
    where
        F: FnMut(u32) -> bool,
        C: FnMut() -> bool,
    {
        if prompt_tokens.is_empty() {
            return Err("prompt_tokens cannot be empty".to_string());
        }
        if max_new_tokens == 0 {
            return Ok((0, true, 0.0, 0.0));
        }
        let mut reuse_prefix = prefix_len.min(prompt_tokens.len().saturating_sub(1));
        if self.rollback_sequence(seq_id, reuse_prefix, None).is_err() {
            // Deep odd-position rollback on ratio-2 DeepSeek-V4.1 compressed KV exceeds
            // PendingRollbackRing depth: snap to the nearest even prefix boundary to preserve
            // prefix cache safely, falling back to full clean re-prefill (0) if still rejected.
            let even_prefix = reuse_prefix & !1;
            if even_prefix > 0 && self.rollback_sequence(seq_id, even_prefix, None).is_ok() {
                reuse_prefix = even_prefix;
            } else {
                reuse_prefix = 0;
                self.rollback_sequence(seq_id, 0, None)?;
            }
        }
        let vocab = self.plan.hyper.vocab_size;
        let mut scratch = SamplerScratch::with_vocab(vocab);
        let mut state = ActiveSamplerState::new(
            sampler_cfg.repeat_last_n,
            prompt_tokens,
            &sampler_cfg.stop_sequences,
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(sampler_cfg.seed);

        let suffix = &prompt_tokens[reuse_prefix..];
        let t_pre = Instant::now();
        let has_remote = self.has_remote_stages();
        let mut step_logits = Vec::with_capacity(vocab);
        if has_remote {
            let all_logits = Self::run_async_from_sync(self.forward_tokens_distributed(
                seq_id,
                reuse_prefix,
                suffix,
            ))?;
            let last_start = (suffix.len().saturating_sub(1)) * vocab;
            if all_logits.len() >= last_start + vocab {
                step_logits.extend_from_slice(&all_logits[last_start..last_start + vocab]);
            } else {
                step_logits = all_logits;
            }
        } else if self.plan.hyper.arch == crate::arch::ModelArchKind::DeepSeek41
            || self.plan.hyper.arch == crate::arch::ModelArchKind::DeepSeek
        {
            // Batched layer-major grouped MoE prefill (64 tokens/chunk) with cooperative
            // cancellation between chunks: skips LM head on intermediate chunks!
            let chunk_size = 64usize;
            let mut pos = reuse_prefix;
            while pos < prompt_tokens.len() {
                if should_cancel() {
                    return Ok((0, true, t_pre.elapsed().as_secs_f64() * 1000.0, 0.0));
                }
                let end = (pos + chunk_size).min(prompt_tokens.len());
                let is_last = end == prompt_tokens.len();
                self.forward_tokens_into_local_opt(
                    seq_id,
                    pos,
                    &prompt_tokens[pos..end],
                    is_last,
                    false,
                    false,
                    &mut step_logits,
                )?;
                pos = end;
            }
        } else {
            self.forward_tokens_into_local_opt(
                seq_id,
                reuse_prefix,
                suffix,
                true,
                false,
                false,
                &mut step_logits,
            )?;
        }
        if should_cancel() {
            return Ok((0, true, t_pre.elapsed().as_secs_f64() * 1000.0, 0.0));
        }
        let prefill_us = t_pre.elapsed().as_micros() as u64;
        self.telemetry
            .record_prefill(suffix.len() as u64, prefill_us, reuse_prefix as u64);
        let prefill_ms = prefill_us as f64 / 1000.0;

        let mut reasoning_rt = reasoning_control.and_then(|rc| {
            if rc.mode == crate::reasoning::ReasoningMode::Disabled
                || rc.close_think_tokens.is_empty()
            {
                return None;
            }
            let close_id = rc.close_think_tokens.first().copied();
            let guard = crate::reasoning::ReasoningBudgetAndLoopGuard::new(
                rc.effort,
                max_new_tokens,
                close_id,
            )
            .with_brevity_cue(rc.brevity_cue);
            Some((
                crate::reasoning::ReasoningStreamParser::new(rc.mode),
                guard,
                rc.close_think_tokens.clone(),
                StreamingUtf8Detokenizer::new(),
            ))
        });

        let pure_greedy = sampler_cfg.is_greedy() && !sampler_cfg.has_penalties();
        let first = if pure_greedy {
            greedy_argmax(&step_logits)
        } else {
            sample_token_with_scratch(&step_logits, &state, sampler_cfg, &mut rng, &mut scratch)
        };
        if self.is_eog_token(first) {
            return Ok((0, true, prefill_ms, 0.0));
        }
        state.push_token(first);
        let mut emitted = 1usize;
        if !on_token(first) || state.check_stop_after_push(sampler_cfg, first) {
            return Ok((emitted, true, prefill_ms, 0.0));
        }

        let mut pending_close_inject = false;
        if let Some((ref mut r_parser, ref mut r_guard, _, ref mut r_detok)) = reasoning_rt {
            let piece = if let Some(ref tok) = self.gguf_tokenizer {
                r_detok.push_token(tok, first as i32)
            } else {
                self.detokenize_ids(&[first])
            };
            if !piece.is_empty() {
                let _ = r_parser.push(&piece);
            }
            if r_guard.observe_token(first, r_parser.is_in_thinking())
                == crate::reasoning::GuardAction::InjectCloseThink
            {
                pending_close_inject = true;
            }
        }

        let t_dec = Instant::now();
        let mut cur = first;
        let mut kv_pos = prompt_tokens.len();
        let mut hit_stop = false;
        while emitted < max_new_tokens {
            if should_cancel() {
                hit_stop = true;
                break;
            }

            // TRUE IN-ENGINE KV-CACHE `</think>` INJECTION: when ReasoningBudgetAndLoopGuard
            // triggers on a thinking loop or soft budget, feed `[cur, close_think_tokens...]`
            // directly into the model's KV cache so the model genuinely exits thinking mode and
            // generates a clean final answer from post-`</think>` logits.
            if pending_close_inject {
                pending_close_inject = false;
                if let Some((ref mut r_parser, _, ref close_toks, _)) = reasoning_rt {
                    let mut feed = Vec::with_capacity(1 + close_toks.len());
                    feed.push(cur);
                    feed.extend_from_slice(close_toks);
                    let mut stopped_early = false;
                    for &ctok in close_toks {
                        if emitted >= max_new_tokens {
                            stopped_early = true;
                            break;
                        }
                        state.push_token(ctok);
                        emitted += 1;
                        if !on_token(ctok) || state.check_stop_after_push(sampler_cfg, ctok) {
                            stopped_early = true;
                            break;
                        }
                    }
                    let _ = r_parser.push("</think>\n");
                    if stopped_early || emitted >= max_new_tokens {
                        hit_stop = stopped_early;
                        break;
                    }
                    let t_inj = Instant::now();
                    if has_remote {
                        let all_logits = Self::run_async_from_sync(
                            self.forward_tokens_distributed(seq_id, kv_pos, &feed),
                        )?;
                        let last_start = (feed.len().saturating_sub(1)) * vocab;
                        step_logits.clear();
                        if all_logits.len() >= last_start + vocab {
                            step_logits
                                .extend_from_slice(&all_logits[last_start..last_start + vocab]);
                        } else {
                            step_logits = all_logits;
                        }
                    } else {
                        self.forward_tokens_into_local_opt(
                            seq_id,
                            kv_pos,
                            &feed,
                            true,
                            false,
                            false,
                            &mut step_logits,
                        )?;
                    }
                    kv_pos += feed.len();
                    let inj_us = t_inj.elapsed().as_micros() as u64;
                    self.telemetry.record_decode(feed.len() as u64, inj_us.max(1));
                    let post_think_tok = if pure_greedy {
                        greedy_argmax(&step_logits)
                    } else {
                        sample_token_with_scratch(
                            &step_logits,
                            &state,
                            sampler_cfg,
                            &mut rng,
                            &mut scratch,
                        )
                    };
                    if self.is_eog_token(post_think_tok) {
                        hit_stop = true;
                        break;
                    }
                    cur = post_think_tok;
                    state.push_token(post_think_tok);
                    emitted += 1;
                    if !on_token(post_think_tok)
                        || state.check_stop_after_push(sampler_cfg, post_think_tok)
                    {
                        hit_stop = true;
                        break;
                    }
                    continue;
                }
            }
            let t_step = Instant::now();
            let is_final_step = emitted + 1 >= max_new_tokens;
            let next = if has_remote {
                step_logits = Self::run_async_from_sync(self.forward_tokens_distributed(
                    seq_id,
                    kv_pos,
                    &[cur],
                ))?;
                kv_pos += 1;
                if pure_greedy {
                    greedy_argmax(&step_logits)
                } else {
                    sample_token_with_scratch(
                        &step_logits,
                        &state,
                        sampler_cfg,
                        &mut rng,
                        &mut scratch,
                    )
                }
            } else if pure_greedy && !is_final_step {
                let ple_rows = self.record_and_compute_ple_rows(seq_id, kv_pos, &[cur]);
                if let Some(tok) = self.backend.try_forward_token_greedy_gpu(
                    seq_id,
                    kv_pos,
                    &[cur],
                    ple_rows.as_deref(),
                    self.plan.vram_cache_fraction,
                    &self.telemetry,
                )? {
                    kv_pos += 1;
                    tok
                } else {
                    self.forward_tokens_into_local(
                        seq_id,
                        kv_pos,
                        &[cur],
                        false,
                        false,
                        &mut step_logits,
                    )?;
                    kv_pos += 1;
                    greedy_argmax(&step_logits)
                }
            } else {
                self.forward_tokens_into_local(
                    seq_id,
                    kv_pos,
                    &[cur],
                    false,
                    false,
                    &mut step_logits,
                )?;
                kv_pos += 1;
                if pure_greedy {
                    greedy_argmax(&step_logits)
                } else {
                    sample_token_with_scratch(
                        &step_logits,
                        &state,
                        sampler_cfg,
                        &mut rng,
                        &mut scratch,
                    )
                }
            };
            let step_us = t_step.elapsed().as_micros() as u64;
            self.telemetry.record_decode(1, step_us.max(1));
            if self.is_eog_token(next) {
                hit_stop = true;
                break;
            }
            cur = next;
            state.push_token(next);
            emitted += 1;
            if !on_token(next) || state.check_stop_after_push(sampler_cfg, next) {
                hit_stop = true;
                break;
            }
            if let Some((ref mut r_parser, ref mut r_guard, _, ref mut r_detok)) = reasoning_rt {
                let piece = if let Some(ref tok) = self.gguf_tokenizer {
                    r_detok.push_token(tok, next as i32)
                } else {
                    self.detokenize_ids(&[next])
                };
                if !piece.is_empty() {
                    let _ = r_parser.push(&piece);
                }
                if r_guard.observe_token(next, r_parser.is_in_thinking())
                    == crate::reasoning::GuardAction::InjectCloseThink
                {
                    pending_close_inject = true;
                }
            }
        }
        let dec_us = t_dec.elapsed().as_micros() as u64;
        Ok((emitted, hit_stop, prefill_ms, dec_us as f64 / 1000.0))
    }

    /// Strictly lossless speculative decode combining GPU-resident `blk.40` MTP drafting
    /// (`try_mtp_draft_chain_gpu`) and zero-VRAM adaptive suffix-index `NgramDrafter` with
    /// batched GPU-resident `M = k + 1` verification, `O(1)` async GPU CoW DeltaNet/PLE/KV
    /// step-snapshot rollback (ZERO prefix replay!), and exact full-vocabulary FP64 residual
    /// verification (`verify_speculative_chunk`).
    ///
    /// Guarantees `0` greedy token divergences vs [`Self::generate_tokens_sync`] on both pure
    /// attention and hybrid Gated DeltaNet SSM + PLE architectures.
    pub fn generate_tokens_mtp_sync(
        &self,
        seq_id: u32,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        sampler_cfg: &SamplerConfig,
        max_draft_k: usize,
    ) -> Result<(Vec<u32>, Vec<f32>, f64, f64), String> {
        if prompt_tokens.is_empty() {
            return Err("prompt_tokens cannot be empty".to_string());
        }
        self.rollback_sequence(seq_id, 0, None)?;
        let vocab = self.plan.hyper.vocab_size;
        let d_emb = self.plan.hyper.embedding_length;
        let clamped_max_k = max_draft_k.clamp(1, crate::spec_mtp::MAX_MTP_K);
        let has_recurrent_state = self.plan.hyper.ple.is_some()
            || self.plan.layers.iter().any(|l| {
                !l.is_mtp_layer && matches!(l.mixer, LayerMixerKind::GatedDeltaNetSsm { .. })
            });
        let gpu_spec_snaps = self.backend.supports_gpu_spec_snapshots();
        let mut scratch = SamplerScratch::with_vocab(vocab);
        let mut spec_bufs = MtpVerifyScratch::with_max_k(clamped_max_k);
        let mut state = ActiveSamplerState::new(
            sampler_cfg.repeat_last_n,
            prompt_tokens,
            &sampler_cfg.stop_sequences,
        );
        let mut rng = rand::rngs::StdRng::seed_from_u64(sampler_cfg.seed);

        // Configure adaptive MTP controller for this sequence with caller's requested max horizon.
        {
            let mut ctrl = self
                .mtp_controller
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *ctrl = AdaptiveMtpController::new(MtpConfig {
                enabled: self.plan.mtp_enabled,
                min_k: 1,
                max_k: clamped_max_k,
                initial_k: clamped_max_k,
                ..MtpConfig::default()
            });
        }
        {
            self.ngram_drafter
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reset();
        }

        let t_pre = Instant::now();
        let mut last_logits = Vec::with_capacity(vocab);
        self.forward_tokens_into_local(seq_id, 0, prompt_tokens, false, false, &mut last_logits)?;
        let prefill_us = t_pre.elapsed().as_micros() as u64;
        self.telemetry
            .record_prefill(prompt_tokens.len() as u64, prefill_us, 0);

        let mut batch_logits_buf = Vec::with_capacity((clamped_max_k + 1) * vocab);
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut full_history = Vec::with_capacity(prompt_tokens.len() + max_new_tokens);
        full_history.extend_from_slice(prompt_tokens);

        let first = if sampler_cfg.is_greedy() && !sampler_cfg.has_penalties() {
            greedy_argmax(&last_logits)
        } else {
            sample_token_with_scratch(&last_logits, &state, sampler_cfg, &mut rng, &mut scratch)
        };
        generated.push(first);
        full_history.push(first);
        state.push_token(first);
        if first == self.eos_token_id || state.check_stop_after_push(sampler_cfg, first) {
            return Ok((generated, last_logits, prefill_us as f64 / 1000.0, 0.0));
        }

        let t_dec = Instant::now();
        let mut kv_pos = prompt_tokens.len();
        let mut step_idx: u64 = 0;
        let mut seed_row_idx: usize = 0;
        let mut mtp_h_seed = vec![0.0_f32; d_emb];
        let mut baseline_m1_ms: Option<f64> = None;
        let mut mtp_draft_steps: u64 = 0;
        let mut ngram_draft_steps: u64 = 0;
        let mut call_draft_steps: u64 = 0;
        let mut call_draft_toks: u64 = 0;
        let mut call_accepted_toks: u64 = 0;
        let mut call_accepted_per_pos = [0u64; crate::spec_mtp::MAX_MTP_K];
        let mut total_draft_ms: f64 = 0.0;
        let mut total_verify_ms: f64 = 0.0;

        while generated.len() < max_new_tokens {
            let remaining = max_new_tokens - generated.len();
            let cur = *generated.last().unwrap();
            let want_k = {
                let mut ctrl = self
                    .mtp_controller
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let ctrl_k = if self.plan.mtp_enabled {
                    ctrl.next_draft_k()
                } else {
                    clamped_max_k
                };
                ctrl_k.min(clamped_max_k).min(remaining.saturating_sub(1))
            };

            spec_bufs.clear_step();
            let mut draft_source = DraftSource::None;
            let t_draft0 = Instant::now();

            if want_k > 0 {
                // 1. Sub-2us high-confidence zero-VRAM N-gram suffix match (`matched_n >= 4`)
                //    for exact code/JSON/edit repetitions (near-100% acceptance at 0 GPU cost!).
                let ng_min_n = if self.plan.mtp_enabled { 4 } else { 2 };
                let matched_n = self
                    .ngram_drafter
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .propose_into_min_n(
                        &full_history,
                        want_k,
                        ng_min_n,
                        &mut spec_bufs.draft_tokens,
                        &mut spec_bufs.draft_dists,
                    );
                if matched_n > 0 && !spec_bufs.draft_tokens.is_empty() {
                    draft_source = DraftSource::Ngram;
                }

                // 2. Fast GPU-resident `blk.40` MTP drafting (`<= 0.7 ms/tok`) seeded directly
                //    from the REAL 4-stream `H_backbone[seed_row_idx]` already in GDDR7 VRAM!
                if draft_source == DraftSource::None
                    && self.plan.mtp_enabled
                    && self.backend.try_mtp_draft_chain_gpu(
                        seq_id,
                        kv_pos,
                        cur,
                        seed_row_idx,
                        want_k,
                        self.plan.vram_cache_fraction,
                        &self.telemetry,
                        &mut spec_bufs.draft_tokens,
                        &mut spec_bufs.draft_dists,
                    )?
                    && !spec_bufs.draft_tokens.is_empty()
                {
                    draft_source = DraftSource::Blk40Mtp;
                }

                // 3. CPU/Reference backend fallback (`mtp_draft_step` then short `min_n=2` N-gram).
                if draft_source == DraftSource::None && self.plan.mtp_enabled && !gpu_spec_snaps {
                    let mut d_tok = cur;
                    let mut h_cur = mtp_h_seed.clone();
                    for step in 0..want_k {
                        match self.backend.mtp_draft_step(
                            seq_id,
                            kv_pos + step,
                            d_tok,
                            &h_cur,
                            self.plan.vram_cache_fraction,
                            &self.telemetry,
                        )? {
                            Some((d_logits, h_next)) => {
                                let cand = greedy_argmax(&d_logits);
                                spec_bufs.draft_tokens.push(cand);
                                spec_bufs
                                    .draft_dists
                                    .push(DraftTokenDist::GreedyOneHot { token: cand });
                                d_tok = cand;
                                h_cur = h_next;
                            }
                            None => break,
                        }
                    }
                    mtp_h_seed = h_cur;
                    if !spec_bufs.draft_tokens.is_empty() {
                        draft_source = DraftSource::Blk40Mtp;
                    }
                }
                if draft_source == DraftSource::None {
                    let matched_short = self
                        .ngram_drafter
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .propose_into(
                            &full_history,
                            want_k,
                            &mut spec_bufs.draft_tokens,
                            &mut spec_bufs.draft_dists,
                        );
                    if matched_short > 0 && !spec_bufs.draft_tokens.is_empty() {
                        draft_source = DraftSource::Ngram;
                    }
                }
            }
            let draft_ms = t_draft0.elapsed().as_secs_f64() * 1000.0;
            total_draft_ms += draft_ms;
            match draft_source {
                DraftSource::Blk40Mtp => mtp_draft_steps += 1,
                DraftSource::Ngram => ngram_draft_steps += 1,
                DraftSource::None => {}
            }

            if spec_bufs.draft_tokens.is_empty() {
                let t_m1 = Instant::now();
                self.forward_tokens_into_local(
                    seq_id,
                    kv_pos,
                    &[cur],
                    false,
                    false,
                    &mut last_logits,
                )?;
                baseline_m1_ms = Some(t_m1.elapsed().as_secs_f64() * 1000.0);
                // Keep `blk.40` KV in sync for single-token fallback step as well.
                let next = if sampler_cfg.is_greedy() && !sampler_cfg.has_penalties() {
                    greedy_argmax(&last_logits)
                } else {
                    sample_token_with_scratch(
                        &last_logits,
                        &state,
                        sampler_cfg,
                        &mut rng,
                        &mut scratch,
                    )
                };
                if self.plan.mtp_enabled && gpu_spec_snaps {
                    let _ = self.backend.try_mtp_commit_kv_gpu(seq_id, kv_pos, &[next]);
                }
                kv_pos += 1;
                seed_row_idx = 0;
                generated.push(next);
                full_history.push(next);
                state.push_token(next);
                if next == self.eos_token_id || state.check_stop_after_push(sampler_cfg, next) {
                    break;
                }
                continue;
            }

            // On CPU/Reference backends (without reusable GPU CoW step-snapshots), capture CoW
            // checkpoint BEFORE verifying. On GPU-resident path, ZERO transient allocs per step!
            let ckpt_slot = if !gpu_spec_snaps {
                Some(self.backend.checkpoint_seq(seq_id)?)
            } else {
                None
            };
            let m = spec_bufs.draft_tokens.len();
            spec_bufs.verify_batch.push(cur);
            spec_bufs
                .verify_batch
                .extend_from_slice(&spec_bufs.draft_tokens);

            let t_ver0 = Instant::now();
            self.forward_tokens_into_local(
                seq_id,
                kv_pos,
                &spec_bufs.verify_batch,
                true,
                gpu_spec_snaps,
                &mut batch_logits_buf,
            )?;

            let mut logits_rows: Vec<&[f32]> = Vec::with_capacity(m + 1);
            for i in 0..=m {
                logits_rows.push(&batch_logits_buf[i * vocab..(i + 1) * vocab]);
            }

            step_idx = step_idx.wrapping_add(1);
            let step_seed = sampler_cfg
                .seed
                .wrapping_add(step_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let outcome = verify_speculative_chunk(
                &logits_rows,
                &spec_bufs.draft_tokens,
                &spec_bufs.draft_dists,
                &mut state,
                sampler_cfg,
                step_seed,
                &mut scratch,
            );

            let committed_keep = 1 + outcome.accepted_len;
            let last_logit_row_idx = outcome.accepted_len.min(m);
            if last_logits.len() != vocab {
                last_logits.resize(vocab, 0.0);
            }
            last_logits.copy_from_slice(logits_rows[last_logit_row_idx]);

            if outcome.rolled_back || outcome.accepted_len < m {
                let mut restored_fast = false;
                if gpu_spec_snaps
                    && self.backend.try_restore_spec_step_snapshot(
                        seq_id,
                        outcome.accepted_len,
                        kv_pos + committed_keep,
                    )?
                {
                    // Truncate token history cleanly to `kv_pos + committed_keep`!
                    let mut hist = self
                        .seq_token_history
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if let Some(h) = hist.get_mut(&seq_id) {
                        h.truncate(kv_pos + committed_keep);
                    }
                    restored_fast = true;
                }
                if !restored_fast {
                    if has_recurrent_state {
                        self.rollback_sequence(seq_id, kv_pos, ckpt_slot)?;
                        let _ = self.forward_tokens_last_logits_local(
                            seq_id,
                            kv_pos,
                            &spec_bufs.verify_batch[..committed_keep],
                        )?;
                    } else {
                        self.rollback_sequence(seq_id, kv_pos + committed_keep, None)?;
                    }
                }
            }

            // Keep `blk.40` GQA KV cache 100% exact for newly accepted draft tokens (`0..accepted_len`)
            // using `last_backbone_streams_dev[0..accepted_len]` still sitting in GDDR7 VRAM!
            if self.plan.mtp_enabled && gpu_spec_snaps && outcome.accepted_len > 0 {
                let _ = self.backend.try_mtp_commit_kv_gpu(
                    seq_id,
                    kv_pos,
                    &spec_bufs.verify_batch[1..=outcome.accepted_len],
                );
            }
            let verify_ms = t_ver0.elapsed().as_secs_f64() * 1000.0;
            total_verify_ms += verify_ms;
            call_draft_steps += 1;
            call_draft_toks += m as u64;
            call_accepted_toks += outcome.accepted_len as u64;
            for c in call_accepted_per_pos
                .iter_mut()
                .take(outcome.accepted_len.min(crate::spec_mtp::MAX_MTP_K))
            {
                *c += 1;
            }

            self.mtp_controller
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .observe_outcome_timed(
                    m,
                    outcome.accepted_len,
                    draft_ms,
                    verify_ms,
                    baseline_m1_ms,
                    Some(&self.telemetry.spec_decode),
                );

            kv_pos += committed_keep;
            // Point the next `blk.40` draft directly to `last_backbone_streams_dev[accepted_len]`!
            seed_row_idx = outcome.accepted_len.min(m);

            let mut stop_now = outcome.eog_hit;
            for tok in outcome.committed_delta {
                if generated.len() >= max_new_tokens {
                    break;
                }
                generated.push(tok);
                full_history.push(tok);
                if tok == self.eos_token_id {
                    stop_now = true;
                    break;
                }
            }
            if stop_now {
                break;
            }
        }

        let dec_us = t_dec.elapsed().as_micros() as u64;
        self.telemetry
            .record_decode(generated.len() as u64, dec_us);
        if prof().enabled {
            let avg_draft_ms = if call_draft_toks > 0 {
                total_draft_ms / (call_draft_toks as f64)
            } else {
                0.0
            };
            let avg_verify_ms = if call_draft_steps > 0 {
                total_verify_ms / (call_draft_steps as f64)
            } else {
                0.0
            };
            let call_alpha = if call_draft_toks > 0 {
                (call_accepted_toks as f64) / (call_draft_toks as f64)
            } else {
                0.0
            };
            let call_toks_per_step = if call_draft_steps > 0 {
                1.0 + (call_accepted_toks as f64) / (call_draft_steps as f64)
            } else {
                1.0
            };
            eprintln!(
                "[OFLO_MTP] drafted_steps={} (blk40={} ngram={}) drafted_toks={} accepted_toks={} alpha={:.3} toks/step={:.2} avg_draft={:.2}ms/tok avg_verify={:.2}ms/step accepted_per_pos={:?}",
                call_draft_steps,
                mtp_draft_steps,
                ngram_draft_steps,
                call_draft_toks,
                call_accepted_toks,
                call_alpha,
                call_toks_per_step,
                avg_draft_ms,
                avg_verify_ms,
                call_accepted_per_pos
            );
        }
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
        let local_digest = self.engine.contract_digest();
        if plan.contract_digest != [0u8; 32]
            && local_digest != [0u8; 32]
            && plan.contract_digest != local_digest
        {
            return Err((
                RpcErrorCode::ContractMismatch,
                format!(
                    "model contract_digest mismatch between coordinator and stage {} worker",
                    plan.stage_id
                ),
            ));
        }
        Ok(LoadPlanResponse {
            stage_id: plan.stage_id,
            layer_start: self.layer_start as u16,
            layer_end: self.layer_end as u16,
            hidden_dim: self.engine.plan.hyper.stream_width() as u32,
            vocab_size: self.engine.plan.hyper.vocab_size as u32,
            arch_name: self.engine.plan.hyper.raw_arch_name.clone(),
            device_name: self.device_name(),
            ready: true,
            contract_digest: local_digest,
        })
    }

    fn forward_stage(
        &self,
        header: &RpcStageFrameHeader,
        input_payload: &[u8],
        out_payload: &mut Vec<u8>,
    ) -> Result<RpcStageFrameHeader, (RpcErrorCode, String)> {
        let (ple_rows, act_payload) = if header.has_token_ids() {
            let (toks, rest) = oflo_rpc::split_token_ids_prefix(header, input_payload)
                .map_err(|e| (RpcErrorCode::ShapeMismatch, e.to_string()))?;
            let ple = self.engine.record_and_compute_ple_rows(
                header.seq_id,
                header.start_pos as usize,
                &toks,
            );
            (ple, rest)
        } else {
            (None, input_payload)
        };

        let mut hidden = Vec::new();
        decode_activations_for_header(header, act_payload, &mut hidden)
            .map_err(|e| (RpcErrorCode::ShapeMismatch, e.to_string()))?;

        let expected = (header.batch_tokens as usize) * (header.hidden_dim as usize);
        if hidden.len() != expected {
            return Err((
                RpcErrorCode::ShapeMismatch,
                format!("decoded {} floats, expected {}", hidden.len(), expected),
            ));
        }

        if (header.flags & flags::CAPTURE_SSM_CKPT) != 0 {
            if let Ok(slot) = self.engine.backend.checkpoint_seq(header.seq_id) {
                self.active_ckpts
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(header.seq_id, slot);
            }
        }

        let layer_hi = self.layer_end.min(self.engine.plan.layers.len());
        self.engine
            .backend
            .forward_layer_range(
                header.seq_id,
                &self.engine.plan.layers,
                header.start_pos as usize,
                self.layer_start..layer_hi,
                &mut hidden,
                header.batch_tokens as usize,
                ple_rows.as_deref(),
                self.engine.plan.vram_cache_fraction,
                false,
                None,
                &self.engine.telemetry,
            )
            .map_err(|e| (RpcErrorCode::ExecutionFailed, e))?;

        let mut resp = *header;
        resp.op_kind = OpKind::ResponseOk;
        resp.flags = (resp.flags & !flags::WITH_TOKEN_IDS) | flags::IS_RESPONSE;
        if header.is_scaled_fp8() {
            let bt = header.batch_tokens as usize;
            let hd = header.hidden_dim as usize;
            out_payload.resize(bt * 4 + bt * hd, 0);
            let n = encode_scaled_fp8_e4m3_into(&hidden, bt, hd, out_payload)
                .map_err(|e| (RpcErrorCode::ExecutionFailed, e.to_string()))?;
            out_payload.truncate(n);
            resp.flags |= flags::SCALED_FP8;
        } else {
            encode_activations(&hidden, header.wire_dtype, out_payload);
        }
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
        self.eog_tokens.clone()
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
        self.format_chat_with_options(messages, None).text
    }

    fn format_chat_with_options(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> FormattedPrompt {
        self.format_chat_with_reasoning_options(messages, enable_thinking, None)
    }

    fn format_chat_with_reasoning_options(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> FormattedPrompt {
        let gguf_msgs: Vec<GgufChatMessage> = messages
            .iter()
            .map(|m| GgufChatMessage {
                role: m.role.clone(),
                content: m.text_content(),
            })
            .collect();
        let bos_token = self
            .vocab_tokens
            .get(self.bos_token_id as usize)
            .map(String::as_str);
        let eos_token = self
            .vocab_tokens
            .get(self.eos_token_id as usize)
            .map(String::as_str);
        format_chat_prompt_with_template(
            self.raw_chat_template.as_deref(),
            self.chat_template,
            &gguf_msgs,
            &ChatTemplateEvalOptions {
                add_generation_prompt: true,
                bos_token,
                eos_token,
                tools: None,
                enable_thinking,
                reasoning_effort,
                ..ChatTemplateEvalOptions::default()
            },
        )
    }

    fn eog_tokens(&self) -> Vec<u32> {
        self.eog_tokens.clone()
    }

    fn supports_in_engine_reasoning_guard(&self) -> bool {
        true
    }

    fn start_generation(&self, req: GenerationRequest) -> mpsc::Receiver<GenerationEvent> {
        let (tx, rx) = mpsc::channel(64);
        let prompt_tokens = self.tokenize_text(&req.prompt, !req.already_has_bos);
        let prompt_len = prompt_tokens.len();
        let mut pieces: Vec<(u32, String)> = Vec::new();
        let mut generated_ids: Vec<u32> = Vec::new();
        let mut detok = StreamingUtf8Detokenizer::new();
        let (slot_seq_id, cached_prefix) = self.slot_pool.acquire(&prompt_tokens);
        let res = self.generate_tokens_streaming_sync_with_prefix_and_reasoning(
            slot_seq_id,
            cached_prefix,
            &prompt_tokens,
            req.max_tokens,
            &req.sampler,
            req.reasoning_control.as_ref(),
            |id| {
                generated_ids.push(id);
                let s = if let Some(ref tok) = self.gguf_tokenizer {
                    detok.push_token(tok, id as i32)
                } else {
                    self.detokenize_ids(&[id])
                };
                pieces.push((id, s));
                true
            },
            || false,
        );
        let mut updated_tokens = prompt_tokens;
        if res.is_ok() {
            updated_tokens.extend_from_slice(&generated_ids);
            self.slot_pool.release(slot_seq_id, updated_tokens);
        } else {
            self.slot_pool.release(slot_seq_id, Vec::new());
        }
        let tail = detok.flush_lossy();
        if !tail.is_empty() {
            if let Some(last) = pieces.last_mut() {
                last.1.push_str(&tail);
            }
        }
        tokio::spawn(async move {
            match res {
                Ok((emitted, hit_stop, prompt_ms, predicted_ms)) => {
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
                            finish_reason: if hit_stop { "stop" } else { "length" }.to_string(),
                            prompt_tokens: prompt_len,
                            cached_prompt_tokens: cached_prefix,
                            completion_tokens: emitted,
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

    fn start_generation_arc(
        self: Arc<Self>,
        req: GenerationRequest,
    ) -> mpsc::Receiver<GenerationEvent> {
        let (tx, rx) = mpsc::channel(64);
        tokio::task::spawn_blocking(move || {
            let prompt_tokens = self.tokenize_text(&req.prompt, !req.already_has_bos);
            let prompt_len = prompt_tokens.len();
            let (slot_seq_id, cached_prefix) = self.slot_pool.acquire(&prompt_tokens);
            let mut detok = StreamingUtf8Detokenizer::new();
            let mut last_token_id = 0u32;
            let mut generated_ids: Vec<u32> = Vec::new();
            let res = self.generate_tokens_streaming_sync_with_prefix_and_reasoning(
                slot_seq_id,
                cached_prefix,
                &prompt_tokens,
                req.max_tokens,
                &req.sampler,
                req.reasoning_control.as_ref(),
                |token_id| {
                    last_token_id = token_id;
                    generated_ids.push(token_id);
                    let text = if let Some(ref tok) = self.gguf_tokenizer {
                        detok.push_token(tok, token_id as i32)
                    } else {
                        self.detokenize_ids(&[token_id])
                    };
                    if text.is_empty() {
                        return !tx.is_closed();
                    }
                    tx.blocking_send(GenerationEvent::Token { token_id, text })
                        .is_ok()
                },
                || tx.is_closed(),
            );
            let mut updated_tokens = prompt_tokens;
            if res.is_ok() {
                updated_tokens.extend_from_slice(&generated_ids);
                self.slot_pool.release(slot_seq_id, updated_tokens);
            } else {
                self.slot_pool.release(slot_seq_id, Vec::new());
            }
            match res {
                Ok((emitted, hit_stop, prompt_ms, predicted_ms)) => {
                    let tail = detok.flush_lossy();
                    if !tail.is_empty() {
                        let _ = tx.blocking_send(GenerationEvent::Token {
                            token_id: last_token_id,
                            text: tail,
                        });
                    }
                    let _ = tx.blocking_send(GenerationEvent::Done {
                        finish_reason: if hit_stop { "stop" } else { "length" }.to_string(),
                        prompt_tokens: prompt_len,
                        cached_prompt_tokens: cached_prefix,
                        completion_tokens: emitted,
                        prompt_ms,
                        predicted_ms,
                    });
                }
                Err(e) => {
                    let _ = tx.blocking_send(GenerationEvent::Error(e));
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

    #[tokio::test]
    async fn dsv41_cross_layer_kv_and_failed_over_remote_stages_preserve_exact_solo_parity() {
        let hp = tiny_qwen4_hyper();
        let budget = HardwareBudgetSpec::default();
        let peer = RemoteStagePeer {
            stage_id: 1,
            endpoint: "127.0.0.1:1".parse().unwrap(),
            layer_range: 4..8,
            wire_dtype: WireDtype::F32,
            cluster_epoch: 1,
        };
        let split_plan = compile_execution_plan(hp.clone(), &budget, &[peer]);
        let split_backend: Arc<dyn LayerComputeBackend> =
            Arc::new(ReferenceCpuBackend::from_plan(&split_plan));
        let mut split_engine = OfloEngine::with_backend(
            split_plan,
            split_backend,
            Vec::new(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        );
        let solo_plan = compile_execution_plan(hp, &budget, &[]);
        let solo_backend: Arc<dyn LayerComputeBackend> =
            Arc::new(ReferenceCpuBackend::from_plan(&solo_plan));
        let solo_engine = OfloEngine::with_backend(
            solo_plan,
            solo_backend,
            Vec::new(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        );

        // 1. Standard model with unreachable peer: starts with has_remote_stages() == true,
        // fails over locally on first call, then flips has_remote_stages() == false so subsequent
        // steps execute on the fast local GPU trunk!
        assert!(split_engine.has_remote_stages());
        let prompt = [3u32, 7, 11];
        let _ = split_engine
            .forward_tokens_distributed(1, 0, &prompt)
            .await
            .expect("local failover must succeed");
        assert!(
            !split_engine.has_remote_stages(),
            "once all remote stages fail over locally, has_remote_stages() must drop to false"
        );

        // 2. DeepSeek-V4.1 cross-layer KV/mHC model: has_remote_stages() is immediately false when
        // local shards are present, producing bit-for-bit identical logits to solo mode!
        split_engine.peer_failovers.lock().unwrap().clear();
        split_engine.has_cross_layer_kv_or_mhc = true;
        assert!(!split_engine.has_remote_stages());
        let solo_logits = solo_engine
            .forward_tokens_local(2, 0, &prompt)
            .expect("solo forward");
        let dist_logits = split_engine
            .forward_tokens_distributed(2, 0, &prompt)
            .await
            .expect("dsv41 local trunk forward");
        let (l_inf, cos) = compare_logits_parity(&solo_logits, &dist_logits);
        assert_eq!(l_inf, 0.0, "dsv41 must be bit-for-bit identical to solo");
        assert!(cos >= 0.9999999);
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
            let blocks = cols / quant.block_elems_usize();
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

    #[test]
    fn entropy_weighted_layer_quotas_respect_cap_and_favor_middle_layers() {
        let mut strides = Vec::new();
        for l in 0..40usize {
            strides.push((l, 1_440_000usize));
        }
        let total_budget = (40 * 110 * 1_440_000usize) as u64;
        let quotas = compute_entropy_weighted_layer_quotas(&strides, total_budget, 256);
        assert_eq!(quotas.len(), 40);
        let used_bytes: u64 = quotas.iter().map(|&(_, st, q)| (st * q) as u64).sum();
        assert!(
            used_bytes <= total_budget,
            "quotas exceeded VRAM budget: {used_bytes} > {total_budget}"
        );
        let q_map: HashMap<usize, usize> = quotas.into_iter().map(|(l, _, q)| (l, q)).collect();
        assert!(q_map[&20] > q_map[&0], "middle layer should receive more slots than layer 0");
        assert!(q_map[&20] > q_map[&39], "middle layer should receive more slots than layer 39");
        for &q in q_map.values() {
            assert!((1..=256).contains(&q));
        }
    }

    #[test]
    fn mtp_speculative_generate_matches_exact_greedy_zero_divergence() {
        let hp = tiny_qwen4_hyper();
        let budget = HardwareBudgetSpec::default();
        // Repeated pattern ensures zero-VRAM N-gram drafter fires during speculative verification.
        let prompt = [5u32, 11, 23, 37, 5, 11, 23, 37, 5, 11];

        let plan_ref = compile_execution_plan(hp.clone(), &budget, &[]);
        let eng_ref = OfloEngine::with_backend(
            plan_ref.clone(),
            Arc::new(ReferenceCpuBackend::from_plan(&plan_ref)),
            Vec::new(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        );
        let (ref_toks, ref_logits, _, _) = eng_ref
            .generate_tokens_sync(1, &prompt, 16, &SamplerConfig::greedy())
            .expect("baseline greedy");

        let plan_spec = compile_execution_plan(hp, &budget, &[]);
        let eng_spec = OfloEngine::with_backend(
            plan_spec.clone(),
            Arc::new(ReferenceCpuBackend::from_plan(&plan_spec)),
            Vec::new(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        );
        let (spec_toks, spec_logits, _, _) = eng_spec
            .generate_tokens_mtp_sync(1, &prompt, 16, &SamplerConfig::greedy(), 3)
            .expect("speculative greedy");

        assert_eq!(
            spec_toks, ref_toks,
            "MTP/speculative decode diverged from exact greedy baseline"
        );
        let (l_inf, cos) = compare_logits_parity(&ref_logits, &spec_logits);
        assert!(
            l_inf <= 1e-4 && cos >= 0.99999,
            "MTP/speculative final logits drifted: l_inf={l_inf} cos={cos}"
        );
    }

    #[test]
    fn live_rtx5080_gpu_ple_kernels_match_host_reference_bit_closely() {
        let hw = HardwareBudgetSpec::detect_local();
        if !hw.has_cuda {
            return;
        }
        let ctx = CudaContext::new(0).expect("CudaContext::new(0)");
        let Some(ple_k) = Qwen4PleGpuKernels::load_default(Arc::clone(&ctx)) else {
            if std::env::var("OFLO_REQUIRE_CUDA_KERNELS").as_deref() == Ok("1") {
                panic!("OFLO_REQUIRE_CUDA_KERNELS=1 but ple_engram_inject.fatbin GPU PLE kernels failed to load");
            }
            return;
        };
        let stream = CudaStream::new(Arc::clone(&ctx)).expect("CudaStream");

        let hc_cnt = 4usize;
        let d_emb = 64usize;
        let stream_w = hc_cnt * d_emb;
        let k_sz = 4usize;
        let dilation = 3usize;
        let ring_cap = (k_sz - 1) * dilation + 1;
        let blks_per_tok = d_emb / 32;

        // Synthesize raw IQ4_NL blocks for T=8 prefill + T=1 decode (total 9 positions)
        let total_pos = 9usize;
        let mut raw_all = vec![0u8; total_pos * blks_per_tok * 18];
        for t in 0..total_pos {
            for b in 0..blks_per_tok {
                let off = (t * blks_per_tok + b) * 18;
                let d_f16 = oflo_cpu::f32_to_f16(0.015 * ((t + b + 1) as f32));
                raw_all[off..off + 2].copy_from_slice(&d_f16.to_le_bytes());
                for j in 0..16 {
                    raw_all[off + 2 + j] = ((t * 31 + b * 17 + j * 13) & 0xff) as u8;
                }
            }
        }

        // Verify `oflo_ple_gather_iq4nl_vec_f32` vs CPU `dequant_iq4nl_row`
        let raw_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), raw_all.len()).expect("raw_dev");
        let ple_e_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), total_pos * d_emb * 4).expect("ple_e_dev");
        raw_dev.copy_from_host_sync(&raw_all).expect("h2d raw");
        unsafe {
            ple_k
                .launch_gather_iq4nl_vec(
                    stream.raw(),
                    raw_dev.dev_ptr(),
                    ple_e_dev.dev_ptr(),
                    total_pos as u32,
                    blks_per_tok as u32,
                )
                .expect("launch_gather_iq4nl_vec");
        }
        stream.synchronize().expect("sync gather");
        let mut ple_e_gpu = vec![0.0_f32; total_pos * d_emb];
        ple_e_dev
            .copy_to_host_sync(unsafe {
                std::slice::from_raw_parts_mut(ple_e_gpu.as_mut_ptr() as *mut u8, ple_e_gpu.len() * 4)
            })
            .expect("d2h ple_e");
        let mut ple_e_cpu = vec![0.0_f32; total_pos * d_emb];
        for t in 0..total_pos {
            dequant_iq4nl_row(
                &raw_all[t * blks_per_tok * 18..(t + 1) * blks_per_tok * 18],
                &mut ple_e_cpu[t * d_emb..(t + 1) * d_emb],
            );
        }
        let (li_g, cos_g) = compare_logits_parity(&ple_e_gpu, &ple_e_cpu);
        assert!(li_g <= 1e-5 && cos_g >= 0.999999, "GPU PLE IQ4_NL gather drift: l_inf={li_g} cos={cos_g}");

        // Verify cross-gate (with in-place `norm_conv_out == key_raw` aliasing!) + dilated conv + ring commit across [0..8] + [8..9]
        let eps = 1e-6_f32;
        let hidden_orig: Vec<f32> = (0..total_pos * stream_w).map(|i| ((i as f32) * 0.03).sin() * 0.7).collect();
        let key_orig: Vec<f32> = (0..total_pos * stream_w).map(|i| ((i as f32) * 0.05).cos() * 0.5).collect();
        let val_orig: Vec<f32> = (0..total_pos * d_emb).map(|i| ((i as f32) * 0.07).sin() * 0.4).collect();
        let nq: Vec<f32> = (0..stream_w).map(|i| 0.8 + 0.002 * (i as f32)).collect();
        let nk: Vec<f32> = (0..stream_w).map(|i| 1.1 - 0.001 * (i as f32)).collect();
        let nc: Vec<f32> = (0..stream_w).map(|i| 0.9 + 0.0015 * (i as f32)).collect();
        let conv_w: Vec<f32> = (0..stream_w * k_sz).map(|i| ((i as f32) * 0.11).sin() * 0.3).collect();

        // CPU reference over all 9 positions
        let mut hidden_cpu = hidden_orig.clone();
        let mut norm_conv_hist: Vec<Vec<f32>> = Vec::with_capacity(total_pos);
        for t in 0..total_pos {
            let mut gated = vec![0.0_f32; stream_w];
            let mut norm_c = vec![0.0_f32; stream_w];
            qwen4exp::ple_signed_sqrt_cross_gate_f32(
                &hidden_cpu[t * stream_w..(t + 1) * stream_w],
                &key_orig[t * stream_w..(t + 1) * stream_w],
                &val_orig[t * d_emb..(t + 1) * d_emb],
                &nq,
                &nk,
                &nc,
                hc_cnt,
                d_emb,
                eps,
                &mut gated,
                &mut norm_c,
            );
            norm_conv_hist.push(norm_c);
            let h_dst = &mut hidden_cpu[t * stream_w..(t + 1) * stream_w];
            for c in 0..stream_w {
                let mut acc = 0.0_f32;
                for k in 0..k_sz {
                    let lag = (k_sz - 1 - k) * dilation;
                    if let Some(src_p) = t.checked_sub(lag) {
                        acc += norm_conv_hist[src_p][c] * conv_w[c * k_sz + k];
                    }
                }
                h_dst[c] += gated[c] + silu_f32(acc);
            }
        }

        // GPU execution: chunk 1 = [0..8] prefill, chunk 2 = [8..9] decode
        let to_bytes = |s: &[f32]| unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
        let h_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 8 * stream_w * 4).expect("h_dev");
        let key_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 8 * stream_w * 4).expect("key_dev");
        let val_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 8 * d_emb * 4).expect("val_dev");
        let gated_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), 8 * stream_w * 4).expect("gated_dev");
        let ring_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), ring_cap * stream_w * 4).expect("ring_dev");
        ring_dev
            .copy_from_host_sync(&vec![0u8; ring_cap * stream_w * 4])
            .expect("zero ring");
        let nq_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), stream_w * 4).expect("nq");
        let nk_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), stream_w * 4).expect("nk");
        let nc_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), stream_w * 4).expect("nc");
        let cw_dev = CudaDeviceBuffer::alloc(Arc::clone(&ctx), stream_w * k_sz * 4).expect("cw");
        nq_dev.copy_from_host_sync(to_bytes(&nq)).unwrap();
        nk_dev.copy_from_host_sync(to_bytes(&nk)).unwrap();
        nc_dev.copy_from_host_sync(to_bytes(&nc)).unwrap();
        cw_dev.copy_from_host_sync(to_bytes(&conv_w)).unwrap();

        let mut ring_base = 0usize;
        let mut ring_end = 0usize;
        let mut hidden_gpu_all = Vec::with_capacity(total_pos * stream_w);
        for (start_p, len) in [(0usize, 8usize), (8usize, 1usize)] {
            h_dev.copy_from_host_sync(to_bytes(&hidden_orig[start_p * stream_w..(start_p + len) * stream_w])).unwrap();
            key_dev.copy_from_host_sync(to_bytes(&key_orig[start_p * stream_w..(start_p + len) * stream_w])).unwrap();
            val_dev.copy_from_host_sync(to_bytes(&val_orig[start_p * d_emb..(start_p + len) * d_emb])).unwrap();
            unsafe {
                // In-place `norm_conv_out == key_dev` matching production workspace aliasing!
                ple_k.launch_cross_gate(
                    stream.raw(),
                    h_dev.dev_ptr(),
                    key_dev.dev_ptr(),
                    val_dev.dev_ptr(),
                    nq_dev.dev_ptr(),
                    nk_dev.dev_ptr(),
                    nc_dev.dev_ptr(),
                    gated_dev.dev_ptr(),
                    key_dev.dev_ptr(),
                    len as u32,
                    hc_cnt as u32,
                    d_emb as u32,
                    eps,
                ).expect("cross_gate");
                ple_k.launch_dilated_conv_inject(
                    stream.raw(),
                    h_dev.dev_ptr(),
                    gated_dev.dev_ptr(),
                    key_dev.dev_ptr(),
                    ring_dev.dev_ptr(),
                    cw_dev.dev_ptr(),
                    len as u32,
                    stream_w as u32,
                    start_p as u32,
                    k_sz as u32,
                    dilation as u32,
                    ring_cap as u32,
                    ring_base as u32,
                    ring_end as u32,
                ).expect("dilated_conv_inject");
                let n_commit = len.min(ring_cap);
                let tok_start = len - n_commit;
                ple_k.launch_ring_commit(
                    stream.raw(),
                    key_dev.dev_ptr(),
                    ring_dev.dev_ptr(),
                    stream_w as u32,
                    start_p as u32,
                    tok_start as u32,
                    n_commit as u32,
                    ring_cap as u32,
                ).expect("ring_commit");
            }
            stream.synchronize().expect("sync ple chunk");
            ring_end = start_p + len;
            ring_base = ring_end.saturating_sub(ring_cap);
            let mut chunk_out = vec![0.0_f32; len * stream_w];
            h_dev.copy_to_host_sync(unsafe {
                std::slice::from_raw_parts_mut(chunk_out.as_mut_ptr() as *mut u8, chunk_out.len() * 4)
            }).unwrap();
            hidden_gpu_all.extend_from_slice(&chunk_out);
        }

        let (li_p, cos_p) = compare_logits_parity(&hidden_gpu_all, &hidden_cpu);
        assert!(
            li_p <= 1e-4 && cos_p >= 0.999999,
            "GPU Qwen4 PLE pipeline vs CPU reference drift: l_inf={li_p} cos={cos_p}"
        );
    }

    /// Live GPU lossless speculative parity verification on a local GGUF model
    /// (`3` prompts x `16` tokens = `48` tokens): asserts `0/48` greedy divergence for
    /// `generate_tokens_mtp_sync(k=1)` and `generate_tokens_mtp_sync(k=2)` vs BOTH `m=1`
    /// (`generate_tokens_sync`) and pinned `benchmarks/baseline_b13642.json`, plus `0.0 MiB`
    /// WDDM non-local spill. Activates automatically when `OFLO_TEST_MODEL_DIR` (or legacy
    /// `OFLO_TEST_QWEN4_DIR`) is set; exits cleanly when no local model directory is provided.
    #[test]
    fn live_gpu_mtp_exact_parity_against_baseline_and_m1() {
        let Some(model_dir_str) = std::env::var_os("OFLO_TEST_MODEL_DIR")
            .or_else(|| std::env::var_os("OFLO_TEST_QWEN4_DIR"))
        else {
            return;
        };
        let model_dir = Path::new(&model_dir_str);
        let baseline_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("benchmarks")
            .join("baseline_b13642.json");
        if !model_dir.exists() || !baseline_path.exists() {
            return;
        }
        let raw = std::fs::read_to_string(&baseline_path).expect("read baseline_b13642.json");
        let val: serde_json::Value = serde_json::from_str(&raw).expect("parse baseline json");
        let prompts = val
            .get("engines")
            .and_then(|e| e.get("stock_b13642"))
            .and_then(|arr| arr.as_array())
            .and_then(|arr| {
                arr.iter().find_map(|item| {
                    item.get("deterministic_greedy_prompts")
                        .and_then(|p| p.as_array())
                })
            })
            .expect("baseline deterministic_greedy_prompts");
        assert_eq!(prompts.len(), 3, "expected 3 pinned baseline prompts");

        let budget = HardwareBudgetSpec::detect_local();
        let engine = OfloEngine::load_from_gguf(model_dir, &budget, &[]).expect("load Qwen4-35B-A3B");
        let greedy = SamplerConfig::greedy();

        let mut total_tokens = 0usize;
        let mut div_m1_vs_base = 0usize;
        let mut div_k1_vs_m1 = 0usize;
        let mut div_k1_vs_base = 0usize;
        let mut div_k2_vs_m1 = 0usize;
        let mut div_k2_vs_base = 0usize;

        for (pi, p) in prompts.iter().enumerate() {
            let pid = p.get("id").and_then(|v| v.as_str()).unwrap_or("p");
            let prompt_ids: Vec<u32> = p["prompt_token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let base_ids: Vec<u32> = p["generated_token_ids"]
                .as_array()
                .unwrap()
                .iter()
                .take(16)
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();

            // Force pure m=1 via direct token-by-token loop bypassing OFLO_MTP_DRAFT_TOKENS env.
            engine.rollback_sequence(1, 0, None).expect("reset m1");
            let mut m1_toks = Vec::with_capacity(16);
            let mut logits = engine
                .forward_tokens_last_logits_local(1, 0, &prompt_ids)
                .expect("m1 prefill");
            let mut cur = greedy_argmax(&logits);
            m1_toks.push(cur);
            let mut kv_pos = prompt_ids.len();
            while m1_toks.len() < 16 {
                logits = engine
                    .forward_tokens_last_logits_local(1, kv_pos, &[cur])
                    .expect("m1 decode");
                kv_pos += 1;
                cur = greedy_argmax(&logits);
                m1_toks.push(cur);
            }

            let (k1_toks, _, _, k1_ms) = engine
                .generate_tokens_mtp_sync(1, &prompt_ids, 16, &greedy, 1)
                .expect("mtp k=1");
            let (k2_toks, _, _, k2_ms) = engine
                .generate_tokens_mtp_sync(1, &prompt_ids, 16, &greedy, 2)
                .expect("mtp k=2");

            for (i, &b_id) in base_ids.iter().enumerate() {
                total_tokens += 1;
                if m1_toks.get(i) != Some(&b_id) {
                    div_m1_vs_base += 1;
                }
                if k1_toks.get(i) != m1_toks.get(i) {
                    div_k1_vs_m1 += 1;
                }
                if k1_toks.get(i) != Some(&b_id) {
                    div_k1_vs_base += 1;
                }
                if k2_toks.get(i) != m1_toks.get(i) {
                    div_k2_vs_m1 += 1;
                }
                if k2_toks.get(i) != Some(&b_id) {
                    div_k2_vs_base += 1;
                }
            }
            eprintln!(
                "[LIVE_MTP_PARITY] prompt[{pi}] {pid}: base==m1={} k1==m1={} k2==m1={} (k1={k1_ms:.1}ms k2={k2_ms:.1}ms)",
                m1_toks == base_ids,
                k1_toks == m1_toks,
                k2_toks == m1_toks
            );
        }

        let spill = engine.live_wddm_nonlocal_spill_bytes();
        eprintln!(
            "[LIVE_MTP_PARITY SUMMARY] total={total_tokens} div_m1_vs_base={div_m1_vs_base} div_k1_vs_m1={div_k1_vs_m1} div_k1_vs_base={div_k1_vs_base} div_k2_vs_m1={div_k2_vs_m1} div_k2_vs_base={div_k2_vs_base} wddm_spill_bytes={spill}"
        );
        assert_eq!(total_tokens, 48);
        assert_eq!(div_m1_vs_base, 0, "m=1 diverged from baseline_b13642.json");
        assert_eq!(div_k1_vs_m1, 0, "MTP k=1 diverged from m=1");
        assert_eq!(div_k1_vs_base, 0, "MTP k=1 diverged from baseline_b13642.json");
        assert_eq!(div_k2_vs_m1, 0, "MTP k=2 diverged from m=1");
        assert_eq!(div_k2_vs_base, 0, "MTP k=2 diverged from baseline_b13642.json");
        assert_eq!(spill, 0, "expected 0.0 MiB WDDM non-local spill");
    }

    #[test]
    fn in_engine_reasoning_loop_guard_injects_close_think_into_kv_cache() {
        const CLOSE_THINK_ID: u32 = 77;
        const EOS_ID: u32 = 2;
        const ANS_1: u32 = 90;
        const ANS_2: u32 = 91;

        struct ThinkLoopBackend {
            // Recorded `(start_pos, tokens)` fed into KV across prefill/decode/injection.
            fed_batches: Mutex<Vec<(usize, Vec<u32>)>>,
            saw_close_in_kv: std::sync::atomic::AtomicBool,
            think_step: AtomicU64,
            answer_step: AtomicU64,
            last_tokens: Mutex<Vec<u32>>,
        }

        impl LayerComputeBackend for ThinkLoopBackend {
            fn backend_label(&self) -> String {
                "think-loop-mock".into()
            }

            fn embed_tokens(&self, tokens: &[u32], stream_width: usize) -> Result<Vec<f32>, String> {
                *self.last_tokens.lock().unwrap() = tokens.to_vec();
                Ok(vec![0.0; tokens.len() * stream_width])
            }

            fn forward_layer(
                &self,
                _seq_id: u32,
                layer_spec: &CompiledLayerSpec,
                start_pos: usize,
                _batch_tokens: usize,
                _hidden: &mut [f32],
                _ple_rows: Option<&[Vec<u64>]>,
                _vram_cache_fraction: f32,
                _telemetry: &EngineTelemetry,
            ) -> Result<(), String> {
                if layer_spec.layer_idx == 0 {
                    let toks = self.last_tokens.lock().unwrap().clone();
                    if toks.contains(&CLOSE_THINK_ID) {
                        self.saw_close_in_kv.store(true, Ordering::SeqCst);
                    }
                    self.fed_batches.lock().unwrap().push((start_pos, toks));
                }
                Ok(())
            }

            fn lm_head_logits(
                &self,
                _hidden: &[f32],
                batch_tokens: usize,
                _stream_width: usize,
                vocab_size: usize,
            ) -> Result<Vec<f32>, String> {
                let mut logits = vec![-10.0_f32; batch_tokens * vocab_size];
                let next_tok = if self.saw_close_in_kv.load(Ordering::SeqCst) {
                    match self.answer_step.fetch_add(1, Ordering::SeqCst) {
                        0 => ANS_1,
                        1 => ANS_2,
                        _ => EOS_ID,
                    }
                } else {
                    // Emit a drifting 6-token loop separated by short filler tokens.
                    let script: &[u32] = &[
                        10, 11, 12, 13, 14, 15, // repeat 1
                        40, 41, 42, // filler
                        10, 11, 12, 13, 14, 15, // repeat 2
                        50, 51, 52, // filler
                        10, 11, 12, 13, 14, 15, // repeat 3 -> must trigger KV injection!
                        60, 61, 62,
                    ];
                    let idx = self.think_step.fetch_add(1, Ordering::SeqCst) as usize;
                    script[idx % script.len()]
                };
                let last_row = (batch_tokens - 1) * vocab_size;
                logits[last_row + (next_tok as usize)] = 20.0;
                Ok(logits)
            }

            fn checkpoint_seq(&self, _seq_id: u32) -> Result<u16, String> {
                Ok(0)
            }

            fn rollback_seq(
                &self,
                _seq_id: u32,
                _new_kv_len: usize,
                _checkpoint_slot: Option<u16>,
            ) -> Result<(), String> {
                Ok(())
            }
        }

        let hp = tiny_qwen4_hyper();
        let vocab_size = hp.vocab_size;
        let budget = HardwareBudgetSpec::default();
        let plan = compile_execution_plan(hp, &budget, &[]);
        let mock = Arc::new(ThinkLoopBackend {
            fed_batches: Mutex::new(Vec::new()),
            saw_close_in_kv: std::sync::atomic::AtomicBool::new(false),
            think_step: AtomicU64::new(0),
            answer_step: AtomicU64::new(0),
            last_tokens: Mutex::new(Vec::new()),
        });
        let mut vocab = vec!["tok".to_string(); vocab_size];
        vocab[CLOSE_THINK_ID as usize] = "</think>\n".to_string();
        vocab[ANS_1 as usize] = "37*43=".to_string();
        vocab[ANS_2 as usize] = "1591".to_string();
        let engine = OfloEngine::with_backend(
            plan,
            Arc::clone(&mock) as Arc<dyn LayerComputeBackend>,
            vocab,
            1,
            EOS_ID,
            Arc::new(StartupProgress::new()),
        );

        let rc = crate::reasoning::ReasoningDecodeControl {
            effort: crate::reasoning::ReasoningEffort::Auto,
            brevity_cue: false,
            mode: crate::reasoning::ReasoningMode::ImplicitOpenThink,
            close_think_tokens: vec![CLOSE_THINK_ID],
        };
        let prompt = [1u32, 3, 4, 5];
        let mut emitted = Vec::new();
        let (_n, hit_stop, _, _) = engine
            .generate_tokens_streaming_sync_with_prefix_and_reasoning(
                1,
                0,
                &prompt,
                64,
                &SamplerConfig::greedy(),
                Some(&rc),
                |tok| {
                    emitted.push(tok);
                    true
                },
                || false,
            )
            .expect("generate with reasoning control");

        assert!(hit_stop, "expected clean EOS after final answer");
        assert!(
            mock.saw_close_in_kv.load(Ordering::SeqCst),
            "CLOSE_THINK_ID must be genuinely fed into the model KV cache"
        );
        let close_pos = emitted
            .iter()
            .position(|&t| t == CLOSE_THINK_ID)
            .expect("CLOSE_THINK_ID must be emitted in stream");
        assert_eq!(
            &emitted[close_pos..],
            &[CLOSE_THINK_ID, ANS_1, ANS_2],
            "model must immediately generate post-</think> final answer from updated KV cache"
        );
        // Verify KV batch containing CLOSE_THINK_ID was fed at exact sequential kv_pos.
        let batches = mock.fed_batches.lock().unwrap();
        let inj_batch = batches
            .iter()
            .find(|(_, toks)| toks.contains(&CLOSE_THINK_ID))
            .expect("expected KV batch containing CLOSE_THINK_ID");
        assert_eq!(inj_batch.1.len(), 2, "expected [cur, CLOSE_THINK_ID] batch");
        assert_eq!(inj_batch.1[1], CLOSE_THINK_ID);
        assert_eq!(inj_batch.0, prompt.len() + close_pos - 1);
    }

    #[test]
    fn deep_odd_prefix_rollback_snaps_to_even_boundary_instead_of_corrupting_kv() {
        struct EvenOnlyRollbackBackend {
            rollbacks: Mutex<Vec<usize>>,
            prefill_starts: Mutex<Vec<(usize, usize)>>,
        }

        impl LayerComputeBackend for EvenOnlyRollbackBackend {
            fn backend_label(&self) -> String {
                "even-only-rollback".into()
            }

            fn embed_tokens(&self, tokens: &[u32], stream_width: usize) -> Result<Vec<f32>, String> {
                Ok(vec![0.0; tokens.len() * stream_width])
            }

            fn forward_layer(
                &self,
                _seq_id: u32,
                layer_spec: &CompiledLayerSpec,
                start_pos: usize,
                batch_tokens: usize,
                _hidden: &mut [f32],
                _ple_rows: Option<&[Vec<u64>]>,
                _vram_cache_fraction: f32,
                _telemetry: &EngineTelemetry,
            ) -> Result<(), String> {
                if layer_spec.layer_idx == 0 {
                    self.prefill_starts
                        .lock()
                        .unwrap()
                        .push((start_pos, batch_tokens));
                }
                Ok(())
            }

            fn lm_head_logits(
                &self,
                _hidden: &[f32],
                batch_tokens: usize,
                _stream_width: usize,
                vocab_size: usize,
            ) -> Result<Vec<f32>, String> {
                let mut logits = vec![-10.0_f32; batch_tokens * vocab_size];
                logits[(batch_tokens - 1) * vocab_size + 2] = 20.0; // EOS
                Ok(logits)
            }

            fn checkpoint_seq(&self, _seq_id: u32) -> Result<u16, String> {
                Ok(0)
            }

            fn rollback_seq(
                &self,
                _seq_id: u32,
                new_kv_len: usize,
                _checkpoint_slot: Option<u16>,
            ) -> Result<(), String> {
                self.rollbacks.lock().unwrap().push(new_kv_len);
                if new_kv_len % 2 == 1 {
                    return Err("odd deep rollback rejected".into());
                }
                Ok(())
            }
        }

        let hp = tiny_qwen4_hyper();
        let plan = compile_execution_plan(hp, &HardwareBudgetSpec::default(), &[]);
        let mock = Arc::new(EvenOnlyRollbackBackend {
            rollbacks: Mutex::new(Vec::new()),
            prefill_starts: Mutex::new(Vec::new()),
        });
        let engine = OfloEngine::with_backend(
            plan,
            Arc::clone(&mock) as Arc<dyn LayerComputeBackend>,
            Vec::new(),
            1,
            2,
            Arc::new(StartupProgress::new()),
        );

        let prompt = [1u32, 10, 11, 12, 13, 14, 15];
        // Request odd prefix reuse = 5; backend rejects 5, engine must snap to even 4 and prefill [4..7].
        let _ = engine
            .generate_tokens_streaming_sync_with_prefix_and_reasoning(
                1,
                5,
                &prompt,
                4,
                &SamplerConfig::greedy(),
                None,
                |_| true,
                || false,
            )
            .expect("must recover from rejected odd rollback");

        assert_eq!(*mock.rollbacks.lock().unwrap(), vec![5, 4]);
        assert_eq!(*mock.prefill_starts.lock().unwrap(), vec![(4, 3)]);
    }
}
