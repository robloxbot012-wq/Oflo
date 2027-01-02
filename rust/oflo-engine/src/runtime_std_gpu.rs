//! Plan-specialized Blackwell/Ada/Ampere GPU runtime for all standard GQA / Dense / Hybrid
//! architectures validated by [`ValidatedModelContract`]:
//! - **Muse-Glimmer** (unweighted embd RMSNorm, `[T,T,T,F]` SWA Normal RoPE / global NoPE,
//!   separate `attn_gate` sigmoid before `wo`, sandwich `post_attention_norm`/`post_ffw_norm`
//!   with `eps = 1e-8`, `logit_scale`, `final_logit_softcapping`)
//! - **Qwen2 / Qwen3 / Qwen3-MoE / Qwen3.5 / Llama 3 / Llama 4 / GLM-4 / GLM-4.5-Air / Mixtral / Gemma**
//!
//! Strictly guards every GDDR7 allocation through a caller-supplied VRAM budget closure (backed
//! by `WddmVramBudget::try_reserve()`), guaranteeing `0.0 MiB` Windows WDDM Shared GPU Memory
//! spill even on 30B+ models (`Muse-Glimmer-1.5-30B-Q4_K_M.gguf` on 16 GiB RTX 5080): layers
//! that fit inside VRAM execute 100% on GPU using the additive `oflo-cuda` v8.2 kernels, and
//! any overflow tail layers execute seamlessly on Zen 5 AVX-512 CPU via [`runtime_cpu_typed`]
//! with identical mathematical parity.

use crate::arch::MoeGatingFunc;
use crate::contract::{
    DenseFfnBinding, ExpertStorageBinding, FfnActivationKind, NormKind, PostNormMode, QkNormSpec,
    TensorId, ValidatedFfn, ValidatedLayerContract, ValidatedMixer, ValidatedModelContract,
};
use crate::gpu_moe_pool::{GpuMoeExpertPool, GpuMoeSliceLoader};
use crate::http_server::EngineTelemetry;
use crate::parity_tap::{emit_parity_tap, ParityStage, ParityTapSink};
use crate::runtime_cpu_typed::{
    apply_norm_kind_f32, forward_standard_layer, CpuTypedScratch, CpuTypedState,
    CpuTypedWeightReader, LayerKvState,
};
use oflo_cpu::WeightLayout;
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaDevicePtr, CudaEvent, CudaGraphBucketCache, CudaStream,
    CudaStreamHandle, GraphBucketKey, KernelDispatcher, OfloActivationDtype, OfloFlashAttnDesc,
    OfloGemmDesc, OfloGemvDesc, OfloKvDtype, OfloMoeExpertDesc, OfloQuantFormat, OfloWeightLayout,
};
use oflo_tensor::QuantFormat;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

const PAGE_TOKENS: usize = 16;
const MAX_SPLITKV_SPLITS: usize = 8;
const STREAM_PREFILL_MIN_BATCH: usize = 16;
const GRAPH_FIXED_SPLITKV_SPLITS: u32 = 4;
const MOE_RESIDENT_MAX_HITS: usize = 64;
const MOE_RESIDENT_MAX_BATCH: usize = 8;

#[inline]
const fn align_up_256(n: usize) -> usize {
    (n + 255) & !255
}

#[inline]
fn force_fp32_prefill() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    *FORCE.get_or_init(|| {
        std::env::var("OFLO_STD_GPU_PREFILL_FP32")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Resident 2D weight matrix in GDDR7 VRAM.
struct GpuMatrix2d {
    buf: CudaDeviceBuffer,
    rows: u32,
    cols: u32,
    quant: OfloQuantFormat,
    layout: OfloWeightLayout,
    use_iq_gemv: bool,
}

/// Optional GPU-resident shared expert weights inside [`GpuMoeResidentLayer`].
struct GpuMoeSharedExpert {
    gate: GpuMatrix2d,
    up: GpuMatrix2d,
    down: GpuMatrix2d,
    shared_dim: usize,
    swiglu_clamp: f32,
}

/// 100% GPU-resident contiguous expert slab + router bundle for fit-in-VRAM MoE layers
/// (OLMoE, Qwen3-MoE, Mixtral, GLM-4.5-Air, etc.), executing Router -> `moe_router_mailbox_v2`
/// -> `moe_grouped_forward` entirely on GPU with ZERO host syncs and full CUDA Graph replay!
struct GpuMoeResidentLayer {
    router_w: GpuMatrix2d,
    router_bias: Option<CudaDeviceBuffer>,
    /// Identity `[0, 1, ..., n_experts - 1]` cache directory for `oflo_moe_router_mailbox_v2_f32`.
    cache_dir: CudaDeviceBuffer,
    /// Single contiguous VRAM buffer holding all `n_experts` packed `[gate, up, down]` slabs.
    expert_slab_buf: CudaDeviceBuffer,
    expert_slot_stride: u64,
    up_offset: u64,
    down_offset: u64,
    n_experts: u32,
    top_k: u32,
    expert_dim: u32,
    gating_func_code: u32,
    n_groups: u32,
    topk_groups: u32,
    norm_topk_prob: u32,
    routed_scaling_factor: f32,
    gate_up_quant: OfloQuantFormat,
    down_quant: OfloQuantFormat,
    weight_layout: OfloWeightLayout,
    shared: Option<GpuMoeSharedExpert>,
}

/// Reusable GPU device scratch for 100% GPU-resident [`GpuLayerFfn::MoeResident`] layers.
struct GpuMoeResidentScratch {
    d_router_logits: CudaDeviceBuffer,
    d_hit_expert_ids: CudaDeviceBuffer,
    d_hit_slot_ids: CudaDeviceBuffer,
    d_hit_token_masks: CudaDeviceBuffer,
    d_hit_weights: CudaDeviceBuffer,
    d_hit_count: CudaDeviceBuffer,
    d_moe_mid: CudaDeviceBuffer,
    d_shexp_out: CudaDeviceBuffer,
}

/// GPU-resident FFN weights for a standard GQA layer (Dense Split, Dense FusedGateUp,
/// 100% GPU-resident grouped MoE, or 3-tier `GpuMoeExpertPool` for oversized MoE).
enum GpuLayerFfn {
    DenseSplit {
        gate: GpuMatrix2d,
        up: GpuMatrix2d,
        down: GpuMatrix2d,
    },
    DenseFused {
        gate_up: GpuMatrix2d,
        down: GpuMatrix2d,
        ffn_dim: usize,
    },
    /// 100% GPU-resident fit-in-VRAM MoE executed via `moe_router_mailbox_v2` + `moe_grouped_forward`
    /// (zero host syncs, zero D2H/H2D bounces, full CUDA Graph replay for `m = 1, 2, 4, 8`!).
    MoeResident(Box<GpuMoeResidentLayer>),
    /// 3-tier MoE FFN executed via [`StandardGpuRuntime::moe_pool`] (oversized MoE / exotic routing).
    MoePool,
}

/// Per-layer GPU-resident weight bundle for a standard GQA + Dense/MoE layer (incl. Muse-Glimmer, OLMoE, Mixtral, Qwen-MoE, GLM-4).
struct GpuGqaDenseLayer {
    attn_norm: CudaDeviceBuffer,
    attn_norm_bias: Option<CudaDeviceBuffer>,
    q: GpuMatrix2d,
    k: GpuMatrix2d,
    v: GpuMatrix2d,
    q_bias: Option<CudaDeviceBuffer>,
    k_bias: Option<CudaDeviceBuffer>,
    v_bias: Option<CudaDeviceBuffer>,
    q_norm: Option<CudaDeviceBuffer>,
    k_norm: Option<CudaDeviceBuffer>,
    /// `true` when `attn_q_norm`/`attn_k_norm` are full-vector `[n_head * head_dim]` (OLMoE/OLMo2)
    /// rather than per-head `[head_dim]` (Qwen3/Gemma).
    qk_norm_is_full_vec: bool,
    separate_attn_gate: Option<GpuMatrix2d>,
    wo: GpuMatrix2d,
    wo_bias: Option<CudaDeviceBuffer>,
    attn_post_norm: Option<CudaDeviceBuffer>,
    ffn_norm: CudaDeviceBuffer,
    ffn_norm_bias: Option<CudaDeviceBuffer>,
    ffn: GpuLayerFfn,
    ffn_post_norm: Option<CudaDeviceBuffer>,
    // Per-layer FP16 paged KV cache in GDDR7 VRAM: [max_pages, PAGE_TOKENS, n_kv, head_dim]
    k_cache: CudaDeviceBuffer,
    v_cache: CudaDeviceBuffer,
    max_pages: usize,
}

/// Reusable GPU device scratch buffers for `StandardGpuRuntime`.
struct GpuStdScratch {
    d_hidden: CudaDeviceBuffer,
    d_residual: CudaDeviceBuffer,
    d_normed: CudaDeviceBuffer,
    d_proj_out: CudaDeviceBuffer,
    d_q: CudaDeviceBuffer,
    d_k: CudaDeviceBuffer,
    d_v: CudaDeviceBuffer,
    d_attn_ctx: CudaDeviceBuffer,
    d_attn_gate: CudaDeviceBuffer,
    d_ffn_gate: CudaDeviceBuffer,
    d_ffn_up: CudaDeviceBuffer,
    /// Pre-allocated contiguous `[cap, 2 * max_ffn]` scratch for `DenseFused` layers
    /// (eliminates per-layer runtime `cuMemAlloc` + `cuStreamSynchronize`!).
    d_ffn_fused_gu: Option<CudaDeviceBuffer>,
    /// Pre-allocated scratch for 100% GPU-resident `GpuLayerFfn::MoeResident` layers.
    moe_resident: Option<GpuMoeResidentScratch>,
    d_split_o: CudaDeviceBuffer,
    d_split_lse: CudaDeviceBuffer,
    d_page_table: CudaDeviceBuffer,
    d_positions: CudaDeviceBuffer,
    d_logits: Option<CudaDeviceBuffer>,
}

/// 2-slot double-buffered asynchronous PCIe ring (`DenseLayerStreamRing`) for streaming
/// RAM-resident overflow dense layers through the GPU with overlapped `dma_stream` H2D ||
/// compute `stream` GEMM/GEMV synchronized solely by GPU `CudaEvent`s (`0.0 MiB` WDDM spill!).
struct DenseLayerStreamRing {
    d_weight: CudaDeviceBuffer,
    /// Second weight staging slot enabling true ping-pong double-buffered async H2D/compute overlap.
    d_weight_b: Option<CudaDeviceBuffer>,
    dma_stream: Option<CudaStream>,
    h2d_done: [Option<CudaEvent>; 2],
    compute_done: [Option<CudaEvent>; 2],
    /// Keeps host weight backing buffers alive across asynchronous `cuMemcpyHtoDAsync_v2`.
    in_flight_host: [Option<Arc<Vec<u8>>>; 2],
    next_slot: usize,
    d_tmp_k_cache: CudaDeviceBuffer,
    d_tmp_v_cache: CudaDeviceBuffer,
    d_norm_tmp: CudaDeviceBuffer,
    d_q_norm_tmp: CudaDeviceBuffer,
    d_k_norm_tmp: CudaDeviceBuffer,
    d_q_bias_tmp: CudaDeviceBuffer,
    d_k_bias_tmp: CudaDeviceBuffer,
    d_v_bias_tmp: CudaDeviceBuffer,
    d_wo_bias_tmp: CudaDeviceBuffer,
    max_pages: usize,
    host_1d_tmp: Vec<f32>,
    host_kv_f32_tmp: Vec<f32>,
}

impl DenseLayerStreamRing {
    #[inline]
    fn has_double_buffer(&self) -> bool {
        self.d_weight_b.is_some()
            && self.dma_stream.is_some()
            && self.h2d_done[0].is_some()
            && self.h2d_done[1].is_some()
            && self.compute_done[0].is_some()
            && self.compute_done[1].is_some()
    }

    #[inline]
    fn slot_buf(&self, slot: usize) -> &CudaDeviceBuffer {
        if slot == 1 {
            self.d_weight_b.as_ref().unwrap_or(&self.d_weight)
        } else {
            &self.d_weight
        }
    }

    #[inline]
    fn take_next_slot(&mut self) -> usize {
        if self.d_weight_b.is_some() {
            let s = self.next_slot & 1;
            self.next_slot ^= 1;
            s
        } else {
            0
        }
    }

    /// Enqueues an asynchronous H2D upload of `bytes` into `slot` on `dma_stream` (waiting only
    /// on `compute_done[slot]` on GPU — ZERO host sync!) and records `h2d_done[slot]`.
    fn enqueue_h2d_slot(
        &mut self,
        ctx: &CudaContext,
        slot: usize,
        bytes: Arc<Vec<u8>>,
    ) -> Result<CudaDevicePtr, String> {
        let dev_buf = self.slot_buf(slot);
        if bytes.len() > dev_buf.len() {
            return Err(format!(
                "streamed matrix {}B exceeds DenseLayerStreamRing slot[{slot}] {}B",
                bytes.len(),
                dev_buf.len()
            ));
        }
        let dev_ptr = dev_buf.dev_ptr();
        if let (Some(ref dma), Some(ref h2d_ev), Some(ref comp_ev)) = (
            &self.dma_stream,
            &self.h2d_done[slot],
            &self.compute_done[slot],
        ) {
            // Wait on GPU for prior compute using `slot` to finish before overwriting it.
            dma.wait_event(comp_ev)
                .map_err(|e| format!("DenseLayerStreamRing dma wait compute_done: {e}"))?;
            // Ensure previous host buffer on this slot is no longer read by DMA before dropping.
            if self.in_flight_host[slot].is_some() {
                h2d_ev
                    .synchronize()
                    .map_err(|e| format!("DenseLayerStreamRing h2d_ev sync: {e}"))?;
                self.in_flight_host[slot] = None;
            }
            ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
            ctx.driver()
                .check("cuMemcpyHtoDAsync_v2", unsafe {
                    (ctx.driver().cu_memcpy_htod_async_v2)(
                        dev_ptr.as_raw(),
                        bytes.as_ptr() as *const c_void,
                        bytes.len(),
                        dma.raw().as_raw(),
                    )
                })
                .map_err(|e| format!("DenseLayerStreamRing h2d async: {e}"))?;
            dma.record_event(h2d_ev)
                .map_err(|e| format!("DenseLayerStreamRing record h2d_done: {e}"))?;
            self.in_flight_host[slot] = Some(bytes);
        } else {
            memcpy_h2d_sync(ctx, dev_ptr, &bytes)?;
        }
        Ok(dev_ptr)
    }

    /// Makes compute `stream` wait on `h2d_done[slot]` on GPU (zero host sync!).
    fn compute_wait_h2d(
        &self,
        ctx: &CudaContext,
        compute_stream: CudaStreamHandle,
        slot: usize,
    ) -> Result<(), String> {
        if let Some(ref h2d_ev) = self.h2d_done[slot] {
            ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
            ctx.driver()
                .check("cuStreamWaitEvent", unsafe {
                    (ctx.driver().cu_stream_wait_event)(compute_stream.as_raw(), h2d_ev.raw(), 0)
                })
                .map_err(|e| format!("DenseLayerStreamRing compute wait h2d_done: {e}"))?;
        }
        Ok(())
    }

    /// Records `compute_done[slot]` on compute `stream` so `dma_stream` can recycle `slot`.
    fn record_compute_done(
        &self,
        ctx: &CudaContext,
        compute_stream: CudaStreamHandle,
        slot: usize,
    ) -> Result<(), String> {
        if let Some(ref comp_ev) = self.compute_done[slot] {
            ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
            ctx.driver()
                .check("cuEventRecord", unsafe {
                    (ctx.driver().cu_event_record)(comp_ev.raw(), compute_stream.as_raw())
                })
                .map_err(|e| format!("DenseLayerStreamRing record compute_done: {e}"))?;
        }
        Ok(())
    }

    fn drain_dma_host_refs(&mut self) {
        for slot in 0..2 {
            if self.in_flight_host[slot].is_some() {
                if let Some(ref h2d_ev) = self.h2d_done[slot] {
                    let _ = h2d_ev.synchronize();
                }
                self.in_flight_host[slot] = None;
            }
        }
    }
}

/// Plan-specialized hybrid GPU+CPU runtime for standard GQA/Dense/MoE/Hybrid architectures.
pub struct StandardGpuRuntime {
    ctx: Arc<CudaContext>,
    layers: Vec<Option<GpuGqaDenseLayer>>,
    active_layers: Option<Range<usize>>,
    output_norm: Option<CudaDeviceBuffer>,
    output_norm_bias: Option<CudaDeviceBuffer>,
    lm_head: Option<GpuMatrix2d>,
    moe_pool: GpuMoeExpertPool,
    gpu_moe_layer_count: usize,
    gpu_moe_resident_layer_count: usize,
    scratch: GpuStdScratch,
    prefill_batch_cap: usize,
    stream_staging: Option<DenseLayerStreamRing>,
    /// Bounded LRU CUDA Graph cache (`m in {1, 2, 4, 8}`) for fit-in-VRAM trunks.
    graph_cache: CudaGraphBucketCache,
    graph_stream: Option<CudaStream>,
    graph_plan_id: u64,
    graph_captures: AtomicU64,
    graph_replays: AtomicU64,
    /// Host synchronization telemetry per decode token.
    total_decode_host_syncs: AtomicU64,
    total_decode_tokens: AtomicU64,
    last_decode_host_syncs: AtomicU64,
    host_hidden_batch: Vec<f32>,
    host_pos_batch: Vec<u32>,
    max_seq_len: usize,
    gpu_layer_count: usize,
    /// Per-sequence CPU fallback state for overflow/non-GPU layers (`seq_id -> CpuTypedState`).
    cpu_states: HashMap<u32, CpuTypedState>,
    cpu_scratch: CpuTypedScratch,
}

#[inline]
fn is_iq_lut_quant(q: QuantFormat) -> bool {
    matches!(
        q,
        QuantFormat::IQ1S
            | QuantFormat::IQ1M
            | QuantFormat::IQ2XXS
            | QuantFormat::IQ2XS
            | QuantFormat::IQ2S
            | QuantFormat::IQ3XXS
            | QuantFormat::IQ3S
            | QuantFormat::IQ4NL
            | QuantFormat::IQ4XS
    )
}

#[inline]
fn memcpy_h2d_async(
    ctx: &CudaContext,
    dst: CudaDevicePtr,
    src: &[u8],
    stream: CudaStreamHandle,
) -> Result<(), String> {
    if src.is_empty() {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemcpyHtoDAsync_v2", unsafe {
            (ctx.driver().cu_memcpy_htod_async_v2)(
                dst.as_raw(),
                src.as_ptr() as *const c_void,
                src.len(),
                stream.as_raw(),
            )
        })
        .map_err(|e| format!("cuMemcpyHtoDAsync_v2: {e}"))
}

#[inline]
fn memcpy_d2d_async(
    ctx: &CudaContext,
    dst: CudaDevicePtr,
    src: CudaDevicePtr,
    byte_len: usize,
    stream: CudaStreamHandle,
) -> Result<(), String> {
    if byte_len == 0 {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemcpyDtoDAsync_v2", unsafe {
            (ctx.driver().cu_memcpy_dtod_async_v2)(
                dst.as_raw(),
                src.as_raw(),
                byte_len,
                stream.as_raw(),
            )
        })
        .map_err(|e| format!("cuMemcpyDtoDAsync_v2: {e}"))
}

#[inline]
fn sync_stream(ctx: &CudaContext, stream: CudaStreamHandle) -> Result<(), String> {
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuStreamSynchronize", unsafe {
            (ctx.driver().cu_stream_synchronize)(stream.as_raw())
        })
        .map_err(|e| format!("cuStreamSynchronize: {e}"))
}

#[inline]
fn is_gpu_compatible_gqa_dense(layer: &ValidatedLayerContract) -> bool {
    match (&layer.mixer, &layer.ffn) {
        (
            ValidatedMixer::Gqa(g),
            ValidatedFfn::Dense {
                binding: DenseFfnBinding::Split { .. },
                ..
            },
        ) => {
            g.key_head_dim == g.value_head_dim
                && g.key_head_dim <= 256
                && !g.gated_q_interleaved
                && g.chunk_size.is_none()
        }
        _ => false,
    }
}

#[inline]
fn memcpy_h2d_sync(ctx: &CudaContext, dst: CudaDevicePtr, src: &[u8]) -> Result<(), String> {
    if src.is_empty() {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemcpyHtoD_v2", unsafe {
            (ctx.driver().cu_memcpy_htod_v2)(dst.as_raw(), src.as_ptr() as *const c_void, src.len())
        })
        .map_err(|e| format!("cuMemcpyHtoD_v2: {e}"))?;
    ctx.driver()
        .check("cuStreamSynchronize(0)", unsafe {
            (ctx.driver().cu_stream_synchronize)(std::ptr::null_mut())
        })
        .map_err(|e| format!("cuStreamSynchronize(0): {e}"))
}

#[inline]
fn memcpy_d2h_sync(ctx: &CudaContext, src: CudaDevicePtr, dst: &mut [u8]) -> Result<(), String> {
    if dst.is_empty() {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemcpyDtoH_v2", unsafe {
            (ctx.driver().cu_memcpy_dtoh_v2)(
                dst.as_mut_ptr() as *mut c_void,
                src.as_raw(),
                dst.len(),
            )
        })
        .map_err(|e| format!("cuMemcpyDtoH_v2: {e}"))
}

#[inline]
fn to_oflo_layout(l: WeightLayout) -> OfloWeightLayout {
    match l {
        WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
        WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa,
    }
}

/// Host loader callback supplying raw/Tile128 2D weight bytes and 1D FP32 vectors during preload.
pub type LoadedMatrix2d = (Arc<Vec<u8>>, usize, usize, QuantFormat, WeightLayout);

pub trait GpuPreloadSource {
    fn load_1d_f32(&self, id: TensorId) -> Result<Vec<f32>, String>;
    fn load_2d_bytes(&self, id: TensorId) -> Result<LoadedMatrix2d, String>;
    /// Optional 3D slice loader for Packed3D MoE expert tensors (`[d_in, d_out, n_experts]`).
    fn load_moe_packed_slice(
        &self,
        _id: TensorId,
        _slice_idx: usize,
        _expected_rows: usize,
    ) -> Result<LoadedMatrix2d, String> {
        Err("load_moe_packed_slice not supported by this GpuPreloadSource".into())
    }
    /// Cheap metadata-only byte-size estimate for atomic per-layer VRAM reservation (0 disk I/O).
    fn matrix_2d_byte_len(&self, _id: TensorId) -> Option<u64> {
        None
    }
    /// Reclaims the duplicate host RAM copy once a 2D weight matrix is resident in GDDR7 VRAM.
    fn evict_host_2d(&self, _id: TensorId) {}
    /// Reclaims a host RAM 3D MoE slice copy once resident in GDDR7 VRAM.
    fn evict_host_moe_slice(&self, _id: TensorId, _slice_idx: usize) {}
}

struct PreloadMoeAdapter<'a, S: GpuPreloadSource>(&'a S);

impl<S: GpuPreloadSource> GpuMoeSliceLoader for PreloadMoeAdapter<'_, S> {
    fn load_packed_slice(
        &self,
        id: TensorId,
        slice_idx: usize,
        expected_rows: usize,
    ) -> Result<LoadedMatrix2d, String> {
        self.0.load_moe_packed_slice(id, slice_idx, expected_rows)
    }

    fn load_unfused_2d(&self, id: TensorId) -> Result<LoadedMatrix2d, String> {
        self.0.load_2d_bytes(id)
    }

    fn evict_host_packed_slice(&self, id: TensorId, slice_idx: usize) {
        self.0.evict_host_moe_slice(id, slice_idx);
    }

    fn evict_host_unfused_2d(&self, id: TensorId) {
        self.0.evict_host_2d(id);
    }
}

struct ReaderMoeAdapter<'a, W: CpuTypedWeightReader>(&'a W);

impl<W: CpuTypedWeightReader> GpuMoeSliceLoader for ReaderMoeAdapter<'_, W> {
    fn load_packed_slice(
        &self,
        _id: TensorId,
        _slice_idx: usize,
        _expected_rows: usize,
    ) -> Result<LoadedMatrix2d, String> {
        Err("live packed-3d admission unavailable on generic CpuTypedWeightReader".into())
    }

    fn load_unfused_2d(&self, id: TensorId) -> Result<LoadedMatrix2d, String> {
        self.0
            .load_2d_raw_for_gpu(id)?
            .ok_or_else(|| "load_2d_raw_for_gpu unavailable".into())
    }
}

impl StandardGpuRuntime {
    /// Initializes [`StandardGpuRuntime`] across all layers, reserving scratch + KV + per-layer
    /// weights strictly through `try_reserve_vram` so `WddmVramBudget` is never exceeded.
    pub fn try_new<S, R>(
        ctx: Arc<CudaContext>,
        contract: &ValidatedModelContract,
        max_seq_len: usize,
        source: &S,
        try_reserve_vram: R,
    ) -> Result<Self, String>
    where
        S: GpuPreloadSource,
        R: FnMut(u64) -> bool,
    {
        Self::try_new_for_layer_range(ctx, contract, max_seq_len, None, source, try_reserve_vram)
    }

    /// Initializes [`StandardGpuRuntime`] allocating GPU weights, KV cache, and MoE slab pool
    /// strictly for `active_layers` (or all layers when `None`) — enabling stage-selective
    /// allocation on `oflo-rpc` workers.
    pub fn try_new_for_layer_range<S, R>(
        ctx: Arc<CudaContext>,
        contract: &ValidatedModelContract,
        max_seq_len: usize,
        active_layers: Option<Range<usize>>,
        source: &S,
        mut try_reserve_vram: R,
    ) -> Result<Self, String>
    where
        S: GpuPreloadSource,
        R: FnMut(u64) -> bool,
    {
        let d_emb = contract.d_emb;
        let max_pages = max_seq_len.div_ceil(PAGE_TOKENS).max(4);

        let mut max_q = d_emb;
        let mut max_kv = d_emb;
        let mut max_ffn = d_emb;
        let mut max_nh = 1usize;
        let mut max_hd = 64usize;
        let mut max_n_experts = 0usize;
        let mut max_moe_ed = 0usize;
        let mut has_dense_fused = false;
        for l in &contract.layers {
            if let ValidatedMixer::Gqa(g) = &l.mixer {
                max_q = max_q.max(g.n_head * g.key_head_dim);
                max_kv = max_kv.max(g.n_kv_head * g.key_head_dim);
                max_nh = max_nh.max(g.n_head);
                max_hd = max_hd.max(g.key_head_dim);
            }
            match &l.ffn {
                ValidatedFfn::Dense { binding, .. } => {
                    let fd = match *binding {
                        DenseFfnBinding::Split { ffn_dim, .. } => ffn_dim,
                        DenseFfnBinding::FusedGateUp { ffn_dim, .. } => {
                            has_dense_fused = true;
                            ffn_dim
                        }
                    };
                    max_ffn = max_ffn.max(fd);
                }
                ValidatedFfn::Moe {
                    n_experts,
                    expert_dim,
                    shared,
                    ..
                } => {
                    max_n_experts = max_n_experts.max(*n_experts);
                    max_moe_ed = max_moe_ed.max(*expert_dim);
                    if let Some(sh) = shared {
                        max_ffn = max_ffn.max(sh.shared_dim);
                    }
                }
            }
        }

        // Reserve fixed GPU scratch buffers FIRST (try batched prefill cap 256 -> 128 -> 64 -> 1)
        let split_o_elems = MAX_SPLITKV_SPLITS * max_nh * max_hd;
        let split_lse_elems = MAX_SPLITKV_SPLITS * max_nh * 2;
        let fused_extra = if has_dense_fused { 2 * max_ffn } else { 0 };
        let mut prefill_batch_cap = 0usize;
        for &cand in &[256usize, 128, 64, 1] {
            let need = ((cand * (4 * d_emb + 3 * max_q + 2 * max_kv + 2 * max_ffn + fused_extra)
                + split_o_elems
                + split_lse_elems
                + max_pages
                + cand.max(4))
                * 4) as u64;
            if try_reserve_vram(need) {
                prefill_batch_cap = cand;
                break;
            }
        }
        if prefill_batch_cap == 0 {
            return Err("insufficient VRAM budget for StandardGpuRuntime scratch".into());
        }

        let alloc_f32 = |n: usize| -> Result<CudaDeviceBuffer, String> {
            CudaDeviceBuffer::alloc(Arc::clone(&ctx), n.max(1) * 4)
                .map_err(|e| format!("StandardGpuRuntime alloc: {e}"))
        };
        let d_page_table = CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_pages * 4)
            .map_err(|e| format!("alloc page_table: {e}"))?;
        let identity_pages: Vec<u32> = (0..max_pages as u32).collect();
        let page_bytes: Vec<u8> = identity_pages
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect();
        d_page_table
            .copy_from_host_sync(&page_bytes)
            .map_err(|e| format!("upload page_table: {e}"))?;

        let cap = prefill_batch_cap;
        let moe_resident_scratch = if max_n_experts > 0 && max_moe_ed > 0 {
            let need_moe_sc = ((cap * max_n_experts
                + MOE_RESIDENT_MAX_HITS * 3
                + MOE_RESIDENT_MAX_HITS * MOE_RESIDENT_MAX_BATCH
                + 4
                + MOE_RESIDENT_MAX_HITS * MOE_RESIDENT_MAX_BATCH * max_moe_ed
                + cap * d_emb)
                * 4) as u64;
            if try_reserve_vram(need_moe_sc) {
                match (
                    alloc_f32(cap * max_n_experts),
                    alloc_f32(MOE_RESIDENT_MAX_HITS),
                    alloc_f32(MOE_RESIDENT_MAX_HITS),
                    alloc_f32(MOE_RESIDENT_MAX_HITS),
                    alloc_f32(MOE_RESIDENT_MAX_HITS * MOE_RESIDENT_MAX_BATCH),
                    alloc_f32(4),
                    alloc_f32(MOE_RESIDENT_MAX_HITS * MOE_RESIDENT_MAX_BATCH * max_moe_ed),
                    alloc_f32(cap * d_emb),
                ) {
                    (
                        Ok(d_router_logits),
                        Ok(d_hit_expert_ids),
                        Ok(d_hit_slot_ids),
                        Ok(d_hit_token_masks),
                        Ok(d_hit_weights),
                        Ok(d_hit_count),
                        Ok(d_moe_mid),
                        Ok(d_shexp_out),
                    ) => Some(GpuMoeResidentScratch {
                        d_router_logits,
                        d_hit_expert_ids,
                        d_hit_slot_ids,
                        d_hit_token_masks,
                        d_hit_weights,
                        d_hit_count,
                        d_moe_mid,
                        d_shexp_out,
                    }),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut scratch = GpuStdScratch {
            d_hidden: alloc_f32(cap * d_emb)?,
            d_residual: alloc_f32(cap * d_emb)?,
            d_normed: alloc_f32(cap * d_emb)?,
            d_proj_out: alloc_f32(cap * d_emb)?,
            d_q: alloc_f32(cap * max_q)?,
            d_k: alloc_f32(cap * max_kv)?,
            d_v: alloc_f32(cap * max_kv)?,
            d_attn_ctx: alloc_f32(cap * max_q)?,
            d_attn_gate: alloc_f32(cap * max_q)?,
            d_ffn_gate: alloc_f32(cap * max_ffn)?,
            d_ffn_up: alloc_f32(cap * max_ffn)?,
            d_ffn_fused_gu: if has_dense_fused {
                Some(alloc_f32(cap * 2 * max_ffn)?)
            } else {
                None
            },
            moe_resident: moe_resident_scratch,
            d_split_o: alloc_f32(split_o_elems)?,
            d_split_lse: alloc_f32(split_lse_elems)?,
            d_page_table,
            d_positions: alloc_f32(cap.max(4))?,
            d_logits: None,
        };

        let upload_1d = |id: TensorId,
                         reserve: &mut dyn FnMut(u64) -> bool|
         -> Result<Option<CudaDeviceBuffer>, String> {
            let vals = source.load_1d_f32(id)?;
            let nbytes = (vals.len() * 4) as u64;
            if !reserve(nbytes) {
                return Ok(None);
            }
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&ctx), vals.len().max(1) * 4)
                .map_err(|e| format!("alloc 1d: {e}"))?;
            let bytes = unsafe {
                std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4)
            };
            buf.copy_from_host_sync(bytes)
                .map_err(|e| format!("upload 1d: {e}"))?;
            Ok(Some(buf))
        };

        let upload_2d = |id: TensorId,
                         reserve: &mut dyn FnMut(u64) -> bool|
         -> Result<Option<GpuMatrix2d>, String> {
            let (bytes, rows, cols, quant, layout) = source.load_2d_bytes(id)?;
            let nbytes = bytes.len() as u64;
            if !reserve(nbytes) {
                return Ok(None);
            }
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes.len().max(4))
                .map_err(|e| format!("alloc 2d: {e}"))?;
            buf.copy_from_host_sync(&bytes)
                .map_err(|e| format!("upload 2d: {e}"))?;
            source.evict_host_2d(id);
            let oflo_q = OfloQuantFormat::from(quant);
            let oflo_l = to_oflo_layout(layout);
            Ok(Some(GpuMatrix2d {
                buf,
                rows: rows as u32,
                cols: cols as u32,
                quant: oflo_q,
                layout: oflo_l,
                use_iq_gemv: is_iq_lut_quant(quant)
                    && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
            }))
        };

        // Preload output_norm + lm_head on GPU FIRST (when this worker owns the final layer)
        let owns_final_layer = active_layers
            .as_ref()
            .is_none_or(|r| r.end >= contract.n_layer);
        let mut output_norm = None;
        let mut output_norm_bias = None;
        let mut lm_head = None;
        if owns_final_layer {
            let logits_bytes = (contract.vocab_size * 4) as u64;
            if try_reserve_vram(logits_bytes) {
                if let (Some(on), Some(lm)) = (
                    upload_1d(contract.output_norm, &mut try_reserve_vram)?,
                    upload_2d(contract.lm_head, &mut try_reserve_vram)?,
                ) {
                    output_norm_bias = match contract.output_norm_kind {
                        NormKind::LayerNorm { bias: Some(bid), .. } => {
                            upload_1d(bid, &mut try_reserve_vram)?
                        }
                        _ => None,
                    };
                    scratch.d_logits = Some(alloc_f32(contract.vocab_size)?);
                    output_norm = Some(on);
                    lm_head = Some(lm);
                }
            }
        }

        // Preload as many full GQA+(Dense|MoE) layers as fit cleanly inside WddmVramBudget
        let mut layers = Vec::with_capacity(contract.n_layer);
        let mut gpu_layer_count = 0usize;
        let mut gpu_moe_layer_count = 0usize;
        let mut gpu_moe_resident_layer_count = 0usize;
        let mut budget_full = false;
        let mut resident_slab_stage: Vec<u8> = Vec::new();
        let can_try_moe_resident_global = scratch.moe_resident.is_some();
        for (il, layer) in contract.layers.iter().enumerate() {
            if let Some(ref range) = active_layers {
                if !range.contains(&il) {
                    layers.push(None);
                    continue;
                }
            }
            if budget_full {
                layers.push(None);
                continue;
            }
            let can_gpu = match (&layer.mixer, &layer.ffn) {
                (ValidatedMixer::Gqa(g), ValidatedFfn::Dense { .. })
                | (ValidatedMixer::Gqa(g), ValidatedFfn::Moe { .. }) => {
                    g.key_head_dim == g.value_head_dim
                        && g.key_head_dim <= 256
                        && !g.gated_q_interleaved
                        && g.chunk_size.is_none()
                }
                _ => false,
            };
            if !can_gpu {
                layers.push(None);
                continue;
            }
            let ValidatedMixer::Gqa(g) = &layer.mixer else {
                unreachable!()
            };

            // Atomic per-layer VRAM reservation when weight sizes are known upfront:
            // prevents leaking ~150-250 MiB of budget or evicting host tensors on a partial overflow layer!
            let kv_bytes_each = max_pages * PAGE_TOKENS * g.n_kv_head * g.key_head_dim * 2;
            let est_2d = (|| -> Option<u64> {
                let mut sum = source.matrix_2d_byte_len(g.q)?
                    + source.matrix_2d_byte_len(g.k)?
                    + source.matrix_2d_byte_len(g.v)?
                    + source.matrix_2d_byte_len(g.wo)?;
                match &layer.ffn {
                    ValidatedFfn::Dense {
                        binding:
                            DenseFfnBinding::Split {
                                gate: fg_id,
                                up: fu_id,
                                down: fd_id,
                                ..
                            },
                        ..
                    } => {
                        sum += source.matrix_2d_byte_len(*fg_id)?
                            + source.matrix_2d_byte_len(*fu_id)?
                            + source.matrix_2d_byte_len(*fd_id)?;
                    }
                    ValidatedFfn::Dense {
                        binding: DenseFfnBinding::FusedGateUp { gate_up, down, .. },
                        ..
                    } => {
                        sum += source.matrix_2d_byte_len(*gate_up)?
                            + source.matrix_2d_byte_len(*down)?;
                    }
                    ValidatedFfn::Moe { .. } => {
                        // MoE experts are managed by shared `GpuMoeExpertPool` after attention preload
                    }
                }
                if let Some(gate_id) = g.separate_attn_gate {
                    sum += source.matrix_2d_byte_len(gate_id)?;
                }
                Some(sum)
            })();
            let pre_reserved = if let Some(m2d) = est_2d {
                let norm_est = ((8 * d_emb + max_q + 2 * max_kv) * 4) as u64;
                let total_layer_bytes = m2d + (kv_bytes_each * 2) as u64 + norm_est;
                if !try_reserve_vram(total_layer_bytes) {
                    budget_full = true;
                    layers.push(None);
                    continue;
                }
                true
            } else {
                if !try_reserve_vram((kv_bytes_each * 2) as u64) {
                    budget_full = true;
                    layers.push(None);
                    continue;
                }
                false
            };

            let mut reserve_layer_or_extra = |bytes: u64, force_extra: bool| -> bool {
                if pre_reserved && !force_extra {
                    true
                } else {
                    try_reserve_vram(bytes)
                }
            };

            let try_layer = (|| -> Result<Option<GpuGqaDenseLayer>, String> {
                let mut layer_reserve = |bytes: u64| -> bool { reserve_layer_or_extra(bytes, false) };
                let Some(attn_norm) = upload_1d(layer.attn_norm, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let attn_norm_bias = match layer.attn_norm_kind {
                    NormKind::LayerNorm { bias: Some(bid), .. } => upload_1d(bid, &mut layer_reserve)?,
                    _ => None,
                };
                let Some(q) = upload_2d(g.q, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let Some(k) = upload_2d(g.k, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let Some(v) = upload_2d(g.v, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let q_bias = match g.q_bias {
                    Some(id) => match upload_1d(id, &mut layer_reserve)? {
                        Some(b) => Some(b),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let k_bias = match g.k_bias {
                    Some(id) => match upload_1d(id, &mut layer_reserve)? {
                        Some(b) => Some(b),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let v_bias = match g.v_bias {
                    Some(id) => match upload_1d(id, &mut layer_reserve)? {
                        Some(b) => Some(b),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let (q_norm, k_norm, qk_norm_is_full_vec) = match g.qk_norm {
                    QkNormSpec::WeightedRms { q_norm, k_norm, .. } => {
                        let q_full_dim = g.n_head * g.key_head_dim;
                        let is_full = contract
                            .tensor(q_norm)
                            .dims
                            .first()
                            .copied()
                            .unwrap_or(0) as usize
                            == q_full_dim
                            && q_full_dim > g.key_head_dim;
                        let Some(qn) = upload_1d(q_norm, &mut layer_reserve)? else {
                            return Ok(None);
                        };
                        let Some(kn) = upload_1d(k_norm, &mut layer_reserve)? else {
                            return Ok(None);
                        };
                        (Some(qn), Some(kn), is_full)
                    }
                    _ => (None, None, false),
                };
                let separate_attn_gate = match g.separate_attn_gate {
                    Some(id) => match upload_2d(id, &mut layer_reserve)? {
                        Some(m) => Some(m),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let Some(wo) = upload_2d(g.wo, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let wo_bias = match g.wo_bias {
                    Some(id) => match upload_1d(id, &mut layer_reserve)? {
                        Some(b) => Some(b),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let (attn_post_norm, ffn_post_norm) = match layer.post_norm {
                    PostNormMode::Sandwich {
                        attn_post_norm,
                        ffn_post_norm,
                        ..
                    } => {
                        let Some(apn) = upload_1d(attn_post_norm, &mut layer_reserve)? else {
                            return Ok(None);
                        };
                        let Some(fpn) = upload_1d(ffn_post_norm, &mut layer_reserve)? else {
                            return Ok(None);
                        };
                        (Some(apn), Some(fpn))
                    }
                    PostNormMode::PreNormOnly => (None, None),
                };
                let Some(ffn_norm) = upload_1d(layer.ffn_norm, &mut layer_reserve)? else {
                    return Ok(None);
                };
                let ffn_norm_bias = match layer.ffn_norm_kind {
                    NormKind::LayerNorm { bias: Some(bid), .. } => upload_1d(bid, &mut layer_reserve)?,
                    _ => None,
                };
                drop(layer_reserve);
                let ffn = match &layer.ffn {
                    ValidatedFfn::Dense {
                        binding:
                            DenseFfnBinding::Split {
                                gate: fg_id,
                                up: fu_id,
                                down: fd_id,
                                ..
                            },
                        ..
                    } => {
                        let mut dense_reserve = |bytes: u64| -> bool { reserve_layer_or_extra(bytes, false) };
                        let Some(ffn_gate) = upload_2d(*fg_id, &mut dense_reserve)? else {
                            return Ok(None);
                        };
                        let Some(ffn_up) = upload_2d(*fu_id, &mut dense_reserve)? else {
                            return Ok(None);
                        };
                        let Some(ffn_down) = upload_2d(*fd_id, &mut dense_reserve)? else {
                            return Ok(None);
                        };
                        GpuLayerFfn::DenseSplit {
                            gate: ffn_gate,
                            up: ffn_up,
                            down: ffn_down,
                        }
                    }
                    ValidatedFfn::Dense {
                        binding:
                            DenseFfnBinding::FusedGateUp {
                                gate_up,
                                down,
                                ffn_dim,
                            },
                        ..
                    } => {
                        let mut dense_reserve = |bytes: u64| -> bool { reserve_layer_or_extra(bytes, false) };
                        let Some(gu) = upload_2d(*gate_up, &mut dense_reserve)? else {
                            return Ok(None);
                        };
                        let Some(dn) = upload_2d(*down, &mut dense_reserve)? else {
                            return Ok(None);
                        };
                        GpuLayerFfn::DenseFused {
                            gate_up: gu,
                            down: dn,
                            ffn_dim: *ffn_dim,
                        }
                    }
                    ValidatedFfn::Moe {
                        router_w,
                        router_bias,
                        router_cfg,
                        experts,
                        n_experts,
                        expert_dim,
                        swiglu_clamp_exp,
                        shared,
                        swiglu_clamp_shexp,
                    } => {
                        let gating_code = match router_cfg.gating_func {
                            MoeGatingFunc::Softmax => Some(1u32),
                            MoeGatingFunc::Sigmoid => Some(2u32),
                            MoeGatingFunc::SqrtSoftplus => Some(4u32),
                            _ => None,
                        };
                        let eligible_resident = can_try_moe_resident_global
                            && layer.ffn_activation == FfnActivationKind::SwiGlu
                            && *swiglu_clamp_exp == 0.0
                            && *n_experts > 0
                            && *n_experts <= 512
                            && router_cfg.top_k > 0
                            && router_cfg.top_k <= 16
                            && gating_code.is_some()
                            && shared.as_ref().is_none_or(|s| s.gate_inp_sigmoid.is_none());

                        let mut resident_opt: Option<GpuMoeResidentLayer> = None;
                        if eligible_resident {
                            let load_exp = |eid: usize| -> Result<(LoadedMatrix2d, LoadedMatrix2d, LoadedMatrix2d), String> {
                                match experts {
                                    ExpertStorageBinding::Packed3D {
                                        gate_exps,
                                        up_exps,
                                        down_exps,
                                    } => Ok((
                                        source.load_moe_packed_slice(*gate_exps, eid, *expert_dim)?,
                                        source.load_moe_packed_slice(*up_exps, eid, *expert_dim)?,
                                        source.load_moe_packed_slice(*down_exps, eid, d_emb)?,
                                    )),
                                    ExpertStorageBinding::UnfusedPerExpert {
                                        gate_exps,
                                        up_exps,
                                        down_exps,
                                    } => Ok((
                                        source.load_2d_bytes(gate_exps[eid])?,
                                        source.load_2d_bytes(up_exps[eid])?,
                                        source.load_2d_bytes(down_exps[eid])?,
                                    )),
                                }
                            };
                            if let Ok(((g0, _, _, gq, gl), (u0, _, _, uq, ul), (d0, _, _, dq, dl))) =
                                load_exp(0)
                            {
                                if gq == uq && gl == ul && ul == dl {
                                    let up_offset = align_up_256(g0.len());
                                    let down_offset = align_up_256(up_offset + u0.len());
                                    let slot_stride = align_up_256(down_offset + d0.len());
                                    let slab_total = (*n_experts) * slot_stride;
                                    let router_est =
                                        source.matrix_2d_byte_len(*router_w).unwrap_or((*n_experts * d_emb * 4) as u64);
                                    let cache_dir_bytes = (*n_experts * 4) as u64;
                                    let extra_need = (slab_total as u64) + router_est + cache_dir_bytes;
                                    if reserve_layer_or_extra(extra_need, true) {
                                        let mut extra_reserve = |bytes: u64| -> bool {
                                            reserve_layer_or_extra(bytes, true)
                                        };
                                        if let (Ok(expert_slab_buf), Ok(cache_dir), Some(rw)) = (
                                            CudaDeviceBuffer::alloc(Arc::clone(&ctx), slab_total.max(4)),
                                            CudaDeviceBuffer::alloc(Arc::clone(&ctx), (*n_experts * 4).max(4)),
                                            upload_2d(*router_w, &mut |_| true)?,
                                        ) {
                                            let rb = match router_bias {
                                                Some(bid) => upload_1d(*bid, &mut extra_reserve)?,
                                                None => None,
                                            };
                                            let sh_gpu = match shared {
                                                Some(sh) => {
                                                    if let (Some(sg), Some(su), Some(sd)) = (
                                                        upload_2d(sh.gate, &mut extra_reserve)?,
                                                        upload_2d(sh.up, &mut extra_reserve)?,
                                                        upload_2d(sh.down, &mut extra_reserve)?,
                                                    ) {
                                                        Some(GpuMoeSharedExpert {
                                                            gate: sg,
                                                            up: su,
                                                            down: sd,
                                                            shared_dim: sh.shared_dim,
                                                            swiglu_clamp: *swiglu_clamp_shexp,
                                                        })
                                                    } else {
                                                        None
                                                    }
                                                }
                                                None => None,
                                            };
                                            if shared.is_none() || sh_gpu.is_some() {
                                                let dir_bytes: Vec<u8> = (0..*n_experts as u32)
                                                    .flat_map(|e| e.to_le_bytes())
                                                    .collect();
                                                let mut ok_upload =
                                                    cache_dir.copy_from_host_sync(&dir_bytes).is_ok();
                                                if ok_upload {
                                                    resident_slab_stage.resize(slot_stride, 0);
                                                    for eid in 0..*n_experts {
                                                        let triple = if eid == 0 {
                                                            Ok((g0.clone(), u0.clone(), d0.clone()))
                                                        } else {
                                                            load_exp(eid).map(|(a, b, c)| (a.0, b.0, c.0))
                                                        };
                                                        let Ok((gb, ub, db)) = triple else {
                                                            ok_upload = false;
                                                            break;
                                                        };
                                                        if gb.len() > up_offset
                                                            || up_offset + ub.len() > down_offset
                                                            || down_offset + db.len() > slot_stride
                                                        {
                                                            ok_upload = false;
                                                            break;
                                                        }
                                                        resident_slab_stage[..gb.len()]
                                                            .copy_from_slice(&gb);
                                                        resident_slab_stage
                                                            [up_offset..up_offset + ub.len()]
                                                            .copy_from_slice(&ub);
                                                        resident_slab_stage
                                                            [down_offset..down_offset + db.len()]
                                                            .copy_from_slice(&db);
                                                        let dst_ptr = expert_slab_buf
                                                            .dev_ptr()
                                                            .offset((eid * slot_stride) as u64);
                                                        if memcpy_h2d_sync(
                                                            &ctx,
                                                            dst_ptr,
                                                            &resident_slab_stage[..slot_stride],
                                                        )
                                                        .is_err()
                                                        {
                                                            ok_upload = false;
                                                            break;
                                                        }
                                                        match experts {
                                                            ExpertStorageBinding::Packed3D {
                                                                gate_exps,
                                                                up_exps,
                                                                down_exps,
                                                            } => {
                                                                source.evict_host_moe_slice(*gate_exps, eid);
                                                                source.evict_host_moe_slice(*up_exps, eid);
                                                                source.evict_host_moe_slice(*down_exps, eid);
                                                            }
                                                            ExpertStorageBinding::UnfusedPerExpert {
                                                                gate_exps,
                                                                up_exps,
                                                                down_exps,
                                                            } => {
                                                                source.evict_host_2d(gate_exps[eid]);
                                                                source.evict_host_2d(up_exps[eid]);
                                                                source.evict_host_2d(down_exps[eid]);
                                                            }
                                                        }
                                                    }
                                                }
                                                if ok_upload {
                                                    resident_opt = Some(GpuMoeResidentLayer {
                                                        router_w: rw,
                                                        router_bias: rb,
                                                        cache_dir,
                                                        expert_slab_buf,
                                                        expert_slot_stride: slot_stride as u64,
                                                        up_offset: up_offset as u64,
                                                        down_offset: down_offset as u64,
                                                        n_experts: *n_experts as u32,
                                                        top_k: router_cfg.top_k as u32,
                                                        expert_dim: *expert_dim as u32,
                                                        gating_func_code: gating_code.unwrap(),
                                                        n_groups: router_cfg.n_groups as u32,
                                                        topk_groups: router_cfg.topk_groups as u32,
                                                        norm_topk_prob: u32::from(
                                                            router_cfg.norm_topk_prob,
                                                        ),
                                                        routed_scaling_factor: router_cfg
                                                            .routed_scaling_factor,
                                                        gate_up_quant: OfloQuantFormat::from(gq),
                                                        down_quant: OfloQuantFormat::from(dq),
                                                        weight_layout: to_oflo_layout(gl),
                                                        shared: sh_gpu,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        match resident_opt {
                            Some(res) => GpuLayerFfn::MoeResident(Box::new(res)),
                            None => GpuLayerFfn::MoePool,
                        }
                    }
                };
                let k_cache = CudaDeviceBuffer::alloc(Arc::clone(&ctx), kv_bytes_each)
                    .map_err(|e| format!("alloc k_cache: {e}"))?;
                let v_cache = CudaDeviceBuffer::alloc(Arc::clone(&ctx), kv_bytes_each)
                    .map_err(|e| format!("alloc v_cache: {e}"))?;
                Ok(Some(GpuGqaDenseLayer {
                    attn_norm,
                    attn_norm_bias,
                    q,
                    k,
                    v,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                    qk_norm_is_full_vec,
                    separate_attn_gate,
                    wo,
                    wo_bias,
                    attn_post_norm,
                    ffn_norm,
                    ffn_norm_bias,
                    ffn,
                    ffn_post_norm,
                    k_cache,
                    v_cache,
                    max_pages,
                }))
            })()?;

            match try_layer {
                Some(gpu_l) => {
                    match gpu_l.ffn {
                        GpuLayerFfn::MoePool => gpu_moe_layer_count += 1,
                        GpuLayerFfn::MoeResident(_) => gpu_moe_resident_layer_count += 1,
                        _ => {}
                    }
                    gpu_layer_count += 1;
                    layers.push(Some(gpu_l));
                }
                None => {
                    budget_full = true;
                    layers.push(None);
                }
            }
        }

        // Initialize shared 3-tier GDDR7 MoE expert slab pool ONLY when any MoE layer fell back
        // to `GpuLayerFfn::MoePool` or CPU overflow (fit-in-VRAM `MoeResident` layers already own
        // 100% of their contiguous expert slabs in GDDR7 with zero duplicate memory!).
        let needs_moe_pool = contract
            .layers
            .iter()
            .enumerate()
            .any(|(il, l)| {
                active_layers.as_ref().is_none_or(|r| r.contains(&il))
                    && matches!(l.ffn, ValidatedFfn::Moe { .. })
                    && !matches!(
                        layers[il].as_ref().map(|gl| &gl.ffn),
                        Some(GpuLayerFfn::MoeResident(_))
                    )
            });
        let moe_pool = if needs_moe_pool {
            let adapter = PreloadMoeAdapter(source);
            GpuMoeExpertPool::try_init_for_contract(
                Arc::clone(&ctx),
                contract,
                active_layers.clone(),
                0.25,
                &adapter,
                &mut try_reserve_vram,
            )
        } else {
            GpuMoeExpertPool::empty()
        };

        // Allocate 2-slot double-buffered async `DenseLayerStreamRing` when overflow dense layers
        // exist and fit cleanly inside remaining WddmVramBudget (`0.0 MiB` WDDM spill!).
        let mut stream_staging: Option<DenseLayerStreamRing> = None;
        if gpu_layer_count < contract.n_layer {
            let mut max_overflow_2d = 0u64;
            let mut max_overflow_kv = 0usize;
            for (il, layer) in contract.layers.iter().enumerate() {
                if let Some(ref range) = active_layers {
                    if !range.contains(&il) {
                        continue;
                    }
                }
                if layers[il].is_some() {
                    continue;
                }
                if let (
                    ValidatedMixer::Gqa(g),
                    ValidatedFfn::Dense {
                        binding:
                            DenseFfnBinding::Split {
                                gate: fg_id,
                                up: fu_id,
                                down: fd_id,
                                ..
                            },
                        ..
                    },
                ) = (&layer.mixer, &layer.ffn)
                {
                    if g.key_head_dim == g.value_head_dim
                        && g.key_head_dim <= 256
                        && !g.gated_q_interleaved
                        && g.chunk_size.is_none()
                    {
                        max_overflow_kv = max_overflow_kv.max(g.n_kv_head * g.key_head_dim);
                        for id in [g.q, g.k, g.v, g.wo, *fg_id, *fu_id, *fd_id] {
                            if let Some(sz) = source.matrix_2d_byte_len(id) {
                                max_overflow_2d = max_overflow_2d.max(sz);
                            }
                        }
                        if let Some(gate_id) = g.separate_attn_gate {
                            if let Some(sz) = source.matrix_2d_byte_len(gate_id) {
                                max_overflow_2d = max_overflow_2d.max(sz);
                            }
                        }
                    }
                }
            }
            if max_overflow_2d > 0 && max_overflow_kv > 0 {
                let kv_tmp_bytes = max_pages * PAGE_TOKENS * max_overflow_kv * 2;
                let aux_1d_bytes = ((2 * d_emb + 2 * max_hd + max_q + 2 * max_kv) * 4) as u64;
                let staging_bytes = max_overflow_2d + (kv_tmp_bytes as u64) * 2 + aux_1d_bytes;
                if try_reserve_vram(staging_bytes) {
                    if let (
                        Ok(d_weight),
                        Ok(d_tmp_k_cache),
                        Ok(d_tmp_v_cache),
                        Ok(d_norm_tmp),
                        Ok(d_q_norm_tmp),
                        Ok(d_k_norm_tmp),
                        Ok(d_q_bias_tmp),
                        Ok(d_k_bias_tmp),
                        Ok(d_v_bias_tmp),
                        Ok(d_wo_bias_tmp),
                    ) = (
                        CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_overflow_2d as usize),
                        CudaDeviceBuffer::alloc(Arc::clone(&ctx), kv_tmp_bytes.max(4)),
                        CudaDeviceBuffer::alloc(Arc::clone(&ctx), kv_tmp_bytes.max(4)),
                        alloc_f32(d_emb),
                        alloc_f32(max_hd),
                        alloc_f32(max_hd),
                        alloc_f32(max_q),
                        alloc_f32(max_kv),
                        alloc_f32(max_kv),
                        alloc_f32(d_emb),
                    ) {
                        // Optional ping-pong second buffer + dedicated non-blocking DMA stream &
                        // GPU events for 2-slot double-buffered async `DenseLayerStreamRing`!
                        let d_weight_b = if try_reserve_vram(max_overflow_2d) {
                            CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_overflow_2d as usize).ok()
                        } else {
                            None
                        };
                        let dma_stream = CudaStream::new(Arc::clone(&ctx)).ok();
                        let h2d_done = [
                            CudaEvent::new(Arc::clone(&ctx), false).ok(),
                            CudaEvent::new(Arc::clone(&ctx), false).ok(),
                        ];
                        let compute_done = [
                            CudaEvent::new(Arc::clone(&ctx), false).ok(),
                            CudaEvent::new(Arc::clone(&ctx), false).ok(),
                        ];
                        stream_staging = Some(DenseLayerStreamRing {
                            d_weight,
                            d_weight_b,
                            dma_stream,
                            h2d_done,
                            compute_done,
                            in_flight_host: [None, None],
                            next_slot: 0,
                            d_tmp_k_cache,
                            d_tmp_v_cache,
                            d_norm_tmp,
                            d_q_norm_tmp,
                            d_k_norm_tmp,
                            d_q_bias_tmp,
                            d_k_bias_tmp,
                            d_v_bias_tmp,
                            d_wo_bias_tmp,
                            max_pages,
                            host_1d_tmp: vec![0.0_f32; d_emb.max(max_q).max(max_kv).max(max_hd)],
                            host_kv_f32_tmp: Vec::new(),
                        });
                    }
                }
            }
        }

        let graph_stream = CudaStream::new(Arc::clone(&ctx)).ok();
        let graph_plan_id = ((contract.n_layer as u64) << 32)
            ^ ((contract.d_emb as u64) << 16)
            ^ (contract.vocab_size as u64)
            ^ ((gpu_layer_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        eprintln!(
            "[oflo-engine] StandardGpuRuntime: {gpu_layer_count}/{} layers (moe_resident_layers={gpu_moe_resident_layer_count}, moe_pool_layers={gpu_moe_layer_count}, moe_pool_slots={}) + lm_head={} resident in GDDR7 VRAM (max_seq_len={max_seq_len}, prefill_cap={prefill_batch_cap}, stream_ring={}, double_buf={}, graph_stream={})",
            contract.n_layer,
            moe_pool.capacity(),
            lm_head.is_some(),
            stream_staging.is_some(),
            stream_staging.as_ref().is_some_and(|s| s.has_double_buffer()),
            graph_stream.is_some(),
        );

        let cpu_scratch = CpuTypedScratch::new(contract, max_seq_len);
        Ok(Self {
            ctx,
            layers,
            active_layers,
            output_norm,
            output_norm_bias,
            lm_head,
            moe_pool,
            gpu_moe_layer_count,
            gpu_moe_resident_layer_count,
            scratch,
            prefill_batch_cap,
            stream_staging,
            graph_cache: CudaGraphBucketCache::new(),
            graph_stream,
            graph_plan_id,
            graph_captures: AtomicU64::new(0),
            graph_replays: AtomicU64::new(0),
            total_decode_host_syncs: AtomicU64::new(0),
            total_decode_tokens: AtomicU64::new(0),
            last_decode_host_syncs: AtomicU64::new(0),
            host_hidden_batch: Vec::new(),
            host_pos_batch: Vec::new(),
            max_seq_len,
            gpu_layer_count,
            cpu_states: HashMap::new(),
            cpu_scratch,
        })
    }

    /// Reclaims dynamic MoE cache VRAM (and idle CPU KV state when idle) back to CUDA/Windows
    /// under external VRAM pressure or when the engine is idle.
    pub fn reclaim_vram_bytes(&mut self, target_release_bytes: u64, idle_mode: bool) -> u64 {
        if idle_mode {
            self.cpu_states.clear();
        }
        let min_keep = if idle_mode { 32 } else { 64 };
        self.moe_pool.shrink_vram_bytes(target_release_bytes, min_keep)
    }

    pub fn gpu_layer_count(&self) -> usize {
        self.gpu_layer_count
    }

    pub fn gpu_moe_layer_count(&self) -> usize {
        self.gpu_moe_layer_count
    }

    pub fn moe_pool_capacity(&self) -> usize {
        self.moe_pool.capacity()
    }

    /// Mean host synchronizations per decode token (`<= 2` on fit-in-VRAM CUDA Graph trunks).
    #[inline]
    pub fn host_syncs_per_decode_token(&self) -> f64 {
        let toks = self.total_decode_tokens.load(Ordering::Relaxed);
        if toks == 0 {
            0.0
        } else {
            (self.total_decode_host_syncs.load(Ordering::Relaxed) as f64) / (toks as f64)
        }
    }

    #[inline]
    pub fn last_decode_host_syncs(&self) -> u64 {
        self.last_decode_host_syncs.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn graph_replays(&self) -> u64 {
        self.graph_replays.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn graph_captures(&self) -> u64 {
        self.graph_captures.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn has_double_buffered_stream_ring(&self) -> bool {
        self.stream_staging
            .as_ref()
            .is_some_and(|s| s.has_double_buffer())
    }

    #[inline]
    fn can_replay_cuda_graph(
        &self,
        dispatcher: &KernelDispatcher,
        contract: &ValidatedModelContract,
        m: usize,
        need_lm_head: bool,
    ) -> bool {
        if !matches!(m, 1 | 2 | 4 | 8) || m > self.prefill_batch_cap {
            return false;
        }
        if self.graph_stream.is_none()
            || self.gpu_layer_count != contract.n_layer
            || self.gpu_moe_layer_count != 0
            || self.active_layers.is_some()
        {
            return false;
        }
        if need_lm_head
            && (self.output_norm.is_none()
                || self.lm_head.is_none()
                || self.scratch.d_logits.is_none())
        {
            return false;
        }
        if dispatcher
            .library()
            .table()
            .flash_attn_decode_splitkv_posdev
            .is_none()
        {
            return false;
        }
        // When any layer uses `MoeResident`, verify grouped MoE kernels + scratch are loaded.
        if self.gpu_moe_resident_layer_count > 0 {
            let tbl = dispatcher.library().table();
            if self.scratch.moe_resident.is_none()
                || tbl.moe_router_mailbox_v2.is_none()
                || tbl.moe_grouped_gate_up_swiglu.is_none()
                || tbl.moe_grouped_down_canonical.is_none()
            {
                return false;
            }
        }
        // Ensure zero runtime allocations inside capture (DenseFused requires pre-allocated scratch).
        let has_unbacked_fused = self.layers.iter().any(|opt| {
            matches!(
                opt,
                Some(GpuGqaDenseLayer {
                    ffn: GpuLayerFfn::DenseFused { .. },
                    ..
                })
            ) && self.scratch.d_ffn_fused_gu.is_none()
        });
        !has_unbacked_fused
    }

    pub fn rollback_seq(&mut self, contract: &ValidatedModelContract, seq_id: u32, new_kv_len: usize) {
        if let Some(st) = self.cpu_states.get_mut(&seq_id) {
            st.rollback(contract, new_kv_len);
        }
    }

    /// Executes one token forward pass at `pos`, using GPU kernels for all VRAM-resident layers
    /// and Zen 5 AVX-512 CPU (`runtime_cpu_typed`) for any VRAM-overflow tail layers, writing
    /// final vocabulary logits into `logits_out[..contract.vocab_size]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token<W: CpuTypedWeightReader>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        seq_id: u32,
        token_id: u32,
        pos: usize,
        compute_lm_head: bool,
        logits_out: &mut [f32],
        mut tap: Option<&mut dyn ParityTapSink>,
    ) -> Result<(), String> {
        self.forward_token_inner(
            dispatcher,
            stream,
            contract,
            weights,
            seq_id,
            token_id,
            pos,
            compute_lm_head,
            logits_out,
            &mut tap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_inner<W: CpuTypedWeightReader>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        seq_id: u32,
        token_id: u32,
        pos: usize,
        compute_lm_head: bool,
        logits_out: &mut [f32],
        tap: &mut Option<&mut dyn ParityTapSink>,
    ) -> Result<(), String> {
        let d_emb = contract.d_emb;
        if pos >= self.max_seq_len {
            return Err(format!(
                "StandardGpuRuntime pos={pos} >= max_seq_len={}",
                self.max_seq_len
            ));
        }

        // 1. Token embedding lookup on host + Gemma scale + Muse-Glimmer unweighted embd RMSNorm
        weights.gather_row_f32(
            contract.tok_embd,
            token_id as usize,
            &mut self.cpu_scratch.hidden[..d_emb],
        )?;
        if (contract.embd_scale - 1.0).abs() > 0.0 {
            for v in &mut self.cpu_scratch.hidden[..d_emb] {
                *v *= contract.embd_scale;
            }
        }
        if contract.embd_unweighted_rms_norm {
            let mut ssq = 0.0_f64;
            for &v in &self.cpu_scratch.hidden[..d_emb] {
                ssq += (v as f64) * (v as f64);
            }
            let inv =
                (1.0_f64 / ((ssq / (d_emb as f64)) + (contract.rms_eps as f64)).sqrt()) as f32;
            for v in &mut self.cpu_scratch.hidden[..d_emb] {
                *v *= inv;
            }
        }
        emit_parity_tap(
            tap,
            ParityStage::T1Embedding,
            None,
            "embd",
            pos,
            &self.cpu_scratch.hidden[..d_emb],
        );

        // Fit-in-VRAM CUDA Graph fast path (`m = 1` bucket): uploads embedding + pos asynchronously,
        // captures/replays all layers + optional LM head in ONE `cuGraphLaunch` via device-indirect
        // `oflo_flash_attn_decode_splitkv_posdev_sm120` -> 1 host sync per decode token!
        if tap.is_none() && self.can_replay_cuda_graph(dispatcher, contract, 1, compute_lm_head) {
            let gstream = self.graph_stream.as_ref().unwrap();
            let graw = gstream.raw();
            let pos_u32 = pos as u32;
            let h_bytes = unsafe {
                std::slice::from_raw_parts(
                    self.cpu_scratch.hidden.as_ptr() as *const u8,
                    d_emb * 4,
                )
            };
            memcpy_h2d_async(&self.ctx, self.scratch.d_positions.dev_ptr(), &pos_u32.to_le_bytes(), graw)?;
            memcpy_h2d_async(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes, graw)?;

            let plan_id = if compute_lm_head {
                self.graph_plan_id
            } else {
                self.graph_plan_id ^ 1
            };
            let key = GraphBucketKey { plan_id, batch_m: 1 };
            let was_cached = self.graph_cache.get(key).is_some();
            let graph = self
                .graph_cache
                .get_or_capture(key, gstream, || {
                    for il in 0..contract.n_layer {
                        let layer = &contract.layers[il];
                        let gpu_l = self.layers[il].as_ref().unwrap();
                        execute_gpu_gqa_dense_layer_graph(
                            &self.ctx,
                            dispatcher,
                            graw,
                            layer,
                            gpu_l,
                            &self.scratch,
                            d_emb,
                        )
                        .map_err(oflo_cuda::CudaError::InvalidArgument)?;
                    }
                    if compute_lm_head {
                        let out_norm = self.output_norm.as_ref().unwrap();
                        let lm_head = self.lm_head.as_ref().unwrap();
                        let d_logits = self.scratch.d_logits.as_ref().unwrap();
                        unsafe {
                            launch_norm_gpu(
                                dispatcher,
                                graw,
                                self.scratch.d_hidden.dev_ptr(),
                                out_norm.dev_ptr(),
                                self.output_norm_bias.as_ref().map(|b| b.dev_ptr()),
                                self.scratch.d_normed.dev_ptr(),
                                1,
                                d_emb as u32,
                                contract.output_norm_kind,
                            )
                            .map_err(oflo_cuda::CudaError::InvalidArgument)?;
                            launch_gemv(
                                dispatcher,
                                graw,
                                lm_head,
                                self.scratch.d_normed.dev_ptr(),
                                d_logits.dev_ptr(),
                            )
                            .map_err(oflo_cuda::CudaError::InvalidArgument)?;
                            if (contract.logit_scale - 1.0).abs() > 0.0
                                || contract.final_logit_softcap > 0.0
                            {
                                dispatcher.logit_scale_softcap_f32(
                                    graw,
                                    d_logits.dev_ptr(),
                                    d_logits.dev_ptr(),
                                    contract.vocab_size as u32,
                                    contract.logit_scale,
                                    contract.final_logit_softcap,
                                )?;
                            }
                        }
                    }
                    Ok(())
                })
                .map_err(|e| format!("StandardGpuRuntime CUDA Graph capture (m=1): {e}"))?;
            if !was_cached {
                self.graph_captures.fetch_add(1, Ordering::Relaxed);
            }
            graph
                .launch(gstream)
                .map_err(|e| format!("StandardGpuRuntime CUDA Graph launch (m=1): {e}"))?;
            self.graph_replays.fetch_add(1, Ordering::Relaxed);
            gstream
                .synchronize()
                .map_err(|e| format!("StandardGpuRuntime graph sync (m=1): {e}"))?;
            if compute_lm_head {
                let d_logits = self.scratch.d_logits.as_ref().unwrap();
                let l_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        logits_out.as_mut_ptr() as *mut u8,
                        contract.vocab_size * 4,
                    )
                };
                d_logits
                    .copy_to_host_sync(l_bytes)
                    .map_err(|e| format!("download graph logits: {e}"))?;
                self.last_decode_host_syncs.store(1, Ordering::Relaxed);
                self.total_decode_host_syncs.fetch_add(1, Ordering::Relaxed);
                self.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(());
        }

        let mut token_syncs = 0u64;
        let pos_u32 = pos as u32;
        memcpy_h2d_async(&self.ctx, self.scratch.d_positions.dev_ptr(), &pos_u32.to_le_bytes(), stream)?;

        let active_layers_clone = self.active_layers.clone();
        let cpu_state = self
            .cpu_states
            .entry(seq_id)
            .or_insert_with(|| {
                CpuTypedState::new_for_layer_range(contract, self.max_seq_len, active_layers_clone)
            });

        let mut on_gpu = false;
        for il in 0..contract.n_layer {
            let layer = &contract.layers[il];
            if let Some(ref gpu_l) = self.layers[il] {
                if !on_gpu {
                    let h_bytes = unsafe {
                        std::slice::from_raw_parts(
                            self.cpu_scratch.hidden.as_ptr() as *const u8,
                            d_emb * 4,
                        )
                    };
                    memcpy_h2d_async(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes, stream)?;
                    on_gpu = true;
                }
                match &gpu_l.ffn {
                    GpuLayerFfn::MoePool => {
                        execute_gpu_gqa_attn_only(
                            &self.ctx,
                            dispatcher,
                            stream,
                            layer,
                            gpu_l,
                            &self.scratch,
                            d_emb,
                            pos,
                        )?;
                        // Sync post-attention hidden to host and run MoE FFN via shared GDDR7 GpuMoeExpertPool
                        sync_stream(&self.ctx, stream)?;
                        token_syncs += 1;
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.cpu_scratch.hidden.as_mut_ptr() as *mut u8,
                                d_emb * 4,
                            )
                        };
                        self.scratch
                            .d_hidden
                            .copy_to_host_sync(h_bytes)
                            .map_err(|e| format!("download hidden for moe ffn: {e}"))?;
                        on_gpu = false;
                        self.cpu_scratch.residual[..d_emb]
                            .copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                        apply_norm_kind_f32(
                            &self.cpu_scratch.residual[..d_emb],
                            layer.ffn_norm,
                            layer.ffn_norm_kind,
                            weights,
                            &mut self.cpu_scratch.norm_w,
                            &mut self.cpu_scratch.bias_tmp,
                            &mut self.cpu_scratch.normed,
                        )?;
                        let loader = ReaderMoeAdapter(weights);
                        self.moe_pool.execute_moe_ffn_hybrid(
                            &self.ctx,
                            dispatcher,
                            stream,
                            layer,
                            weights,
                            &loader,
                            &mut self.cpu_scratch,
                            d_emb,
                            pos,
                            None,
                            tap,
                        )?;
                        apply_post_ffn_residual_cpu(layer, weights, &mut self.cpu_scratch, d_emb)?;
                    }
                    GpuLayerFfn::DenseSplit { .. }
                    | GpuLayerFfn::DenseFused { .. }
                    | GpuLayerFfn::MoeResident(_) => {
                        execute_gpu_gqa_dense_layer(
                            &self.ctx,
                            dispatcher,
                            stream,
                            layer,
                            gpu_l,
                            &self.scratch,
                            d_emb,
                            pos,
                        )?;
                    }
                }
            } else {
                if on_gpu {
                    sync_stream(&self.ctx, stream)?;
                    token_syncs += 1;
                    let h_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.cpu_scratch.hidden.as_mut_ptr() as *mut u8,
                            d_emb * 4,
                        )
                    };
                    self.scratch
                        .d_hidden
                        .copy_to_host_sync(h_bytes)
                        .map_err(|e| format!("download hidden: {e}"))?;
                    on_gpu = false;
                }
                forward_standard_layer(
                    layer,
                    weights,
                    &mut cpu_state.layers[il],
                    &mut self.cpu_scratch,
                    pos,
                    tap,
                )?;
            }
        }

        if !compute_lm_head {
            if on_gpu {
                sync_stream(&self.ctx, stream)?;
            }
            return Ok(());
        }

        // Final output norm + LM head + logit_scale + final_logit_softcap
        if let (Some(ref out_norm), Some(ref lm_head), Some(ref d_logits)) =
            (&self.output_norm, &self.lm_head, &self.scratch.d_logits)
        {
            if !on_gpu {
                let h_bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.cpu_scratch.hidden.as_ptr() as *const u8,
                        d_emb * 4,
                    )
                };
                memcpy_h2d_async(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes, stream)?;
            }
            unsafe {
                launch_norm_gpu(
                    dispatcher,
                    stream,
                    self.scratch.d_hidden.dev_ptr(),
                    out_norm.dev_ptr(),
                    self.output_norm_bias.as_ref().map(|b| b.dev_ptr()),
                    self.scratch.d_normed.dev_ptr(),
                    1,
                    d_emb as u32,
                    contract.output_norm_kind,
                )?;
                launch_gemv(
                    dispatcher,
                    stream,
                    lm_head,
                    self.scratch.d_normed.dev_ptr(),
                    d_logits.dev_ptr(),
                )?;
                if (contract.logit_scale - 1.0).abs() > 0.0 || contract.final_logit_softcap > 0.0 {
                    dispatcher
                        .logit_scale_softcap_f32(
                            stream,
                            d_logits.dev_ptr(),
                            d_logits.dev_ptr(),
                            contract.vocab_size as u32,
                            contract.logit_scale,
                            contract.final_logit_softcap,
                        )
                        .map_err(|e| format!("gpu logit softcap: {e}"))?;
                }
            }
            sync_stream(&self.ctx, stream)?;
            token_syncs += 1;
            let l_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    logits_out.as_mut_ptr() as *mut u8,
                    contract.vocab_size * 4,
                )
            };
            d_logits
                .copy_to_host_sync(l_bytes)
                .map_err(|e| format!("download logits: {e}"))?;
        } else {
            if on_gpu {
                sync_stream(&self.ctx, stream)?;
                token_syncs += 1;
                let h_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.cpu_scratch.hidden.as_mut_ptr() as *mut u8,
                        d_emb * 4,
                    )
                };
                self.scratch
                    .d_hidden
                    .copy_to_host_sync(h_bytes)
                    .map_err(|e| format!("download hidden: {e}"))?;
            }
            weights.read_1d_f32(contract.output_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
            crate::arch::rms_norm_offset_f32(
                &self.cpu_scratch.hidden[..d_emb],
                &self.cpu_scratch.norm_w[..d_emb],
                contract.output_norm_spec.eps,
                contract.output_norm_spec.weight_offset,
                &mut self.cpu_scratch.normed[..d_emb],
            );
            let logits = &mut logits_out[..contract.vocab_size];
            weights.matvec_2d(contract.lm_head, &self.cpu_scratch.normed[..d_emb], logits)?;
            crate::arch::logit_scale_softcap_f32(
                logits,
                contract.logit_scale,
                contract.final_logit_softcap,
            );
        }

        self.last_decode_host_syncs
            .store(token_syncs, Ordering::Relaxed);
        self.total_decode_host_syncs
            .fetch_add(token_syncs, Ordering::Relaxed);
        self.total_decode_tokens.fetch_add(1, Ordering::Relaxed);

        emit_parity_tap(
            tap,
            ParityStage::T6Logits,
            None,
            "result_output",
            pos,
            &logits_out[..contract.vocab_size],
        );
        Ok(())
    }

    /// Batched multi-token prefill + single-token decode entry point (`0-ULP` FP32 mode available
    /// via `OFLO_STD_GPU_PREFILL_FP32=1`; default uses Blackwell `gemm_bf16_mma` for `M >= 64` +
    /// `flash_attn_prefill` + single-buffer PCIe streaming for RAM-resident overflow layers).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens<W: CpuTypedWeightReader>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        seq_id: u32,
        start_pos: usize,
        tokens: &[u32],
        compute_lm_head: bool,
        return_all_logits: bool,
        logits_dst: &mut [f32],
        mut tap: Option<&mut dyn ParityTapSink>,
    ) -> Result<(), String> {
        let vocab = contract.vocab_size;
        if tokens.is_empty() {
            return Ok(());
        }
        // Single-token decode, tiny scratch budget, or active parity tap -> exact M=1 path.
        if tokens.len() == 1 || self.prefill_batch_cap <= 1 || tap.is_some() {
            let mut scratch_row = if !compute_lm_head || !return_all_logits {
                vec![0.0_f32; vocab]
            } else {
                Vec::new()
            };
            for (ti, &tok) in tokens.iter().enumerate() {
                let pos = start_pos + ti;
                let need_logits =
                    compute_lm_head && (return_all_logits || ti + 1 == tokens.len());
                let dst: &mut [f32] = if return_all_logits && compute_lm_head {
                    &mut logits_dst[ti * vocab..(ti + 1) * vocab]
                } else if compute_lm_head && ti + 1 == tokens.len() {
                    &mut logits_dst[..vocab]
                } else {
                    &mut scratch_row[..vocab]
                };
                self.forward_token_inner(
                    dispatcher,
                    stream,
                    contract,
                    weights,
                    seq_id,
                    tok,
                    pos,
                    need_logits,
                    dst,
                    &mut tap,
                )?;
            }
            return Ok(());
        }

        let d_emb = contract.d_emb;
        if start_pos + tokens.len() > self.max_seq_len {
            return Err(format!(
                "StandardGpuRuntime pos={} >= max_seq_len={}",
                start_pos + tokens.len() - 1,
                self.max_seq_len
            ));
        }

        let force_fp32 = force_fp32_prefill();
        let active_layers_clone = self.active_layers.clone();
        self.cpu_states.entry(seq_id).or_insert_with(|| {
            CpuTypedState::new_for_layer_range(contract, self.max_seq_len, active_layers_clone)
        });

        let mut offset = 0usize;
        while offset < tokens.len() {
            let m = (tokens.len() - offset).min(self.prefill_batch_cap);
            let chunk_pos = start_pos + offset;
            let chunk_toks = &tokens[offset..offset + m];
            let is_last_chunk = offset + m == tokens.len();

            // 1. Host embeddings + Gemma scale + Muse-Glimmer unweighted RMSNorm for [m, d_emb]
            self.host_hidden_batch.resize(m * d_emb, 0.0);
            self.host_pos_batch.clear();
            self.host_pos_batch.reserve(m);
            for (t, &tok) in chunk_toks.iter().enumerate() {
                self.host_pos_batch.push((chunk_pos + t) as u32);
                let row = &mut self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                weights.gather_row_f32(contract.tok_embd, tok as usize, row)?;
                if (contract.embd_scale - 1.0).abs() > 0.0 {
                    for v in row.iter_mut() {
                        *v *= contract.embd_scale;
                    }
                }
                if contract.embd_unweighted_rms_norm {
                    let mut ssq = 0.0_f64;
                    for &v in row.iter() {
                        ssq += (v as f64) * (v as f64);
                    }
                    let inv = (1.0_f64
                        / ((ssq / (d_emb as f64)) + (contract.rms_eps as f64)).sqrt())
                        as f32;
                    for v in row.iter_mut() {
                        *v *= inv;
                    }
                }
            }

            let pos_bytes = unsafe {
                std::slice::from_raw_parts(self.host_pos_batch.as_ptr() as *const u8, m * 4)
            };

            // Fit-in-VRAM CUDA Graph replay for speculative decode buckets `m in {2, 4, 8}`!
            if matches!(m, 2 | 4 | 8)
                && self.can_replay_cuda_graph(dispatcher, contract, m, false)
            {
                let gstream = self.graph_stream.as_ref().unwrap();
                let graw = gstream.raw();
                let h_bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.host_hidden_batch.as_ptr() as *const u8,
                        m * d_emb * 4,
                    )
                };
                memcpy_h2d_async(&self.ctx, self.scratch.d_positions.dev_ptr(), pos_bytes, graw)?;
                memcpy_h2d_async(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes, graw)?;

                let key = GraphBucketKey {
                    plan_id: self.graph_plan_id ^ 0x100,
                    batch_m: m as u32,
                };
                let was_cached = self.graph_cache.get(key).is_some();
                let graph = self
                    .graph_cache
                    .get_or_capture(key, gstream, || {
                        for il in 0..contract.n_layer {
                            let layer = &contract.layers[il];
                            let gpu_l = self.layers[il].as_ref().unwrap();
                            execute_gpu_gqa_dense_layer_batch_graph(
                                &self.ctx,
                                dispatcher,
                                graw,
                                layer,
                                gpu_l,
                                &self.scratch,
                                d_emb,
                                m,
                                force_fp32,
                            )
                            .map_err(oflo_cuda::CudaError::InvalidArgument)?;
                        }
                        Ok(())
                    })
                    .map_err(|e| format!("StandardGpuRuntime CUDA Graph capture (m={m}): {e}"))?;
                if !was_cached {
                    self.graph_captures.fetch_add(1, Ordering::Relaxed);
                }
                graph
                    .launch(gstream)
                    .map_err(|e| format!("StandardGpuRuntime CUDA Graph launch (m={m}): {e}"))?;
                self.graph_replays.fetch_add(1, Ordering::Relaxed);

                let need_chunk_logits = compute_lm_head && (return_all_logits || is_last_chunk);
                if !need_chunk_logits {
                    gstream
                        .synchronize()
                        .map_err(|e| format!("graph bucket sync (m={m}): {e}"))?;
                    offset += m;
                    continue;
                }
                let first_logit_t = if return_all_logits { 0 } else { m - 1 };
                if let (Some(ref out_norm), Some(ref lm_head), Some(ref d_logits)) =
                    (&self.output_norm, &self.lm_head, &self.scratch.d_logits)
                {
                    for t in first_logit_t..m {
                        let h_ptr = self
                            .scratch
                            .d_hidden
                            .dev_ptr()
                            .offset((t * d_emb * 4) as u64);
                        unsafe {
                            launch_norm_gpu(
                                dispatcher,
                                graw,
                                h_ptr,
                                out_norm.dev_ptr(),
                                self.output_norm_bias.as_ref().map(|b| b.dev_ptr()),
                                self.scratch.d_normed.dev_ptr(),
                                1,
                                d_emb as u32,
                                contract.output_norm_kind,
                            )?;
                            launch_gemv(
                                dispatcher,
                                graw,
                                lm_head,
                                self.scratch.d_normed.dev_ptr(),
                                d_logits.dev_ptr(),
                            )?;
                            if (contract.logit_scale - 1.0).abs() > 0.0
                                || contract.final_logit_softcap > 0.0
                            {
                                dispatcher
                                    .logit_scale_softcap_f32(
                                        graw,
                                        d_logits.dev_ptr(),
                                        d_logits.dev_ptr(),
                                        vocab as u32,
                                        contract.logit_scale,
                                        contract.final_logit_softcap,
                                    )
                                    .map_err(|e| format!("gpu graph batch logit softcap: {e}"))?;
                            }
                        }
                        gstream
                            .synchronize()
                            .map_err(|e| format!("graph bucket logit sync: {e}"))?;
                        let dst_slice = if return_all_logits {
                            let gi = offset + t;
                            &mut logits_dst[gi * vocab..(gi + 1) * vocab]
                        } else {
                            &mut logits_dst[..vocab]
                        };
                        let l_bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                dst_slice.as_mut_ptr() as *mut u8,
                                vocab * 4,
                            )
                        };
                        d_logits
                            .copy_to_host_sync(l_bytes)
                            .map_err(|e| format!("download graph batch logits: {e}"))?;
                    }
                    offset += m;
                    continue;
                }
                gstream
                    .synchronize()
                    .map_err(|e| format!("graph bucket fallback sync: {e}"))?;
            }

            memcpy_h2d_async(&self.ctx, self.scratch.d_positions.dev_ptr(), pos_bytes, stream)?;
            let cpu_state = self.cpu_states.get_mut(&seq_id).unwrap();

            let mut on_gpu = false;
            for il in 0..contract.n_layer {
                let layer = &contract.layers[il];
                if let Some(ref gpu_l) = self.layers[il] {
                    if !on_gpu {
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts(
                                self.host_hidden_batch.as_ptr() as *const u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_h2d_async(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes, stream)?;
                        on_gpu = true;
                    }
                    match &gpu_l.ffn {
                        GpuLayerFfn::MoePool => {
                            execute_gpu_gqa_attn_only_batch(
                                &self.ctx,
                                dispatcher,
                                stream,
                                layer,
                                gpu_l,
                                &self.scratch,
                                d_emb,
                                chunk_pos,
                                m,
                                force_fp32,
                            )?;
                            sync_stream(&self.ctx, stream)?;
                            let h_bytes = unsafe {
                                std::slice::from_raw_parts_mut(
                                    self.host_hidden_batch.as_mut_ptr() as *mut u8,
                                    m * d_emb * 4,
                                )
                            };
                            memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                            on_gpu = false;
                            let loader = ReaderMoeAdapter(weights);
                            if m >= STREAM_PREFILL_MIN_BATCH {
                                // Long-context `m >= 16` MoE prefill: route through
                                // `oflo_moe_prefill_bucket_gpu` + `oflo_gemm_bf16_mma`!
                                let mut normed_batch = vec![0.0_f32; m * d_emb];
                                let mut ffn_acc_batch = vec![0.0_f32; m * d_emb];
                                for t in 0..m {
                                    let row = &self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                                    apply_norm_kind_f32(
                                        row,
                                        layer.ffn_norm,
                                        layer.ffn_norm_kind,
                                        weights,
                                        &mut self.cpu_scratch.norm_w,
                                        &mut self.cpu_scratch.bias_tmp,
                                        &mut self.cpu_scratch.normed,
                                    )?;
                                    normed_batch[t * d_emb..(t + 1) * d_emb]
                                        .copy_from_slice(&self.cpu_scratch.normed[..d_emb]);
                                }
                                self.moe_pool.execute_moe_ffn_prefill_batch(
                                    &self.ctx,
                                    dispatcher,
                                    stream,
                                    layer,
                                    weights,
                                    &loader,
                                    &mut self.cpu_scratch,
                                    &normed_batch,
                                    &mut ffn_acc_batch,
                                    d_emb,
                                    m,
                                    force_fp32,
                                    None,
                                )?;
                                for t in 0..m {
                                    let row = &mut self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                                    self.cpu_scratch.residual[..d_emb].copy_from_slice(row);
                                    self.cpu_scratch.ffn_acc[..d_emb]
                                        .copy_from_slice(&ffn_acc_batch[t * d_emb..(t + 1) * d_emb]);
                                    apply_post_ffn_residual_cpu(
                                        layer,
                                        weights,
                                        &mut self.cpu_scratch,
                                        d_emb,
                                    )?;
                                    row.copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                                }
                            } else {
                                for t in 0..m {
                                    let row = &mut self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                                    self.cpu_scratch.residual[..d_emb].copy_from_slice(row);
                                    apply_norm_kind_f32(
                                        &self.cpu_scratch.residual[..d_emb],
                                        layer.ffn_norm,
                                        layer.ffn_norm_kind,
                                        weights,
                                        &mut self.cpu_scratch.norm_w,
                                        &mut self.cpu_scratch.bias_tmp,
                                        &mut self.cpu_scratch.normed,
                                    )?;
                                    self.moe_pool.execute_moe_ffn_hybrid(
                                        &self.ctx,
                                        dispatcher,
                                        stream,
                                        layer,
                                        weights,
                                        &loader,
                                        &mut self.cpu_scratch,
                                        d_emb,
                                        chunk_pos + t,
                                        None,
                                        &mut None,
                                    )?;
                                    apply_post_ffn_residual_cpu(
                                        layer,
                                        weights,
                                        &mut self.cpu_scratch,
                                        d_emb,
                                    )?;
                                    row.copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                                }
                            }
                        }
                        GpuLayerFfn::DenseSplit { .. }
                        | GpuLayerFfn::DenseFused { .. }
                        | GpuLayerFfn::MoeResident(_) => {
                            execute_gpu_gqa_dense_layer_batch(
                                &self.ctx,
                                dispatcher,
                                stream,
                                layer,
                                gpu_l,
                                &self.scratch,
                                d_emb,
                                chunk_pos,
                                m,
                                force_fp32,
                            )?;
                        }
                    }
                } else if let (true, Some(staging)) = (
                    m >= STREAM_PREFILL_MIN_BATCH && is_gpu_compatible_gqa_dense(layer),
                    self.stream_staging.as_mut(),
                ) {
                    if !on_gpu {
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts(
                                self.host_hidden_batch.as_ptr() as *const u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_h2d_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                        on_gpu = true;
                    }
                    execute_streamed_gqa_dense_layer_batch(
                        &self.ctx,
                        dispatcher,
                        stream,
                        layer,
                        weights,
                        &mut cpu_state.layers[il],
                        staging,
                        &self.scratch,
                        d_emb,
                        chunk_pos,
                        m,
                        force_fp32,
                    )?;
                } else {
                    if on_gpu {
                        sync_stream(&self.ctx, stream)?;
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                self.host_hidden_batch.as_mut_ptr() as *mut u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                        on_gpu = false;
                    }
                    for t in 0..m {
                        let row = &mut self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                        self.cpu_scratch.hidden[..d_emb].copy_from_slice(row);
                        forward_standard_layer(
                            layer,
                            weights,
                            &mut cpu_state.layers[il],
                            &mut self.cpu_scratch,
                            chunk_pos + t,
                            &mut None,
                        )?;
                        row.copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                    }
                }
            }

            let need_chunk_logits = compute_lm_head && (return_all_logits || is_last_chunk);
            if !need_chunk_logits {
                if on_gpu {
                    sync_stream(&self.ctx, stream)?;
                }
                offset += m;
                continue;
            }

            let first_logit_t = if return_all_logits { 0 } else { m - 1 };
            if let (Some(ref out_norm), Some(ref lm_head), Some(ref d_logits)) =
                (&self.output_norm, &self.lm_head, &self.scratch.d_logits)
            {
                if !on_gpu {
                    let h_bytes = unsafe {
                        std::slice::from_raw_parts(
                            self.host_hidden_batch.as_ptr() as *const u8,
                            m * d_emb * 4,
                        )
                    };
                    memcpy_h2d_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                }
                for t in first_logit_t..m {
                    let h_ptr = self
                        .scratch
                        .d_hidden
                        .dev_ptr()
                        .offset((t * d_emb * 4) as u64);
                    unsafe {
                        dispatcher
                            .rmsnorm_f32(
                                stream,
                                h_ptr,
                                CudaDevicePtr::null(),
                                out_norm.dev_ptr(),
                                self.scratch.d_normed.dev_ptr(),
                                CudaDevicePtr::null(),
                                1,
                                d_emb as u32,
                                contract.output_norm_spec.eps,
                                contract.output_norm_spec.weight_offset,
                            )
                            .map_err(|e| format!("gpu batch output rmsnorm: {e}"))?;
                        launch_gemv(
                            dispatcher,
                            stream,
                            lm_head,
                            self.scratch.d_normed.dev_ptr(),
                            d_logits.dev_ptr(),
                        )?;
                        if (contract.logit_scale - 1.0).abs() > 0.0
                            || contract.final_logit_softcap > 0.0
                        {
                            dispatcher
                                .logit_scale_softcap_f32(
                                    stream,
                                    d_logits.dev_ptr(),
                                    d_logits.dev_ptr(),
                                    vocab as u32,
                                    contract.logit_scale,
                                    contract.final_logit_softcap,
                                )
                                .map_err(|e| format!("gpu batch logit softcap: {e}"))?;
                        }
                    }
                    sync_stream(&self.ctx, stream)?;
                    let dst_slice = if return_all_logits {
                        let gi = offset + t;
                        &mut logits_dst[gi * vocab..(gi + 1) * vocab]
                    } else {
                        &mut logits_dst[..vocab]
                    };
                    let l_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            dst_slice.as_mut_ptr() as *mut u8,
                            vocab * 4,
                        )
                    };
                    d_logits
                        .copy_to_host_sync(l_bytes)
                        .map_err(|e| format!("download batch logits: {e}"))?;
                }
            } else {
                if on_gpu {
                    sync_stream(&self.ctx, stream)?;
                    let h_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.host_hidden_batch.as_mut_ptr() as *mut u8,
                            m * d_emb * 4,
                        )
                    };
                    memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                }
                weights.read_1d_f32(contract.output_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
                for t in first_logit_t..m {
                    let row = &self.host_hidden_batch[t * d_emb..(t + 1) * d_emb];
                    crate::arch::rms_norm_offset_f32(
                        row,
                        &self.cpu_scratch.norm_w[..d_emb],
                        contract.output_norm_spec.eps,
                        contract.output_norm_spec.weight_offset,
                        &mut self.cpu_scratch.normed[..d_emb],
                    );
                    let dst_slice = if return_all_logits {
                        let gi = offset + t;
                        &mut logits_dst[gi * vocab..(gi + 1) * vocab]
                    } else {
                        &mut logits_dst[..vocab]
                    };
                    weights.matvec_2d(
                        contract.lm_head,
                        &self.cpu_scratch.normed[..d_emb],
                        dst_slice,
                    )?;
                    crate::arch::logit_scale_softcap_f32(
                        dst_slice,
                        contract.logit_scale,
                        contract.final_logit_softcap,
                    );
                }
            }

            offset += m;
        }
        Ok(())
    }

    /// Executes a contiguous slice of validated layers `layer_range` in-place on `hidden_io`
    /// (`[batch_tokens * d_emb]`) for unified stage dispatch (local, distributed `--rpc`, and
    /// `oflo-rpc` workers). Optionally computes final output norm + LM head into `logits_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_range<W: CpuTypedWeightReader>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        seq_id: u32,
        start_pos: usize,
        layer_range: Range<usize>,
        hidden_io: &mut [f32],
        batch_tokens: usize,
        compute_lm_head: bool,
        logits_out: Option<&mut Vec<f32>>,
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<(), String> {
        if batch_tokens == 0 {
            if let Some(out) = logits_out {
                out.clear();
            }
            return Ok(());
        }
        let d_emb = contract.d_emb;
        if hidden_io.len() < batch_tokens * d_emb {
            return Err(format!(
                "StandardGpuRuntime::forward_layer_range: hidden_io len {} < {}",
                hidden_io.len(),
                batch_tokens * d_emb
            ));
        }
        if start_pos + batch_tokens > self.max_seq_len {
            return Err(format!(
                "StandardGpuRuntime::forward_layer_range pos={} >= max_seq_len={}",
                start_pos + batch_tokens - 1,
                self.max_seq_len
            ));
        }
        let lo = layer_range.start.min(contract.n_layer);
        let hi = layer_range.end.min(contract.n_layer);
        let force_fp32 = force_fp32_prefill();
        let active_layers_clone = self.active_layers.clone();
        let cpu_state = self
            .cpu_states
            .entry(seq_id)
            .or_insert_with(|| {
                CpuTypedState::new_for_layer_range(contract, self.max_seq_len, active_layers_clone)
            });

        let mut last_single_kept_on_gpu = false;
        let mut offset = 0usize;
        while offset < batch_tokens {
            let m = (batch_tokens - offset).min(self.prefill_batch_cap.max(1));
            let chunk_pos = start_pos + offset;
            let chunk_slice = &mut hidden_io[offset * d_emb..(offset + m) * d_emb];

            self.host_pos_batch.clear();
            for t in 0..m {
                self.host_pos_batch.push((chunk_pos + t) as u32);
            }
            let pos_bytes = unsafe {
                std::slice::from_raw_parts(self.host_pos_batch.as_ptr() as *const u8, m * 4)
            };
            memcpy_h2d_sync(&self.ctx, self.scratch.d_positions.dev_ptr(), pos_bytes)?;

            let mut on_gpu = false;
            for il in lo..hi {
                let layer = &contract.layers[il];
                if let Some(ref gpu_l) = self.layers[il] {
                    if !on_gpu {
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts(
                                chunk_slice.as_ptr() as *const u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_h2d_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                        on_gpu = true;
                    }
                    match &gpu_l.ffn {
                        GpuLayerFfn::MoePool => {
                            if m == 1 {
                                execute_gpu_gqa_attn_only(
                                    &self.ctx,
                                    dispatcher,
                                    stream,
                                    layer,
                                    gpu_l,
                                    &self.scratch,
                                    d_emb,
                                    chunk_pos,
                                )?;
                            } else {
                                execute_gpu_gqa_attn_only_batch(
                                    &self.ctx,
                                    dispatcher,
                                    stream,
                                    layer,
                                    gpu_l,
                                    &self.scratch,
                                    d_emb,
                                    chunk_pos,
                                    m,
                                    force_fp32,
                                )?;
                            }
                            sync_stream(&self.ctx, stream)?;
                            let h_bytes = unsafe {
                                std::slice::from_raw_parts_mut(
                                    chunk_slice.as_mut_ptr() as *mut u8,
                                    m * d_emb * 4,
                                )
                            };
                            memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                            on_gpu = false;
                            let loader = ReaderMoeAdapter(weights);
                            if m >= STREAM_PREFILL_MIN_BATCH {
                                let mut normed_batch = vec![0.0_f32; m * d_emb];
                                let mut ffn_acc_batch = vec![0.0_f32; m * d_emb];
                                for t in 0..m {
                                    let row = &chunk_slice[t * d_emb..(t + 1) * d_emb];
                                    apply_norm_kind_f32(
                                        row,
                                        layer.ffn_norm,
                                        layer.ffn_norm_kind,
                                        weights,
                                        &mut self.cpu_scratch.norm_w,
                                        &mut self.cpu_scratch.bias_tmp,
                                        &mut self.cpu_scratch.normed,
                                    )?;
                                    normed_batch[t * d_emb..(t + 1) * d_emb]
                                        .copy_from_slice(&self.cpu_scratch.normed[..d_emb]);
                                }
                                self.moe_pool.execute_moe_ffn_prefill_batch(
                                    &self.ctx,
                                    dispatcher,
                                    stream,
                                    layer,
                                    weights,
                                    &loader,
                                    &mut self.cpu_scratch,
                                    &normed_batch,
                                    &mut ffn_acc_batch,
                                    d_emb,
                                    m,
                                    force_fp32,
                                    telemetry,
                                )?;
                                for t in 0..m {
                                    let row = &mut chunk_slice[t * d_emb..(t + 1) * d_emb];
                                    self.cpu_scratch.residual[..d_emb].copy_from_slice(row);
                                    self.cpu_scratch.ffn_acc[..d_emb]
                                        .copy_from_slice(&ffn_acc_batch[t * d_emb..(t + 1) * d_emb]);
                                    apply_post_ffn_residual_cpu(
                                        layer,
                                        weights,
                                        &mut self.cpu_scratch,
                                        d_emb,
                                    )?;
                                    row.copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                                }
                            } else {
                                for t in 0..m {
                                    let row = &mut chunk_slice[t * d_emb..(t + 1) * d_emb];
                                    self.cpu_scratch.residual[..d_emb].copy_from_slice(row);
                                    apply_norm_kind_f32(
                                        &self.cpu_scratch.residual[..d_emb],
                                        layer.ffn_norm,
                                        layer.ffn_norm_kind,
                                        weights,
                                        &mut self.cpu_scratch.norm_w,
                                        &mut self.cpu_scratch.bias_tmp,
                                        &mut self.cpu_scratch.normed,
                                    )?;
                                    self.moe_pool.execute_moe_ffn_hybrid(
                                        &self.ctx,
                                        dispatcher,
                                        stream,
                                        layer,
                                        weights,
                                        &loader,
                                        &mut self.cpu_scratch,
                                        d_emb,
                                        chunk_pos + t,
                                        telemetry,
                                        &mut None,
                                    )?;
                                    apply_post_ffn_residual_cpu(
                                        layer,
                                        weights,
                                        &mut self.cpu_scratch,
                                        d_emb,
                                    )?;
                                    row.copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                                }
                            }
                        }
                        GpuLayerFfn::DenseSplit { .. }
                        | GpuLayerFfn::DenseFused { .. }
                        | GpuLayerFfn::MoeResident(_) => {
                            if m == 1 {
                                execute_gpu_gqa_dense_layer(
                                    &self.ctx,
                                    dispatcher,
                                    stream,
                                    layer,
                                    gpu_l,
                                    &self.scratch,
                                    d_emb,
                                    chunk_pos,
                                )?;
                            } else {
                                execute_gpu_gqa_dense_layer_batch(
                                    &self.ctx,
                                    dispatcher,
                                    stream,
                                    layer,
                                    gpu_l,
                                    &self.scratch,
                                    d_emb,
                                    chunk_pos,
                                    m,
                                    force_fp32,
                                )?;
                            }
                        }
                    }
                } else if let (true, Some(staging)) = (
                    (m >= STREAM_PREFILL_MIN_BATCH || m == 1)
                        && is_gpu_compatible_gqa_dense(layer),
                    self.stream_staging.as_mut(),
                ) {
                    if !on_gpu {
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts(
                                chunk_slice.as_ptr() as *const u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_h2d_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                        on_gpu = true;
                    }
                    execute_streamed_gqa_dense_layer_batch(
                        &self.ctx,
                        dispatcher,
                        stream,
                        layer,
                        weights,
                        &mut cpu_state.layers[il],
                        staging,
                        &self.scratch,
                        d_emb,
                        chunk_pos,
                        m,
                        force_fp32,
                    )?;
                } else {
                    if on_gpu {
                        sync_stream(&self.ctx, stream)?;
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                chunk_slice.as_mut_ptr() as *mut u8,
                                m * d_emb * 4,
                            )
                        };
                        memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                        on_gpu = false;
                    }
                    for t in 0..m {
                        let row = &mut chunk_slice[t * d_emb..(t + 1) * d_emb];
                        self.cpu_scratch.hidden[..d_emb].copy_from_slice(row);
                        forward_standard_layer(
                            layer,
                            weights,
                            &mut cpu_state.layers[il],
                            &mut self.cpu_scratch,
                            chunk_pos + t,
                            &mut None,
                        )?;
                        row.copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                    }
                }
            }

            // When `batch_tokens == 1 && compute_lm_head` and the hidden state is ALREADY on GPU
            // with GPU `lm_head`, keep `d_hidden` resident on GPU to avoid a redundant D2H+H2D!
            let keep_single_hidden_on_gpu = on_gpu
                && batch_tokens == 1
                && compute_lm_head
                && logits_out.is_some()
                && self.output_norm.is_some()
                && self.lm_head.is_some()
                && self.scratch.d_logits.is_some();
            if on_gpu && !keep_single_hidden_on_gpu {
                sync_stream(&self.ctx, stream)?;
                let h_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        chunk_slice.as_mut_ptr() as *mut u8,
                        m * d_emb * 4,
                    )
                };
                memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
            } else if keep_single_hidden_on_gpu {
                last_single_kept_on_gpu = true;
            }
            offset += m;
        }

        if compute_lm_head {
            if let Some(out) = logits_out {
                let vocab = contract.vocab_size;
                out.resize(batch_tokens * vocab, 0.0);
                if let (Some(ref out_norm), Some(ref lm_head), Some(ref d_logits)) =
                    (&self.output_norm, &self.lm_head, &self.scratch.d_logits)
                {
                    let already_on_gpu = last_single_kept_on_gpu;
                    for t in 0..batch_tokens {
                        if !already_on_gpu {
                            let row = &hidden_io[t * d_emb..(t + 1) * d_emb];
                            let h_bytes = unsafe {
                                std::slice::from_raw_parts(row.as_ptr() as *const u8, d_emb * 4)
                            };
                            memcpy_h2d_async(
                                &self.ctx,
                                self.scratch.d_hidden.dev_ptr(),
                                h_bytes,
                                stream,
                            )?;
                        }
                        unsafe {
                            launch_norm_gpu(
                                dispatcher,
                                stream,
                                self.scratch.d_hidden.dev_ptr(),
                                out_norm.dev_ptr(),
                                self.output_norm_bias.as_ref().map(|b| b.dev_ptr()),
                                self.scratch.d_normed.dev_ptr(),
                                1,
                                d_emb as u32,
                                contract.output_norm_kind,
                            )?;
                            launch_gemv(
                                dispatcher,
                                stream,
                                lm_head,
                                self.scratch.d_normed.dev_ptr(),
                                d_logits.dev_ptr(),
                            )?;
                            if (contract.logit_scale - 1.0).abs() > 0.0
                                || contract.final_logit_softcap > 0.0
                            {
                                dispatcher
                                    .logit_scale_softcap_f32(
                                        stream,
                                        d_logits.dev_ptr(),
                                        d_logits.dev_ptr(),
                                        vocab as u32,
                                        contract.logit_scale,
                                        contract.final_logit_softcap,
                                    )
                                    .map_err(|e| format!("gpu stage logit softcap: {e}"))?;
                            }
                        }
                        sync_stream(&self.ctx, stream)?;
                        let dst = &mut out[t * vocab..(t + 1) * vocab];
                        let l_bytes = unsafe {
                            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, vocab * 4)
                        };
                        d_logits
                            .copy_to_host_sync(l_bytes)
                            .map_err(|e| format!("download stage logits: {e}"))?;
                    }
                    if already_on_gpu {
                        let h_bytes = unsafe {
                            std::slice::from_raw_parts_mut(
                                hidden_io.as_mut_ptr() as *mut u8,
                                d_emb * 4,
                            )
                        };
                        memcpy_d2h_sync(&self.ctx, self.scratch.d_hidden.dev_ptr(), h_bytes)?;
                    }
                } else {
                    crate::runtime_cpu_typed::lm_head_typed(
                        contract,
                        weights,
                        &mut self.cpu_scratch,
                        hidden_io,
                        batch_tokens,
                        out,
                    )?;
                }
            }
        }
        Ok(())
    }
}

/// Dispatches either RMSNorm or mean-centering LayerNorm on GPU.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn launch_norm_gpu(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    x_ptr: CudaDevicePtr,
    w_ptr: CudaDevicePtr,
    bias_ptr: Option<CudaDevicePtr>,
    out_ptr: CudaDevicePtr,
    batch_tokens: u32,
    hidden_dim: u32,
    norm_kind: NormKind,
) -> Result<(), String> {
    match norm_kind {
        NormKind::RmsNorm { eps, weight_offset } => dispatcher
            .rmsnorm_f32(
                stream,
                x_ptr,
                CudaDevicePtr::null(),
                w_ptr,
                out_ptr,
                CudaDevicePtr::null(),
                batch_tokens,
                hidden_dim,
                eps,
                weight_offset,
            )
            .map_err(|e| format!("gpu rmsnorm_f32: {e}")),
        NormKind::LayerNorm { eps, .. } => dispatcher
            .layernorm_f32(
                stream,
                x_ptr,
                CudaDevicePtr::null(),
                w_ptr,
                bias_ptr.unwrap_or_else(CudaDevicePtr::null),
                out_ptr,
                CudaDevicePtr::null(),
                batch_tokens,
                hidden_dim,
                eps,
            )
            .map_err(|e| format!("gpu layernorm_f32: {e}")),
    }
}

/// Dispatches FFN elementwise activation (`SwiGlu`, `GeGlu`, `Gelu`, `Silu`) on GPU.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn launch_ffn_activation_gpu(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    kind: FfnActivationKind,
    gate_ptr: CudaDevicePtr,
    up_ptr: CudaDevicePtr,
    out_ptr: CudaDevicePtr,
    total_elems: u32,
    swiglu_clamp: f32,
) -> Result<(), String> {
    match kind {
        FfnActivationKind::SwiGlu | FfnActivationKind::Silu => dispatcher
            .swiglu_clamp_f32(stream, gate_ptr, up_ptr, out_ptr, total_elems, swiglu_clamp)
            .map_err(|e| format!("gpu swiglu_clamp_f32: {e}")),
        FfnActivationKind::GeGlu => dispatcher
            .geglu_f32(stream, gate_ptr, up_ptr, out_ptr, total_elems)
            .map_err(|e| format!("gpu geglu_f32: {e}")),
        FfnActivationKind::Gelu => dispatcher
            .gelu_tanh_f32(stream, gate_ptr, out_ptr, total_elems)
            .map_err(|e| format!("gpu gelu_tanh_f32: {e}")),
    }
}

fn apply_post_ffn_residual_cpu<W: CpuTypedWeightReader>(
    layer: &ValidatedLayerContract,
    weights: &W,
    scratch: &mut CpuTypedScratch,
    d_emb: usize,
) -> Result<(), String> {
    match layer.post_norm {
        PostNormMode::PreNormOnly => {
            for i in 0..d_emb {
                scratch.hidden[i] = scratch.residual[i] + scratch.ffn_acc[i];
            }
        }
        PostNormMode::Sandwich {
            ffn_post_norm,
            eps,
            weight_offset,
            ..
        } => {
            weights.read_1d_f32(ffn_post_norm, &mut scratch.post_norm_w[..d_emb])?;
            crate::arch::rms_norm_offset_f32(
                &scratch.ffn_acc[..d_emb],
                &scratch.post_norm_w[..d_emb],
                eps,
                weight_offset,
                &mut scratch.post_norm_tmp[..d_emb],
            );
            for i in 0..d_emb {
                scratch.hidden[i] = scratch.residual[i] + scratch.post_norm_tmp[i];
            }
        }
    }
    Ok(())
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn launch_linear_raw(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    weight_ptr: u64,
    rows: u32,
    cols: u32,
    quant: OfloQuantFormat,
    layout: OfloWeightLayout,
    use_iq_gemv: bool,
    a_ptr: CudaDevicePtr,
    c_ptr: CudaDevicePtr,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    if m == 1 {
        let desc = OfloGemvDesc {
            weight_ptr,
            x_ptr: a_ptr.as_raw(),
            y_ptr: c_ptr.as_raw(),
            rows,
            cols,
            quant_format: quant as u16,
            weight_layout: layout as u8,
            x_dtype: OfloActivationDtype::F32 as u8,
            y_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            scale: 1.0,
            _pad2: 0,
        };
        return if use_iq_gemv {
            dispatcher.gemv_iq(stream, desc)
        } else {
            dispatcher.gemv(stream, desc)
        }
        .map_err(|e| format!("gpu gemv ({quant:?}): {e}"));
    }

    if m >= STREAM_PREFILL_MIN_BATCH && !force_fp32 && !use_iq_gemv {
        let desc = OfloGemmDesc {
            weight_ptr,
            a_ptr: a_ptr.as_raw(),
            c_ptr: c_ptr.as_raw(),
            m: m as u32,
            n: rows,
            k: cols,
            quant_format: quant as u16,
            weight_layout: layout as u8,
            a_dtype: OfloActivationDtype::F32 as u8,
            c_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        if dispatcher.gemm_bf16_mma(stream, desc).is_ok() {
            return Ok(());
        }
    }

    // 0-ULP FP32 exact batched GEMV (chunked by OFLO_MAILBOX_MAX_BATCH = 8)
    let mut row_off = 0usize;
    while row_off < m {
        let cm = (m - row_off).min(8);
        let desc = OfloGemmDesc {
            weight_ptr,
            a_ptr: a_ptr.as_raw() + (row_off * (cols as usize) * 4) as u64,
            c_ptr: c_ptr.as_raw() + (row_off * (rows as usize) * 4) as u64,
            m: cm as u32,
            n: rows,
            k: cols,
            quant_format: quant as u16,
            weight_layout: layout as u8,
            a_dtype: OfloActivationDtype::F32 as u8,
            c_dtype: OfloActivationDtype::F32 as u8,
            accumulate: 0,
            _pad: 0,
            alpha: 1.0,
            beta: 0.0,
        };
        if use_iq_gemv {
            // IQ LUT formats use per-token `gemv_iq` for exactness
            for t in 0..cm {
                let gd = OfloGemvDesc {
                    weight_ptr,
                    x_ptr: a_ptr.as_raw() + ((row_off + t) * (cols as usize) * 4) as u64,
                    y_ptr: c_ptr.as_raw() + ((row_off + t) * (rows as usize) * 4) as u64,
                    rows,
                    cols,
                    quant_format: quant as u16,
                    weight_layout: layout as u8,
                    x_dtype: OfloActivationDtype::F32 as u8,
                    y_dtype: OfloActivationDtype::F32 as u8,
                    accumulate: 0,
                    _pad: 0,
                    scale: 1.0,
                    _pad2: 0,
                };
                dispatcher
                    .gemv_iq(stream, gd)
                    .map_err(|e| format!("gpu gemv_iq ({quant:?}): {e}"))?;
            }
        } else {
            dispatcher
                .gemv_batch(stream, desc)
                .map_err(|e| format!("gpu gemv_batch ({quant:?}): {e}"))?;
        }
        row_off += cm;
    }
    Ok(())
}

#[inline]
unsafe fn launch_linear_batch(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    w: &GpuMatrix2d,
    a_ptr: CudaDevicePtr,
    c_ptr: CudaDevicePtr,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    launch_linear_raw(
        dispatcher,
        stream,
        w.buf.dev_ptr().as_raw(),
        w.rows,
        w.cols,
        w.quant,
        w.layout,
        w.use_iq_gemv,
        a_ptr,
        c_ptr,
        m,
        force_fp32,
    )
}

#[inline]
unsafe fn launch_gemv(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    w: &GpuMatrix2d,
    x_ptr: CudaDevicePtr,
    y_ptr: CudaDevicePtr,
) -> Result<(), String> {
    let desc = OfloGemvDesc {
        weight_ptr: w.buf.dev_ptr().as_raw(),
        x_ptr: x_ptr.as_raw(),
        y_ptr: y_ptr.as_raw(),
        rows: w.rows,
        cols: w.cols,
        quant_format: w.quant as u16,
        weight_layout: w.layout as u8,
        x_dtype: OfloActivationDtype::F32 as u8,
        y_dtype: OfloActivationDtype::F32 as u8,
        accumulate: 0,
        _pad: 0,
        scale: 1.0,
        _pad2: 0,
    };
    if w.use_iq_gemv {
        dispatcher.gemv_iq(stream, desc)
    } else {
        dispatcher.gemv(stream, desc)
    }
    .map_err(|e| format!("gpu gemv ({:?}): {e}", w.quant))
}

/// Executes ONLY the GQA attention + post-attention norm/residual portion of a GPU-resident
/// layer (`m == 1`), used by `GpuLayerFfn::MoePool` before handing off to `GpuMoeExpertPool`.
#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_attn_only(
    ctx: &CudaContext,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    pos: usize,
) -> Result<(), String> {
    let ValidatedMixer::Gqa(g) = &layer.mixer else {
        return Err("expected GQA mixer".into());
    };
    if pos / PAGE_TOKENS >= gpu_l.max_pages {
        return Err("GPU KV cache page overflow".into());
    }
    unsafe {
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            d_emb * 4,
            stream,
        )?;
        launch_norm_gpu(
            dispatcher,
            stream,
            scratch.d_hidden.dev_ptr(),
            gpu_l.attn_norm.dev_ptr(),
            gpu_l.attn_norm_bias.as_ref().map(|b| b.dev_ptr()),
            scratch.d_normed.dev_ptr(),
            1,
            d_emb as u32,
            layer.attn_norm_kind,
        )?;
        launch_gemv(dispatcher, stream, &gpu_l.q, scratch.d_normed.dev_ptr(), scratch.d_q.dev_ptr())?;
        launch_gemv(dispatcher, stream, &gpu_l.k, scratch.d_normed.dev_ptr(), scratch.d_k.dev_ptr())?;
        launch_gemv(dispatcher, stream, &gpu_l.v, scratch.d_normed.dev_ptr(), scratch.d_v.dev_ptr())?;
        let (qk_norm_mode, qk_eps, qk_off) = if gpu_l.qk_norm_is_full_vec {
            if let QkNormSpec::WeightedRms {
                eps, weight_offset, ..
            } = g.qk_norm
            {
                let q_full_dim = (g.n_head * g.key_head_dim) as u32;
                let k_full_dim = (g.n_kv_head * g.key_head_dim) as u32;
                if let (Some(ref qn), Some(ref kn)) = (&gpu_l.q_norm, &gpu_l.k_norm) {
                    dispatcher
                        .rmsnorm_f32(
                            stream,
                            scratch.d_q.dev_ptr(),
                            CudaDevicePtr::null(),
                            qn.dev_ptr(),
                            scratch.d_q.dev_ptr(),
                            CudaDevicePtr::null(),
                            1,
                            q_full_dim,
                            eps,
                            weight_offset,
                        )
                        .map_err(|e| format!("gpu moe full-vec q rmsnorm: {e}"))?;
                    dispatcher
                        .rmsnorm_f32(
                            stream,
                            scratch.d_k.dev_ptr(),
                            CudaDevicePtr::null(),
                            kn.dev_ptr(),
                            scratch.d_k.dev_ptr(),
                            CudaDevicePtr::null(),
                            1,
                            k_full_dim,
                            eps,
                            weight_offset,
                        )
                        .map_err(|e| format!("gpu moe full-vec k rmsnorm: {e}"))?;
                }
            }
            (0u32, layer.attn_norm_spec.eps, 0.0f32)
        } else {
            match g.qk_norm {
                QkNormSpec::None => (0u32, layer.attn_norm_spec.eps, 0.0f32),
                QkNormSpec::WeightedRms { eps, weight_offset, .. } => (1u32, eps, weight_offset),
                QkNormSpec::ParameterFreeL2 { eps } => (2u32, eps, 0.0f32),
            }
        };
        dispatcher
            .qk_norm_bias_rope_kv_write_v2(
                stream,
                scratch.d_q.dev_ptr(),
                scratch.d_k.dev_ptr(),
                scratch.d_v.dev_ptr(),
                gpu_l.q_bias.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_bias.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.v_bias.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.q_norm.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_norm.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_cache.dev_ptr(),
                gpu_l.v_cache.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                scratch.d_page_table.dev_ptr(),
                scratch.d_positions.dev_ptr(),
                1,
                g.n_head as u32,
                g.n_kv_head as u32,
                g.key_head_dim as u32,
                PAGE_TOKENS as u32,
                qk_norm_mode,
                qk_eps,
                qk_off,
                g.rope.to_cuda_params(),
                OfloKvDtype::Fp16 as u8,
            )
            .map_err(|e| format!("gpu moe qk_norm_bias_rope_kv_write_v2: {e}"))?;
        let kv_len = (pos + 1) as u32;
        let n_splits = if kv_len >= 256 { 4u32 } else { 1u32 };
        let fa_desc = OfloFlashAttnDesc {
            q_ptr: scratch.d_q.dev_ptr().as_raw(),
            k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
            v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
            out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw(),
            split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
            split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
            q_len: 1,
            kv_len,
            start_pos: pos as u32,
            n_head: g.n_head as u32,
            n_kv: g.n_kv_head as u32,
            head_dim: g.key_head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            n_splits,
            sliding_window: g.sliding_window.unwrap_or(0) as u32,
            scale: g.attn_scale,
            logit_softcap: g.attn_logit_softcap,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        dispatcher
            .flash_attn_decode_splitkv(stream, fa_desc)
            .map_err(|e| format!("gpu moe flash_attn_decode_splitkv: {e}"))?;
        if let Some(ref gate_w) = gpu_l.separate_attn_gate {
            launch_gemv(dispatcher, stream, gate_w, scratch.d_normed.dev_ptr(), scratch.d_attn_gate.dev_ptr())?;
            dispatcher
                .attn_gate_sigmoid_f32(
                    stream,
                    scratch.d_attn_ctx.dev_ptr(),
                    scratch.d_attn_gate.dev_ptr(),
                    scratch.d_attn_ctx.dev_ptr(),
                    1,
                    g.n_head as u32,
                    g.key_head_dim as u32,
                    g.key_head_dim as u32,
                    0,
                )
                .map_err(|e| format!("gpu moe attn_gate_sigmoid_f32: {e}"))?;
        }
        launch_gemv(dispatcher, stream, &gpu_l.wo, scratch.d_attn_ctx.dev_ptr(), scratch.d_proj_out.dev_ptr())?;
        if let Some(ref wb) = gpu_l.wo_bias {
            dispatcher
                .smoke_vector_add(stream, scratch.d_proj_out.dev_ptr(), wb.dev_ptr(), scratch.d_proj_out.dev_ptr(), d_emb as u32)
                .map_err(|e| format!("gpu moe wo_bias add: {e}"))?;
        }
        match layer.post_norm {
            PostNormMode::Sandwich { eps, weight_offset, .. } => {
                let apn = gpu_l.attn_post_norm.as_ref().ok_or("missing gpu attn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        apn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        1,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu moe attn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        d_emb as u32,
                    )
                    .map_err(|e| format!("gpu moe attn residual add: {e}"))?;
            }
        }
    }
    Ok(())
}

/// Batched version of [`execute_gpu_gqa_attn_only`] for MoE prefill chunks.
#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_attn_only_batch(
    ctx: &CudaContext,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    start_pos: usize,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    let ValidatedMixer::Gqa(g) = &layer.mixer else {
        return Err("expected GQA mixer".into());
    };
    if (start_pos + m - 1) / PAGE_TOKENS >= gpu_l.max_pages {
        return Err("GPU KV cache page overflow".into());
    }
    let m_u32 = m as u32;
    let total_emb = (m * d_emb) as u32;
    unsafe {
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            m * d_emb * 4,
            stream,
        )?;
        launch_norm_gpu(
            dispatcher,
            stream,
            scratch.d_hidden.dev_ptr(),
            gpu_l.attn_norm.dev_ptr(),
            gpu_l.attn_norm_bias.as_ref().map(|b| b.dev_ptr()),
            scratch.d_normed.dev_ptr(),
            m_u32,
            d_emb as u32,
            layer.attn_norm_kind,
        )?;
        launch_linear_batch(dispatcher, stream, &gpu_l.q, scratch.d_normed.dev_ptr(), scratch.d_q.dev_ptr(), m, force_fp32)?;
        launch_linear_batch(dispatcher, stream, &gpu_l.k, scratch.d_normed.dev_ptr(), scratch.d_k.dev_ptr(), m, force_fp32)?;
        launch_linear_batch(dispatcher, stream, &gpu_l.v, scratch.d_normed.dev_ptr(), scratch.d_v.dev_ptr(), m, force_fp32)?;
        let (qk_norm_mode, qk_eps, qk_off) = if gpu_l.qk_norm_is_full_vec {
            if let QkNormSpec::WeightedRms {
                eps, weight_offset, ..
            } = g.qk_norm
            {
                let q_full_dim = (g.n_head * g.key_head_dim) as u32;
                let k_full_dim = (g.n_kv_head * g.key_head_dim) as u32;
                if let (Some(ref qn), Some(ref kn)) = (&gpu_l.q_norm, &gpu_l.k_norm) {
                    dispatcher
                        .rmsnorm_f32(
                            stream,
                            scratch.d_q.dev_ptr(),
                            CudaDevicePtr::null(),
                            qn.dev_ptr(),
                            scratch.d_q.dev_ptr(),
                            CudaDevicePtr::null(),
                            m_u32,
                            q_full_dim,
                            eps,
                            weight_offset,
                        )
                        .map_err(|e| format!("gpu moe batch full-vec q rmsnorm: {e}"))?;
                    dispatcher
                        .rmsnorm_f32(
                            stream,
                            scratch.d_k.dev_ptr(),
                            CudaDevicePtr::null(),
                            kn.dev_ptr(),
                            scratch.d_k.dev_ptr(),
                            CudaDevicePtr::null(),
                            m_u32,
                            k_full_dim,
                            eps,
                            weight_offset,
                        )
                        .map_err(|e| format!("gpu moe batch full-vec k rmsnorm: {e}"))?;
                }
            }
            (0u32, layer.attn_norm_spec.eps, 0.0f32)
        } else {
            match g.qk_norm {
                QkNormSpec::None => (0u32, layer.attn_norm_spec.eps, 0.0f32),
                QkNormSpec::WeightedRms { eps, weight_offset, .. } => (1u32, eps, weight_offset),
                QkNormSpec::ParameterFreeL2 { eps } => (2u32, eps, 0.0f32),
            }
        };
        dispatcher
            .qk_norm_bias_rope_kv_write_v2(
                stream,
                scratch.d_q.dev_ptr(),
                scratch.d_k.dev_ptr(),
                scratch.d_v.dev_ptr(),
                gpu_l.q_bias.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_bias.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.v_bias.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.q_norm.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_norm.as_ref().map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_cache.dev_ptr(),
                gpu_l.v_cache.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                scratch.d_page_table.dev_ptr(),
                scratch.d_positions.dev_ptr(),
                m_u32,
                g.n_head as u32,
                g.n_kv_head as u32,
                g.key_head_dim as u32,
                PAGE_TOKENS as u32,
                qk_norm_mode,
                qk_eps,
                qk_off,
                g.rope.to_cuda_params(),
                OfloKvDtype::Fp16 as u8,
            )
            .map_err(|e| format!("gpu moe batch qk_norm_bias_rope_kv_write_v2: {e}"))?;
        let fa_desc = OfloFlashAttnDesc {
            q_ptr: scratch.d_q.dev_ptr().as_raw(),
            k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
            v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
            out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw(),
            split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
            split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
            q_len: m_u32,
            kv_len: (start_pos + m) as u32,
            start_pos: start_pos as u32,
            n_head: g.n_head as u32,
            n_kv: g.n_kv_head as u32,
            head_dim: g.key_head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            n_splits: 1,
            sliding_window: g.sliding_window.unwrap_or(0) as u32,
            scale: g.attn_scale,
            logit_softcap: g.attn_logit_softcap,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        dispatcher
            .flash_attn_prefill(stream, fa_desc)
            .map_err(|e| format!("gpu moe batch flash_attn_prefill: {e}"))?;
        if let Some(ref gate_w) = gpu_l.separate_attn_gate {
            launch_linear_batch(dispatcher, stream, gate_w, scratch.d_normed.dev_ptr(), scratch.d_attn_gate.dev_ptr(), m, force_fp32)?;
            dispatcher
                .attn_gate_sigmoid_f32(
                    stream,
                    scratch.d_attn_ctx.dev_ptr(),
                    scratch.d_attn_gate.dev_ptr(),
                    scratch.d_attn_ctx.dev_ptr(),
                    m_u32,
                    g.n_head as u32,
                    g.key_head_dim as u32,
                    g.key_head_dim as u32,
                    0,
                )
                .map_err(|e| format!("gpu moe batch attn_gate_sigmoid_f32: {e}"))?;
        }
        launch_linear_batch(dispatcher, stream, &gpu_l.wo, scratch.d_attn_ctx.dev_ptr(), scratch.d_proj_out.dev_ptr(), m, force_fp32)?;
        if let Some(ref wb) = gpu_l.wo_bias {
            for t in 0..m {
                let ptr = scratch.d_proj_out.dev_ptr().offset((t * d_emb * 4) as u64);
                dispatcher
                    .smoke_vector_add(stream, ptr, wb.dev_ptr(), ptr, d_emb as u32)
                    .map_err(|e| format!("gpu moe batch wo_bias add: {e}"))?;
            }
        }
        match layer.post_norm {
            PostNormMode::Sandwich { eps, weight_offset, .. } => {
                let apn = gpu_l.attn_post_norm.as_ref().ok_or("missing gpu attn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        apn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu moe batch attn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        total_emb,
                    )
                    .map_err(|e| format!("gpu moe batch attn residual add: {e}"))?;
            }
        }
    }
    Ok(())
}

/// CUDA Graph-capturable `m == 1` GQA + Dense layer using device-indirect
/// `oflo_flash_attn_decode_splitkv_posdev_sm120` (zero runtime allocs, zero host syncs).
#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_dense_layer_graph(
    ctx: &Arc<CudaContext>,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
) -> Result<(), String> {
    execute_gpu_gqa_dense_layer_impl(ctx, dispatcher, stream, layer, gpu_l, scratch, d_emb, None)
}

#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_dense_layer(
    ctx: &Arc<CudaContext>,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    pos: usize,
) -> Result<(), String> {
    execute_gpu_gqa_dense_layer_impl(
        ctx,
        dispatcher,
        stream,
        layer,
        gpu_l,
        scratch,
        d_emb,
        Some(pos),
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_dense_layer_impl(
    ctx: &Arc<CudaContext>,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    host_pos: Option<usize>,
) -> Result<(), String> {
    let ValidatedMixer::Gqa(g) = &layer.mixer else {
        return Err("expected GQA mixer".into());
    };
    let (ffn_dim, swiglu_clamp) = match &layer.ffn {
        ValidatedFfn::Dense {
            binding:
                DenseFfnBinding::Split { ffn_dim, .. }
                | DenseFfnBinding::FusedGateUp { ffn_dim, .. },
            swiglu_clamp,
        } => (*ffn_dim, *swiglu_clamp),
        ValidatedFfn::Moe {
            expert_dim,
            swiglu_clamp_exp,
            ..
        } => (*expert_dim, *swiglu_clamp_exp),
    };
    if let Some(pos) = host_pos {
        if pos / PAGE_TOKENS >= gpu_l.max_pages {
            return Err("GPU KV cache page overflow".into());
        }
    }

    unsafe {
        // 1. Copy d_hidden -> d_residual, Pre-Attention Norm -> d_normed
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            d_emb * 4,
            stream,
        )?;
        launch_norm_gpu(
            dispatcher,
            stream,
            scratch.d_hidden.dev_ptr(),
            gpu_l.attn_norm.dev_ptr(),
            gpu_l.attn_norm_bias.as_ref().map(|b| b.dev_ptr()),
            scratch.d_normed.dev_ptr(),
            1,
            d_emb as u32,
            layer.attn_norm_kind,
        )?;

        // 2. Q / K / V GEMV
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.q,
            scratch.d_normed.dev_ptr(),
            scratch.d_q.dev_ptr(),
        )?;
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.k,
            scratch.d_normed.dev_ptr(),
            scratch.d_k.dev_ptr(),
        )?;
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.v,
            scratch.d_normed.dev_ptr(),
            scratch.d_v.dev_ptr(),
        )?;

        // 3. Fused QKV biases + QK-Norm (full-vec OLMoE/OLMo2 OR per-head Qwen3/Gemma) + RoPE V2 + KV Write
        let (qk_norm_mode, qk_eps, qk_off) = if gpu_l.qk_norm_is_full_vec {
            if let QkNormSpec::WeightedRms {
                eps, weight_offset, ..
            } = g.qk_norm
            {
                let q_full_dim = (g.n_head * g.key_head_dim) as u32;
                let k_full_dim = (g.n_kv_head * g.key_head_dim) as u32;
                if let (Some(ref qn), Some(ref kn)) = (&gpu_l.q_norm, &gpu_l.k_norm) {
                    dispatcher
                        .rmsnorm_f32(
                            stream,
                            scratch.d_q.dev_ptr(),
                            CudaDevicePtr::null(),
                            qn.dev_ptr(),
                            scratch.d_q.dev_ptr(),
                            CudaDevicePtr::null(),
                            1,
                            q_full_dim,
                            eps,
                            weight_offset,
                        )
                        .map_err(|e| format!("gpu full-vec q rmsnorm: {e}"))?;
                    dispatcher
                        .rmsnorm_f32(
                            stream,
                            scratch.d_k.dev_ptr(),
                            CudaDevicePtr::null(),
                            kn.dev_ptr(),
                            scratch.d_k.dev_ptr(),
                            CudaDevicePtr::null(),
                            1,
                            k_full_dim,
                            eps,
                            weight_offset,
                        )
                        .map_err(|e| format!("gpu full-vec k rmsnorm: {e}"))?;
                }
            }
            (0u32, layer.attn_norm_spec.eps, 0.0f32)
        } else {
            match g.qk_norm {
                QkNormSpec::None => (0u32, layer.attn_norm_spec.eps, 0.0f32),
                QkNormSpec::WeightedRms {
                    eps, weight_offset, ..
                } => (1u32, eps, weight_offset),
                QkNormSpec::ParameterFreeL2 { eps } => (2u32, eps, 0.0f32),
            }
        };
        dispatcher
            .qk_norm_bias_rope_kv_write_v2(
                stream,
                scratch.d_q.dev_ptr(),
                scratch.d_k.dev_ptr(),
                scratch.d_v.dev_ptr(),
                gpu_l
                    .q_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .k_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .v_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .q_norm
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .k_norm
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_cache.dev_ptr(),
                gpu_l.v_cache.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                scratch.d_page_table.dev_ptr(),
                scratch.d_positions.dev_ptr(),
                1,
                g.n_head as u32,
                g.n_kv_head as u32,
                g.key_head_dim as u32,
                PAGE_TOKENS as u32,
                qk_norm_mode,
                qk_eps,
                qk_off,
                g.rope.to_cuda_params(),
                OfloKvDtype::Fp16 as u8,
            )
            .map_err(|e| format!("gpu qk_norm_bias_rope_kv_write_v2: {e}"))?;

        // 4. Split-KV FlashAttention-2 Decode (device-indirect `pos_dev` when graph-capturing!)
        let (kv_len, start_pos, n_splits) = match host_pos {
            Some(pos) => {
                let kvl = (pos + 1) as u32;
                let ns = if kvl >= 256 { 4u32 } else { 1u32 };
                (kvl, pos as u32, ns)
            }
            None => (1u32, 0u32, GRAPH_FIXED_SPLITKV_SPLITS),
        };
        let fa_desc = OfloFlashAttnDesc {
            q_ptr: scratch.d_q.dev_ptr().as_raw(),
            k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
            v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
            out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw(),
            split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
            split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
            q_len: 1,
            kv_len,
            start_pos,
            n_head: g.n_head as u32,
            n_kv: g.n_kv_head as u32,
            head_dim: g.key_head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            n_splits,
            sliding_window: g.sliding_window.unwrap_or(0) as u32,
            scale: g.attn_scale,
            logit_softcap: g.attn_logit_softcap,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        if host_pos.is_none() {
            dispatcher
                .flash_attn_decode_splitkv_posdev(stream, fa_desc, scratch.d_positions.dev_ptr())
                .map_err(|e| format!("gpu graph flash_attn_decode_splitkv_posdev: {e}"))?;
        } else {
            dispatcher
                .flash_attn_decode_splitkv(stream, fa_desc)
                .map_err(|e| format!("gpu flash_attn_decode_splitkv: {e}"))?;
        }

        // 5. Optional separate attn_gate sigmoid multiply BEFORE wo (Muse-Glimmer!)
        if let Some(ref gate_w) = gpu_l.separate_attn_gate {
            launch_gemv(
                dispatcher,
                stream,
                gate_w,
                scratch.d_normed.dev_ptr(),
                scratch.d_attn_gate.dev_ptr(),
            )?;
            dispatcher
                .attn_gate_sigmoid_f32(
                    stream,
                    scratch.d_attn_ctx.dev_ptr(),
                    scratch.d_attn_gate.dev_ptr(),
                    scratch.d_attn_ctx.dev_ptr(),
                    1,
                    g.n_head as u32,
                    g.key_head_dim as u32,
                    g.key_head_dim as u32,
                    0,
                )
                .map_err(|e| format!("gpu attn_gate_sigmoid_f32: {e}"))?;
        }

        // 6. Output projection wo (+ optional wo_bias)
        launch_gemv(
            dispatcher,
            stream,
            &gpu_l.wo,
            scratch.d_attn_ctx.dev_ptr(),
            scratch.d_proj_out.dev_ptr(),
        )?;
        if let Some(ref wb) = gpu_l.wo_bias {
            dispatcher
                .smoke_vector_add(
                    stream,
                    scratch.d_proj_out.dev_ptr(),
                    wb.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                    d_emb as u32,
                )
                .map_err(|e| format!("gpu wo_bias add: {e}"))?;
        }

        // 7. Post-attention norm (e.g., Muse-Glimmer eps=1e-8) + residual add
        match layer.post_norm {
            PostNormMode::Sandwich {
                eps, weight_offset, ..
            } => {
                let apn = gpu_l
                    .attn_post_norm
                    .as_ref()
                    .ok_or("missing gpu attn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        apn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        1,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu attn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        d_emb as u32,
                    )
                    .map_err(|e| format!("gpu attn residual add: {e}"))?;
            }
        }

        // 8. Pre-FFN Norm + Dense FFN (Split or FusedGateUp; SwiGLU/GeGLU/GELU/SiLU) + Post-FFN norm/residual
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            d_emb * 4,
            stream,
        )?;
        launch_norm_gpu(
            dispatcher,
            stream,
            scratch.d_hidden.dev_ptr(),
            gpu_l.ffn_norm.dev_ptr(),
            gpu_l.ffn_norm_bias.as_ref().map(|b| b.dev_ptr()),
            scratch.d_normed.dev_ptr(),
            1,
            d_emb as u32,
            layer.ffn_norm_kind,
        )?;
        match &gpu_l.ffn {
            GpuLayerFfn::DenseSplit { gate, up, down } => {
                launch_gemv(
                    dispatcher,
                    stream,
                    gate,
                    scratch.d_normed.dev_ptr(),
                    scratch.d_ffn_gate.dev_ptr(),
                )?;
                launch_gemv(
                    dispatcher,
                    stream,
                    up,
                    scratch.d_normed.dev_ptr(),
                    scratch.d_ffn_up.dev_ptr(),
                )?;
                launch_ffn_activation_gpu(
                    dispatcher,
                    stream,
                    layer.ffn_activation,
                    scratch.d_ffn_gate.dev_ptr(),
                    scratch.d_ffn_up.dev_ptr(),
                    scratch.d_ffn_gate.dev_ptr(),
                    ffn_dim as u32,
                    swiglu_clamp,
                )?;
                launch_gemv(
                    dispatcher,
                    stream,
                    down,
                    scratch.d_ffn_gate.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                )?;
            }
            GpuLayerFfn::DenseFused {
                gate_up,
                down,
                ffn_dim: fd,
            } => {
                // Use pre-allocated `scratch.d_ffn_fused_gu` (0 runtime alloc, 0 sync_stream!).
                let fused_ptr = scratch
                    .d_ffn_fused_gu
                    .as_ref()
                    .ok_or("missing pre-allocated d_ffn_fused_gu scratch")?
                    .dev_ptr();
                launch_gemv(
                    dispatcher,
                    stream,
                    gate_up,
                    scratch.d_normed.dev_ptr(),
                    fused_ptr,
                )?;
                let gate_ptr = fused_ptr;
                let up_ptr = fused_ptr.offset((*fd * 4) as u64);
                launch_ffn_activation_gpu(
                    dispatcher,
                    stream,
                    layer.ffn_activation,
                    gate_ptr,
                    up_ptr,
                    scratch.d_ffn_gate.dev_ptr(),
                    *fd as u32,
                    swiglu_clamp,
                )?;
                launch_gemv(
                    dispatcher,
                    stream,
                    down,
                    scratch.d_ffn_gate.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                )?;
            }
            GpuLayerFfn::MoeResident(ref moe) => {
                execute_gpu_moe_resident_ffn_batch(
                    dispatcher,
                    stream,
                    layer,
                    moe,
                    scratch,
                    d_emb,
                    1,
                    false,
                )?;
            }
            GpuLayerFfn::MoePool => {
                return Err("execute_gpu_gqa_dense_layer called on MoePool layer".into());
            }
        }

        match layer.post_norm {
            PostNormMode::Sandwich {
                eps, weight_offset, ..
            } => {
                let fpn = gpu_l
                    .ffn_post_norm
                    .as_ref()
                    .ok_or("missing gpu ffn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        fpn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        1,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu ffn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        d_emb as u32,
                    )
                    .map_err(|e| format!("gpu ffn residual add: {e}"))?;
            }
        }
    }

    Ok(())
}

/// CUDA Graph-capturable batched GQA+Dense layer for speculative buckets `m in {2, 4, 8}`
/// using device-indirect `oflo_flash_attn_decode_splitkv_posdev_sm120` per token in the bucket.
#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_dense_layer_batch_graph(
    ctx: &Arc<CudaContext>,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    execute_gpu_gqa_dense_layer_batch_impl(
        ctx,
        dispatcher,
        stream,
        layer,
        gpu_l,
        scratch,
        d_emb,
        None,
        m,
        force_fp32,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_dense_layer_batch(
    ctx: &Arc<CudaContext>,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    start_pos: usize,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    execute_gpu_gqa_dense_layer_batch_impl(
        ctx,
        dispatcher,
        stream,
        layer,
        gpu_l,
        scratch,
        d_emb,
        Some(start_pos),
        m,
        force_fp32,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_gpu_gqa_dense_layer_batch_impl(
    ctx: &Arc<CudaContext>,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    gpu_l: &GpuGqaDenseLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    host_start_pos: Option<usize>,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    let ValidatedMixer::Gqa(g) = &layer.mixer else {
        return Err("expected GQA mixer".into());
    };
    let (ffn_dim, swiglu_clamp) = match &layer.ffn {
        ValidatedFfn::Dense {
            binding:
                DenseFfnBinding::Split { ffn_dim, .. }
                | DenseFfnBinding::FusedGateUp { ffn_dim, .. },
            swiglu_clamp,
        } => (*ffn_dim, *swiglu_clamp),
        ValidatedFfn::Moe {
            expert_dim,
            swiglu_clamp_exp,
            ..
        } => (*expert_dim, *swiglu_clamp_exp),
    };
    if let Some(start_pos) = host_start_pos {
        if (start_pos + m - 1) / PAGE_TOKENS >= gpu_l.max_pages {
            return Err("GPU KV cache page overflow".into());
        }
    }

    let m_u32 = m as u32;
    let total_emb = (m * d_emb) as u32;
    let total_ffn = (m * ffn_dim) as u32;

    unsafe {
        // 1. Copy d_hidden -> d_residual, Pre-Attention RMSNorm -> d_normed
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            m * d_emb * 4,
            stream,
        )?;
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                gpu_l.attn_norm.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                m_u32,
                d_emb as u32,
                layer.attn_norm_spec.eps,
                layer.attn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu batch attn rmsnorm: {e}"))?;

        // 2. Q / K / V batched linear
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.q,
            scratch.d_normed.dev_ptr(),
            scratch.d_q.dev_ptr(),
            m,
            force_fp32,
        )?;
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.k,
            scratch.d_normed.dev_ptr(),
            scratch.d_k.dev_ptr(),
            m,
            force_fp32,
        )?;
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.v,
            scratch.d_normed.dev_ptr(),
            scratch.d_v.dev_ptr(),
            m,
            force_fp32,
        )?;

        // 3. Fused QKV biases + QK-Norm (full-vec OLMoE/OLMo2 OR per-head Qwen3/Gemma) + RoPE V2 + KV Write
        let (qk_norm_mode, qk_eps, qk_off) = if gpu_l.qk_norm_is_full_vec {
            if let QkNormSpec::WeightedRms {
                eps, weight_offset, ..
            } = g.qk_norm
            {
                let q_full_dim = (g.n_head * g.key_head_dim) as u32;
                let k_full_dim = (g.n_kv_head * g.key_head_dim) as u32;
                if let (Some(ref qn), Some(ref kn)) = (&gpu_l.q_norm, &gpu_l.k_norm) {
                    dispatcher
                        .rmsnorm_f32(
                            stream,
                            scratch.d_q.dev_ptr(),
                            CudaDevicePtr::null(),
                            qn.dev_ptr(),
                            scratch.d_q.dev_ptr(),
                            CudaDevicePtr::null(),
                            m_u32,
                            q_full_dim,
                            eps,
                            weight_offset,
                        )
                        .map_err(|e| format!("gpu batch full-vec q rmsnorm: {e}"))?;
                    dispatcher
                        .rmsnorm_f32(
                            stream,
                            scratch.d_k.dev_ptr(),
                            CudaDevicePtr::null(),
                            kn.dev_ptr(),
                            scratch.d_k.dev_ptr(),
                            CudaDevicePtr::null(),
                            m_u32,
                            k_full_dim,
                            eps,
                            weight_offset,
                        )
                        .map_err(|e| format!("gpu batch full-vec k rmsnorm: {e}"))?;
                }
            }
            (0u32, layer.attn_norm_spec.eps, 0.0f32)
        } else {
            match g.qk_norm {
                QkNormSpec::None => (0u32, layer.attn_norm_spec.eps, 0.0f32),
                QkNormSpec::WeightedRms {
                    eps, weight_offset, ..
                } => (1u32, eps, weight_offset),
                QkNormSpec::ParameterFreeL2 { eps } => (2u32, eps, 0.0f32),
            }
        };
        dispatcher
            .qk_norm_bias_rope_kv_write_v2(
                stream,
                scratch.d_q.dev_ptr(),
                scratch.d_k.dev_ptr(),
                scratch.d_v.dev_ptr(),
                gpu_l
                    .q_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .k_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .v_bias
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .q_norm
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l
                    .k_norm
                    .as_ref()
                    .map_or(CudaDevicePtr::null(), |b| b.dev_ptr()),
                gpu_l.k_cache.dev_ptr(),
                gpu_l.v_cache.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                scratch.d_page_table.dev_ptr(),
                scratch.d_positions.dev_ptr(),
                m_u32,
                g.n_head as u32,
                g.n_kv_head as u32,
                g.key_head_dim as u32,
                PAGE_TOKENS as u32,
                qk_norm_mode,
                qk_eps,
                qk_off,
                g.rope.to_cuda_params(),
                OfloKvDtype::Fp16 as u8,
            )
            .map_err(|e| format!("gpu batch qk_norm_bias_rope_kv_write_v2: {e}"))?;

        // 4. Causal / SWA FlashAttention-2 (device-indirect posdev when capturing m<=8 graph,
        //    looped splitkv for non-graph m<=8, prefill kernel for m > 8 / m >= 16)
        let q_stride_bytes = (g.n_head * g.key_head_dim * 4) as u64;
        match host_start_pos {
            None => {
                for t in 0..m {
                    let fa_desc = OfloFlashAttnDesc {
                        q_ptr: scratch.d_q.dev_ptr().as_raw() + (t as u64) * q_stride_bytes,
                        k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
                        v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
                        k_scales_ptr: 0,
                        v_scales_ptr: 0,
                        page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
                        out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw() + (t as u64) * q_stride_bytes,
                        split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
                        split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
                        q_len: 1,
                        kv_len: 1,
                        start_pos: 0,
                        n_head: g.n_head as u32,
                        n_kv: g.n_kv_head as u32,
                        head_dim: g.key_head_dim as u32,
                        page_tokens: PAGE_TOKENS as u32,
                        n_splits: GRAPH_FIXED_SPLITKV_SPLITS,
                        sliding_window: g.sliding_window.unwrap_or(0) as u32,
                        scale: g.attn_scale,
                        logit_softcap: g.attn_logit_softcap,
                        kv_dtype: OfloKvDtype::Fp16 as u8,
                        q_is_fp16: 0,
                        causal: 1,
                        _pad: 0,
                    };
                    let pos_ptr = scratch.d_positions.dev_ptr().offset((t * 4) as u64);
                    dispatcher
                        .flash_attn_decode_splitkv_posdev(stream, fa_desc, pos_ptr)
                        .map_err(|e| format!("gpu graph batch flash_attn_decode_splitkv_posdev: {e}"))?;
                }
            }
            Some(start_pos) if m <= 8 => {
                for t in 0..m {
                    let pos = start_pos + t;
                    let kv_len = (pos + 1) as u32;
                    let n_splits = if kv_len >= 256 { 4u32 } else { 1u32 };
                    let fa_desc = OfloFlashAttnDesc {
                        q_ptr: scratch.d_q.dev_ptr().as_raw() + (t as u64) * q_stride_bytes,
                        k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
                        v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
                        k_scales_ptr: 0,
                        v_scales_ptr: 0,
                        page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
                        out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw() + (t as u64) * q_stride_bytes,
                        split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
                        split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
                        q_len: 1,
                        kv_len,
                        start_pos: pos as u32,
                        n_head: g.n_head as u32,
                        n_kv: g.n_kv_head as u32,
                        head_dim: g.key_head_dim as u32,
                        page_tokens: PAGE_TOKENS as u32,
                        n_splits,
                        sliding_window: g.sliding_window.unwrap_or(0) as u32,
                        scale: g.attn_scale,
                        logit_softcap: g.attn_logit_softcap,
                        kv_dtype: OfloKvDtype::Fp16 as u8,
                        q_is_fp16: 0,
                        causal: 1,
                        _pad: 0,
                    };
                    dispatcher
                        .flash_attn_decode_splitkv(stream, fa_desc)
                        .map_err(|e| format!("gpu batch flash_attn_decode_splitkv: {e}"))?;
                }
            }
            Some(start_pos) => {
                let fa_desc = OfloFlashAttnDesc {
                    q_ptr: scratch.d_q.dev_ptr().as_raw(),
                    k_cache_ptr: gpu_l.k_cache.dev_ptr().as_raw(),
                    v_cache_ptr: gpu_l.v_cache.dev_ptr().as_raw(),
                    k_scales_ptr: 0,
                    v_scales_ptr: 0,
                    page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
                    out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw(),
                    split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
                    split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
                    q_len: m_u32,
                    kv_len: (start_pos + m) as u32,
                    start_pos: start_pos as u32,
                    n_head: g.n_head as u32,
                    n_kv: g.n_kv_head as u32,
                    head_dim: g.key_head_dim as u32,
                    page_tokens: PAGE_TOKENS as u32,
                    n_splits: 1,
                    sliding_window: g.sliding_window.unwrap_or(0) as u32,
                    scale: g.attn_scale,
                    logit_softcap: g.attn_logit_softcap,
                    kv_dtype: OfloKvDtype::Fp16 as u8,
                    q_is_fp16: 0,
                    causal: 1,
                    _pad: 0,
                };
                dispatcher
                    .flash_attn_prefill(stream, fa_desc)
                    .map_err(|e| format!("gpu batch flash_attn_prefill: {e}"))?;
            }
        }

        // 5. Optional separate attn_gate sigmoid multiply BEFORE wo (Muse-Glimmer!)
        if let Some(ref gate_w) = gpu_l.separate_attn_gate {
            launch_linear_batch(
                dispatcher,
                stream,
                gate_w,
                scratch.d_normed.dev_ptr(),
                scratch.d_attn_gate.dev_ptr(),
                m,
                force_fp32,
            )?;
            dispatcher
                .attn_gate_sigmoid_f32(
                    stream,
                    scratch.d_attn_ctx.dev_ptr(),
                    scratch.d_attn_gate.dev_ptr(),
                    scratch.d_attn_ctx.dev_ptr(),
                    m_u32,
                    g.n_head as u32,
                    g.key_head_dim as u32,
                    g.key_head_dim as u32,
                    0,
                )
                .map_err(|e| format!("gpu batch attn_gate_sigmoid_f32: {e}"))?;
        }

        // 6. Output projection wo (+ optional wo_bias)
        launch_linear_batch(
            dispatcher,
            stream,
            &gpu_l.wo,
            scratch.d_attn_ctx.dev_ptr(),
            scratch.d_proj_out.dev_ptr(),
            m,
            force_fp32,
        )?;
        if let Some(ref wb) = gpu_l.wo_bias {
            for t in 0..m {
                let ptr = scratch.d_proj_out.dev_ptr().offset((t * d_emb * 4) as u64);
                dispatcher
                    .smoke_vector_add(stream, ptr, wb.dev_ptr(), ptr, d_emb as u32)
                    .map_err(|e| format!("gpu batch wo_bias add: {e}"))?;
            }
        }

        // 7. Post-attention norm + residual add
        match layer.post_norm {
            PostNormMode::Sandwich {
                eps, weight_offset, ..
            } => {
                let apn = gpu_l
                    .attn_post_norm
                    .as_ref()
                    .ok_or("missing gpu attn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        apn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu batch attn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        total_emb,
                    )
                    .map_err(|e| format!("gpu batch attn residual add: {e}"))?;
            }
        }

        // 8. Pre-FFN Norm + Dense FFN (Split or FusedGateUp; SwiGLU/GeGLU/GELU/SiLU) + Post-FFN norm/residual
        memcpy_d2d_async(
            ctx,
            scratch.d_residual.dev_ptr(),
            scratch.d_hidden.dev_ptr(),
            m * d_emb * 4,
            stream,
        )?;
        launch_norm_gpu(
            dispatcher,
            stream,
            scratch.d_hidden.dev_ptr(),
            gpu_l.ffn_norm.dev_ptr(),
            gpu_l.ffn_norm_bias.as_ref().map(|b| b.dev_ptr()),
            scratch.d_normed.dev_ptr(),
            m_u32,
            d_emb as u32,
            layer.ffn_norm_kind,
        )?;
        match &gpu_l.ffn {
            GpuLayerFfn::DenseSplit { gate, up, down } => {
                launch_linear_batch(
                    dispatcher,
                    stream,
                    gate,
                    scratch.d_normed.dev_ptr(),
                    scratch.d_ffn_gate.dev_ptr(),
                    m,
                    force_fp32,
                )?;
                launch_linear_batch(
                    dispatcher,
                    stream,
                    up,
                    scratch.d_normed.dev_ptr(),
                    scratch.d_ffn_up.dev_ptr(),
                    m,
                    force_fp32,
                )?;
                launch_ffn_activation_gpu(
                    dispatcher,
                    stream,
                    layer.ffn_activation,
                    scratch.d_ffn_gate.dev_ptr(),
                    scratch.d_ffn_up.dev_ptr(),
                    scratch.d_ffn_gate.dev_ptr(),
                    total_ffn,
                    swiglu_clamp,
                )?;
                launch_linear_batch(
                    dispatcher,
                    stream,
                    down,
                    scratch.d_ffn_gate.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                    m,
                    force_fp32,
                )?;
            }
            GpuLayerFfn::DenseFused {
                gate_up,
                down,
                ffn_dim: fd,
            } => {
                // Reuse pre-allocated `scratch.d_ffn_fused_gu` (0 runtime alloc, 0 sync_stream!).
                let fused_ptr = scratch
                    .d_ffn_fused_gu
                    .as_ref()
                    .ok_or("missing pre-allocated d_ffn_fused_gu scratch")?
                    .dev_ptr();
                launch_linear_batch(
                    dispatcher,
                    stream,
                    gate_up,
                    scratch.d_normed.dev_ptr(),
                    fused_ptr,
                    m,
                    force_fp32,
                )?;
                for t in 0..m {
                    let g_ptr = fused_ptr.offset((t * 2 * *fd * 4) as u64);
                    let u_ptr = fused_ptr.offset(((t * 2 + 1) * *fd * 4) as u64);
                    let o_ptr = scratch.d_ffn_gate.dev_ptr().offset((t * *fd * 4) as u64);
                    launch_ffn_activation_gpu(
                        dispatcher,
                        stream,
                        layer.ffn_activation,
                        g_ptr,
                        u_ptr,
                        o_ptr,
                        *fd as u32,
                        swiglu_clamp,
                    )?;
                }
                launch_linear_batch(
                    dispatcher,
                    stream,
                    down,
                    scratch.d_ffn_gate.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                    m,
                    force_fp32,
                )?;
            }
            GpuLayerFfn::MoeResident(ref moe) => {
                execute_gpu_moe_resident_ffn_batch(
                    dispatcher,
                    stream,
                    layer,
                    moe,
                    scratch,
                    d_emb,
                    m,
                    force_fp32,
                )?;
            }
            GpuLayerFfn::MoePool => {
                return Err("execute_gpu_gqa_dense_layer_batch called on MoePool layer".into());
            }
        }

        match layer.post_norm {
            PostNormMode::Sandwich {
                eps, weight_offset, ..
            } => {
                let fpn = gpu_l
                    .ffn_post_norm
                    .as_ref()
                    .ok_or("missing gpu ffn_post_norm")?;
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        fpn.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu batch ffn rmsnorm_residual_f32: {e}"))?;
            }
            PostNormMode::PreNormOnly => {
                dispatcher
                    .smoke_vector_add(
                        stream,
                        scratch.d_residual.dev_ptr(),
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        total_emb,
                    )
                    .map_err(|e| format!("gpu batch ffn residual add: {e}"))?;
            }
        }
    }

    Ok(())
}

/// Executes a 100% GPU-resident fit-in-VRAM MoE FFN layer (`m = 1` decode, `m = 2/4/8` CUDA
/// Graph speculative verify, or `m = 16..=256` prefill) using:
/// `router_w` (`gemv` / `gemm_bf16_mma`) -> `oflo_moe_router_mailbox_v2_f32` (nullable mailbox)
/// -> `oflo_moe_grouped_forward` (`oflo_moe_grouped_gate_up_swiglu` + `oflo_moe_grouped_down_canonical`)
/// + optional GPU shared expert — ZERO host syncs, ZERO D2H/H2D bounces, 100% CUDA Graph capturable!
#[allow(clippy::too_many_arguments)]
unsafe fn execute_gpu_moe_resident_ffn_batch(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    moe: &GpuMoeResidentLayer,
    scratch: &GpuStdScratch,
    d_emb: usize,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    let ms = scratch
        .moe_resident
        .as_ref()
        .ok_or("missing pre-allocated GpuMoeResidentScratch")?;

    // 1. Router projection for all `m` tokens — keep FP32 exact (`force_fp32 = true`) to
    //    preserve exact Top-K expert routing decisions even during BF16 Tensor Core prefill!
    launch_linear_batch(
        dispatcher,
        stream,
        &moe.router_w,
        scratch.d_normed.dev_ptr(),
        ms.d_router_logits.dev_ptr(),
        m,
        true,
    )?;

    // 2. Micro-batched `moe_router_mailbox_v2` + `moe_grouped_forward` in chunks where
    //    `bt * top_k <= MOE_RESIDENT_MAX_HITS (64)` and `bt <= 8`, guaranteeing zero truncation.
    let max_bt = (MOE_RESIDENT_MAX_HITS / (moe.top_k as usize).max(1))
        .clamp(1, MOE_RESIDENT_MAX_BATCH);
    let bias_ptr = moe
        .router_bias
        .as_ref()
        .map_or(CudaDevicePtr::null(), |b| b.dev_ptr());
    let mut t0 = 0usize;
    while t0 < m {
        let bt = (m - t0).min(max_bt);
        let router_ptr = ms
            .d_router_logits
            .dev_ptr()
            .offset((t0 * (moe.n_experts as usize) * 4) as u64);
        let x_ptr = scratch
            .d_normed
            .dev_ptr()
            .offset((t0 * d_emb * 4) as u64);
        let out_ptr = scratch
            .d_proj_out
            .dev_ptr()
            .offset((t0 * d_emb * 4) as u64);

        dispatcher
            .moe_router_mailbox_v2(
                stream,
                router_ptr,
                bias_ptr,
                moe.cache_dir.dev_ptr(),
                x_ptr,
                CudaDevicePtr::null(),
                ms.d_hit_expert_ids.dev_ptr(),
                ms.d_hit_slot_ids.dev_ptr(),
                ms.d_hit_token_masks.dev_ptr(),
                ms.d_hit_weights.dev_ptr(),
                ms.d_hit_count.dev_ptr(),
                CudaDevicePtr::null(),
                layer.layer_idx as u32,
                bt as u32,
                d_emb as u32,
                moe.n_experts,
                moe.top_k,
                moe.gating_func_code,
                moe.n_groups,
                moe.topk_groups,
                moe.norm_topk_prob,
                moe.routed_scaling_factor,
                1,
            )
            .map_err(|e| format!("gpu moe_resident router_mailbox_v2: {e}"))?;

        let desc = OfloMoeExpertDesc {
            gate_up_down_base_ptr: moe.expert_slab_buf.dev_ptr().as_raw(),
            expert_slot_stride: moe.expert_slot_stride,
            gate_offset: 0,
            up_offset: moe.up_offset,
            down_offset: moe.down_offset,
            x_ptr: x_ptr.as_raw(),
            out_ptr: out_ptr.as_raw(),
            hit_expert_ids_ptr: ms.d_hit_expert_ids.dev_ptr().as_raw(),
            hit_slot_ids_ptr: ms.d_hit_slot_ids.dev_ptr().as_raw(),
            hit_token_masks_ptr: ms.d_hit_token_masks.dev_ptr().as_raw(),
            hit_weights_ptr: ms.d_hit_weights.dev_ptr().as_raw(),
            hit_count_ptr: ms.d_hit_count.dev_ptr().as_raw(),
            scratch_mid_ptr: ms.d_moe_mid.dev_ptr().as_raw(),
            batch_tokens: bt as u32,
            hidden_dim: d_emb as u32,
            ffn_dim: moe.expert_dim,
            max_hits: ((bt * (moe.top_k as usize)).min(MOE_RESIDENT_MAX_HITS)) as u32,
            gate_up_quant: moe.gate_up_quant as u16,
            down_quant: moe.down_quant as u16,
            weight_layout: moe.weight_layout as u8,
            _pad: [0; 3],
        };
        dispatcher
            .moe_grouped_forward(stream, desc)
            .map_err(|e| format!("gpu moe_resident grouped_forward: {e}"))?;

        t0 += bt;
    }

    // 3. Optional GPU-resident shared expert (added directly into `d_proj_out` on GPU).
    if let Some(ref sh) = moe.shared {
        launch_linear_batch(
            dispatcher,
            stream,
            &sh.gate,
            scratch.d_normed.dev_ptr(),
            scratch.d_ffn_gate.dev_ptr(),
            m,
            force_fp32,
        )?;
        launch_linear_batch(
            dispatcher,
            stream,
            &sh.up,
            scratch.d_normed.dev_ptr(),
            scratch.d_ffn_up.dev_ptr(),
            m,
            force_fp32,
        )?;
        launch_ffn_activation_gpu(
            dispatcher,
            stream,
            layer.ffn_activation,
            scratch.d_ffn_gate.dev_ptr(),
            scratch.d_ffn_up.dev_ptr(),
            scratch.d_ffn_gate.dev_ptr(),
            (m * sh.shared_dim) as u32,
            sh.swiglu_clamp,
        )?;
        launch_linear_batch(
            dispatcher,
            stream,
            &sh.down,
            scratch.d_ffn_gate.dev_ptr(),
            ms.d_shexp_out.dev_ptr(),
            m,
            force_fp32,
        )?;
        dispatcher
            .smoke_vector_add(
                stream,
                scratch.d_proj_out.dev_ptr(),
                ms.d_shexp_out.dev_ptr(),
                scratch.d_proj_out.dev_ptr(),
                (m * d_emb) as u32,
            )
            .map_err(|e| format!("gpu moe_resident shared add: {e}"))?;
    }

    Ok(())
}

/// Streams a RAM-resident overflow GQA+Dense layer through the GPU once per `m`-token chunk
/// using the 2-slot double-buffered async [`DenseLayerStreamRing`], overlapping `dma_stream`
/// H2D uploads with compute `stream` GEMM/GEMV via GPU `CudaEvent`s (zero per-matrix host
/// `sync_stream`!) while keeping `cpu_kv` (`LayerKvState::Gqa`) bit-coherent.
#[allow(clippy::too_many_arguments)]
fn execute_streamed_gqa_dense_layer_batch<W: CpuTypedWeightReader>(
    ctx: &CudaContext,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &ValidatedLayerContract,
    weights: &W,
    cpu_kv: &mut LayerKvState,
    staging: &mut DenseLayerStreamRing,
    scratch: &GpuStdScratch,
    d_emb: usize,
    start_pos: usize,
    m: usize,
    force_fp32: bool,
) -> Result<(), String> {
    let ValidatedMixer::Gqa(g) = &layer.mixer else {
        return Err("expected GQA mixer".into());
    };
    let ValidatedFfn::Dense {
        binding:
            DenseFfnBinding::Split {
                gate: fg_id,
                up: fu_id,
                down: fd_id,
                ffn_dim,
            },
        swiglu_clamp,
    } = &layer.ffn
    else {
        return Err("expected Dense Split FFN".into());
    };
    if (start_pos + m - 1) / PAGE_TOKENS >= staging.max_pages {
        return Err("GPU streamed KV cache page overflow".into());
    }

    let upload_1d_tmp = |id: TensorId,
                         len: usize,
                         dst: &CudaDeviceBuffer,
                         host_tmp: &mut [f32]|
     -> Result<(), String> {
        weights.read_1d_f32(id, &mut host_tmp[..len])?;
        let bytes = unsafe { std::slice::from_raw_parts(host_tmp.as_ptr() as *const u8, len * 4) };
        memcpy_h2d_sync(ctx, dst.dev_ptr(), bytes)
    };

    // Streams a single weight matrix through the 2-slot async `DenseLayerStreamRing` using
    // GPU-event-only synchronization (`dma_stream` || compute `stream`, zero host `sync_stream`).
    let stream_linear_ring = |ring: &mut DenseLayerStreamRing,
                              id: TensorId,
                              a_ptr: CudaDevicePtr,
                              c_ptr: CudaDevicePtr|
     -> Result<(), String> {
        let Some((bytes, rows, cols, quant, layout)) = weights.load_2d_raw_for_gpu(id)? else {
            return Err("load_2d_raw_for_gpu unavailable for streamed prefill".into());
        };
        let slot = ring.take_next_slot();
        if !ring.has_double_buffer() && ring.dma_stream.is_none() {
            sync_stream(ctx, stream)?;
        }
        let dev_ptr = ring.enqueue_h2d_slot(ctx, slot, bytes)?;
        ring.compute_wait_h2d(ctx, stream, slot)?;
        let oflo_q = OfloQuantFormat::from(quant);
        let oflo_l = to_oflo_layout(layout);
        let use_iq = is_iq_lut_quant(quant)
            && KernelDispatcher::gemv_iq_supports_cols(cols as u32);
        unsafe {
            launch_linear_raw(
                dispatcher,
                stream,
                dev_ptr.as_raw(),
                rows as u32,
                cols as u32,
                oflo_q,
                oflo_l,
                use_iq,
                a_ptr,
                c_ptr,
                m,
                force_fp32,
            )?;
        }
        ring.record_compute_done(ctx, stream, slot)
    };

    // Streams a sequence of independent weight projections (e.g. Q, K, V or Gate, Up) with
    // lookahead H2D prefetch into the alternate ring slot so PCIe DMA overlaps GPU compute!
    let stream_linear_pipelined = |ring: &mut DenseLayerStreamRing,
                                   ops: &[(TensorId, CudaDevicePtr, CudaDevicePtr)]|
     -> Result<(), String> {
        if !ring.has_double_buffer() || ops.len() < 2 {
            for &(id, a_ptr, c_ptr) in ops {
                stream_linear_ring(ring, id, a_ptr, c_ptr)?;
            }
            return Ok(());
        }
        // Load & enqueue op[0] into slot A, then enqueue op[i+1] into slot B BEFORE launching
        // op[i] so `dma_stream` transfers op[i+1] while compute `stream` executes op[i]!
        struct Prepared {
            slot: usize,
            dev_ptr: CudaDevicePtr,
            rows: u32,
            cols: u32,
            quant: OfloQuantFormat,
            layout: OfloWeightLayout,
            use_iq: bool,
            a_ptr: CudaDevicePtr,
            c_ptr: CudaDevicePtr,
        }
        let load_and_enqueue =
            |ring: &mut DenseLayerStreamRing,
             id: TensorId,
             a_ptr: CudaDevicePtr,
             c_ptr: CudaDevicePtr|
             -> Result<Prepared, String> {
                let Some((bytes, rows, cols, quant, layout)) = weights.load_2d_raw_for_gpu(id)?
                else {
                    return Err("load_2d_raw_for_gpu unavailable for streamed prefill".into());
                };
                let slot = ring.take_next_slot();
                let dev_ptr = ring.enqueue_h2d_slot(ctx, slot, bytes)?;
                Ok(Prepared {
                    slot,
                    dev_ptr,
                    rows: rows as u32,
                    cols: cols as u32,
                    quant: OfloQuantFormat::from(quant),
                    layout: to_oflo_layout(layout),
                    use_iq: is_iq_lut_quant(quant)
                        && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
                    a_ptr,
                    c_ptr,
                })
            };

        let mut cur = load_and_enqueue(ring, ops[0].0, ops[0].1, ops[0].2)?;
        for next_op in &ops[1..] {
            let next = load_and_enqueue(ring, next_op.0, next_op.1, next_op.2)?;
            ring.compute_wait_h2d(ctx, stream, cur.slot)?;
            unsafe {
                launch_linear_raw(
                    dispatcher,
                    stream,
                    cur.dev_ptr.as_raw(),
                    cur.rows,
                    cur.cols,
                    cur.quant,
                    cur.layout,
                    cur.use_iq,
                    cur.a_ptr,
                    cur.c_ptr,
                    m,
                    force_fp32,
                )?;
            }
            ring.record_compute_done(ctx, stream, cur.slot)?;
            cur = next;
        }
        ring.compute_wait_h2d(ctx, stream, cur.slot)?;
        unsafe {
            launch_linear_raw(
                dispatcher,
                stream,
                cur.dev_ptr.as_raw(),
                cur.rows,
                cur.cols,
                cur.quant,
                cur.layout,
                cur.use_iq,
                cur.a_ptr,
                cur.c_ptr,
                m,
                force_fp32,
            )?;
        }
        ring.record_compute_done(ctx, stream, cur.slot)
    };

    let m_u32 = m as u32;
    let total_emb = (m * d_emb) as u32;
    let total_ffn = (m * *ffn_dim) as u32;
    let q_dim = g.n_head * g.key_head_dim;
    let kv_dim = g.n_kv_head * g.key_head_dim;

    // 1. Copy d_hidden -> d_residual, upload attn_norm, Pre-Attention RMSNorm -> d_normed
    sync_stream(ctx, stream)?;
    upload_1d_tmp(layer.attn_norm, d_emb, &staging.d_norm_tmp, &mut staging.host_1d_tmp)?;
    memcpy_d2d_async(
        ctx,
        scratch.d_residual.dev_ptr(),
        scratch.d_hidden.dev_ptr(),
        m * d_emb * 4,
        stream,
    )?;
    unsafe {
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                staging.d_norm_tmp.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                m_u32,
                d_emb as u32,
                layer.attn_norm_spec.eps,
                layer.attn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu streamed attn rmsnorm: {e}"))?;
    }

    // 2. Q / K / V double-buffered async streamed batched linear (H2D || compute overlap!)
    stream_linear_pipelined(
        staging,
        &[
            (g.q, scratch.d_normed.dev_ptr(), scratch.d_q.dev_ptr()),
            (g.k, scratch.d_normed.dev_ptr(), scratch.d_k.dev_ptr()),
            (g.v, scratch.d_normed.dev_ptr(), scratch.d_v.dev_ptr()),
        ],
    )?;

    // 3. Upload optional biases/QK-norms and prior CPU KV slice [win_lo..start_pos] if start_pos > 0
    sync_stream(ctx, stream)?;
    let q_bias_ptr = if let Some(id) = g.q_bias {
        upload_1d_tmp(id, q_dim, &staging.d_q_bias_tmp, &mut staging.host_1d_tmp)?;
        staging.d_q_bias_tmp.dev_ptr()
    } else {
        CudaDevicePtr::null()
    };
    let k_bias_ptr = if let Some(id) = g.k_bias {
        upload_1d_tmp(id, kv_dim, &staging.d_k_bias_tmp, &mut staging.host_1d_tmp)?;
        staging.d_k_bias_tmp.dev_ptr()
    } else {
        CudaDevicePtr::null()
    };
    let v_bias_ptr = if let Some(id) = g.v_bias {
        upload_1d_tmp(id, kv_dim, &staging.d_v_bias_tmp, &mut staging.host_1d_tmp)?;
        staging.d_v_bias_tmp.dev_ptr()
    } else {
        CudaDevicePtr::null()
    };
    let (qk_norm_mode, qk_eps, qk_off, q_norm_ptr, k_norm_ptr) = match g.qk_norm {
        QkNormSpec::None => (
            0u32,
            layer.attn_norm_spec.eps,
            0.0f32,
            CudaDevicePtr::null(),
            CudaDevicePtr::null(),
        ),
        QkNormSpec::WeightedRms {
            q_norm,
            k_norm,
            eps,
            weight_offset,
        } => {
            upload_1d_tmp(
                q_norm,
                g.key_head_dim,
                &staging.d_q_norm_tmp,
                &mut staging.host_1d_tmp,
            )?;
            upload_1d_tmp(
                k_norm,
                g.key_head_dim,
                &staging.d_k_norm_tmp,
                &mut staging.host_1d_tmp,
            )?;
            (
                1u32,
                eps,
                weight_offset,
                staging.d_q_norm_tmp.dev_ptr(),
                staging.d_k_norm_tmp.dev_ptr(),
            )
        }
        QkNormSpec::ParameterFreeL2 { eps } => (
            2u32,
            eps,
            0.0f32,
            CudaDevicePtr::null(),
            CudaDevicePtr::null(),
        ),
    };

    let LayerKvState::Gqa {
        k: cpu_k,
        v: cpu_v,
        k_stride,
        v_stride,
        len: cpu_kv_len,
        ..
    } = cpu_kv
    else {
        return Err("expected LayerKvState::Gqa for streamed layer".into());
    };

    if start_pos > 0 {
        let win_lo = g
            .sliding_window
            .map_or(0, |sw| start_pos.saturating_sub(sw));
        let n_prior = start_pos.saturating_sub(win_lo);
        if n_prior > 0 {
            let n_elems = n_prior * kv_dim;
            let k_src = &cpu_k[win_lo * *k_stride..start_pos * *k_stride];
            let k_bytes = unsafe {
                std::slice::from_raw_parts(k_src.as_ptr() as *const u8, n_elems * 2)
            };
            memcpy_h2d_sync(
                ctx,
                staging
                    .d_tmp_k_cache
                    .dev_ptr()
                    .offset((win_lo * kv_dim * 2) as u64),
                k_bytes,
            )?;

            let v_src = &cpu_v[win_lo * *v_stride..start_pos * *v_stride];
            let v_bytes = unsafe {
                std::slice::from_raw_parts(v_src.as_ptr() as *const u8, n_elems * 2)
            };
            memcpy_h2d_sync(
                ctx,
                staging
                    .d_tmp_v_cache
                    .dev_ptr()
                    .offset((win_lo * kv_dim * 2) as u64),
                v_bytes,
            )?;
        }
    }

    // 4. QK-Norm + Bias + RoPE V2 + Paged FP16 KV Write into d_tmp_k_cache / d_tmp_v_cache
    unsafe {
        dispatcher
            .qk_norm_bias_rope_kv_write_v2(
                stream,
                scratch.d_q.dev_ptr(),
                scratch.d_k.dev_ptr(),
                scratch.d_v.dev_ptr(),
                q_bias_ptr,
                k_bias_ptr,
                v_bias_ptr,
                q_norm_ptr,
                k_norm_ptr,
                staging.d_tmp_k_cache.dev_ptr(),
                staging.d_tmp_v_cache.dev_ptr(),
                CudaDevicePtr::null(),
                CudaDevicePtr::null(),
                scratch.d_page_table.dev_ptr(),
                scratch.d_positions.dev_ptr(),
                m_u32,
                g.n_head as u32,
                g.n_kv_head as u32,
                g.key_head_dim as u32,
                PAGE_TOKENS as u32,
                qk_norm_mode,
                qk_eps,
                qk_off,
                g.rope.to_cuda_params(),
                OfloKvDtype::Fp16 as u8,
            )
            .map_err(|e| format!("gpu streamed qk_norm_bias_rope_kv_write_v2: {e}"))?;

        // 5. FlashAttention-2 Prefill over d_tmp_k_cache / d_tmp_v_cache
        let fa_desc = OfloFlashAttnDesc {
            q_ptr: scratch.d_q.dev_ptr().as_raw(),
            k_cache_ptr: staging.d_tmp_k_cache.dev_ptr().as_raw(),
            v_cache_ptr: staging.d_tmp_v_cache.dev_ptr().as_raw(),
            k_scales_ptr: 0,
            v_scales_ptr: 0,
            page_table_ptr: scratch.d_page_table.dev_ptr().as_raw(),
            out_ptr: scratch.d_attn_ctx.dev_ptr().as_raw(),
            split_partial_o_ptr: scratch.d_split_o.dev_ptr().as_raw(),
            split_partial_lse_ptr: scratch.d_split_lse.dev_ptr().as_raw(),
            q_len: m_u32,
            kv_len: (start_pos + m) as u32,
            start_pos: start_pos as u32,
            n_head: g.n_head as u32,
            n_kv: g.n_kv_head as u32,
            head_dim: g.key_head_dim as u32,
            page_tokens: PAGE_TOKENS as u32,
            n_splits: 1,
            sliding_window: g.sliding_window.unwrap_or(0) as u32,
            scale: g.attn_scale,
            logit_softcap: g.attn_logit_softcap,
            kv_dtype: OfloKvDtype::Fp16 as u8,
            q_is_fp16: 0,
            causal: 1,
            _pad: 0,
        };
        dispatcher
            .flash_attn_prefill(stream, fa_desc)
            .map_err(|e| format!("gpu streamed flash_attn_prefill: {e}"))?;
    }

    // Persist post-QK-norm, post-RoPE FP16 K/V back to CPU KV state so M=1 CPU decode is exact!
    sync_stream(ctx, stream)?;
    let new_kv_elems = m * kv_dim;
    staging.host_kv_f32_tmp.resize(new_kv_elems, 0.0);
    let k_dst_bytes = unsafe {
        std::slice::from_raw_parts_mut(
            staging.host_kv_f32_tmp.as_mut_ptr() as *mut u8,
            new_kv_elems * 4,
        )
    };
    memcpy_d2h_sync(ctx, scratch.d_k.dev_ptr(), k_dst_bytes)?;
    for (dst, &val) in cpu_k[start_pos * *k_stride..(start_pos + m) * *k_stride]
        .iter_mut()
        .zip(staging.host_kv_f32_tmp[..new_kv_elems].iter())
    {
        *dst = oflo_cpu::f32_to_f16(val);
    }

    let v_dst_bytes = unsafe {
        std::slice::from_raw_parts_mut(
            staging.host_kv_f32_tmp.as_mut_ptr() as *mut u8,
            new_kv_elems * 4,
        )
    };
    memcpy_d2h_sync(ctx, scratch.d_v.dev_ptr(), v_dst_bytes)?;
    for (dst, &val) in cpu_v[start_pos * *v_stride..(start_pos + m) * *v_stride]
        .iter_mut()
        .zip(staging.host_kv_f32_tmp[..new_kv_elems].iter())
    {
        *dst = oflo_cpu::f32_to_f16(val);
    }
    *cpu_kv_len = (*cpu_kv_len).max(start_pos + m);

    // 6. Optional separate attn_gate sigmoid multiply BEFORE wo (Muse-Glimmer!)
    if let Some(gate_id) = g.separate_attn_gate {
        stream_linear_ring(
            staging,
            gate_id,
            scratch.d_normed.dev_ptr(),
            scratch.d_attn_gate.dev_ptr(),
        )?;
        unsafe {
            dispatcher
                .attn_gate_sigmoid_f32(
                    stream,
                    scratch.d_attn_ctx.dev_ptr(),
                    scratch.d_attn_gate.dev_ptr(),
                    scratch.d_attn_ctx.dev_ptr(),
                    m_u32,
                    g.n_head as u32,
                    g.key_head_dim as u32,
                    g.key_head_dim as u32,
                    0,
                )
                .map_err(|e| format!("gpu streamed attn_gate_sigmoid_f32: {e}"))?;
        }
    }

    // 7. Output projection wo (+ optional wo_bias)
    stream_linear_ring(
        staging,
        g.wo,
        scratch.d_attn_ctx.dev_ptr(),
        scratch.d_proj_out.dev_ptr(),
    )?;
    if let Some(wb_id) = g.wo_bias {
        sync_stream(ctx, stream)?;
        upload_1d_tmp(wb_id, d_emb, &staging.d_wo_bias_tmp, &mut staging.host_1d_tmp)?;
        for t in 0..m {
            let ptr = scratch.d_proj_out.dev_ptr().offset((t * d_emb * 4) as u64);
            unsafe {
                dispatcher
                    .smoke_vector_add(stream, ptr, staging.d_wo_bias_tmp.dev_ptr(), ptr, d_emb as u32)
                    .map_err(|e| format!("gpu streamed wo_bias add: {e}"))?;
            }
        }
    }

    // 8. Post-attention norm + residual add
    match layer.post_norm {
        PostNormMode::Sandwich {
            attn_post_norm,
            eps,
            weight_offset,
            ..
        } => {
            sync_stream(ctx, stream)?;
            upload_1d_tmp(attn_post_norm, d_emb, &staging.d_norm_tmp, &mut staging.host_1d_tmp)?;
            unsafe {
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        staging.d_norm_tmp.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu streamed attn rmsnorm_residual_f32: {e}"))?;
            }
        }
        PostNormMode::PreNormOnly => unsafe {
            dispatcher
                .smoke_vector_add(
                    stream,
                    scratch.d_residual.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                    scratch.d_hidden.dev_ptr(),
                    total_emb,
                )
                .map_err(|e| format!("gpu streamed attn residual add: {e}"))?;
        },
    }

    // 9. Pre-FFN RMSNorm + Dense SwiGLU + Post-FFN norm/residual
    sync_stream(ctx, stream)?;
    upload_1d_tmp(layer.ffn_norm, d_emb, &staging.d_norm_tmp, &mut staging.host_1d_tmp)?;
    memcpy_d2d_async(
        ctx,
        scratch.d_residual.dev_ptr(),
        scratch.d_hidden.dev_ptr(),
        m * d_emb * 4,
        stream,
    )?;
    unsafe {
        dispatcher
            .rmsnorm_f32(
                stream,
                scratch.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                staging.d_norm_tmp.dev_ptr(),
                scratch.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                m_u32,
                d_emb as u32,
                layer.ffn_norm_spec.eps,
                layer.ffn_norm_spec.weight_offset,
            )
            .map_err(|e| format!("gpu streamed ffn rmsnorm: {e}"))?;
    }
    stream_linear_pipelined(
        staging,
        &[
            (*fg_id, scratch.d_normed.dev_ptr(), scratch.d_ffn_gate.dev_ptr()),
            (*fu_id, scratch.d_normed.dev_ptr(), scratch.d_ffn_up.dev_ptr()),
        ],
    )?;
    unsafe {
        dispatcher
            .swiglu_clamp_f32(
                stream,
                scratch.d_ffn_gate.dev_ptr(),
                scratch.d_ffn_up.dev_ptr(),
                scratch.d_ffn_gate.dev_ptr(),
                total_ffn,
                *swiglu_clamp,
            )
            .map_err(|e| format!("gpu streamed swiglu_clamp_f32: {e}"))?;
    }
    stream_linear_ring(
        staging,
        *fd_id,
        scratch.d_ffn_gate.dev_ptr(),
        scratch.d_proj_out.dev_ptr(),
    )?;
    staging.drain_dma_host_refs();

    match layer.post_norm {
        PostNormMode::Sandwich {
            ffn_post_norm,
            eps,
            weight_offset,
            ..
        } => {
            sync_stream(ctx, stream)?;
            upload_1d_tmp(ffn_post_norm, d_emb, &staging.d_norm_tmp, &mut staging.host_1d_tmp)?;
            unsafe {
                dispatcher
                    .rmsnorm_residual_f32(
                        stream,
                        scratch.d_proj_out.dev_ptr(),
                        scratch.d_residual.dev_ptr(),
                        staging.d_norm_tmp.dev_ptr(),
                        scratch.d_hidden.dev_ptr(),
                        m_u32,
                        d_emb as u32,
                        eps,
                        weight_offset,
                    )
                    .map_err(|e| format!("gpu streamed ffn rmsnorm_residual_f32: {e}"))?;
            }
        }
        PostNormMode::PreNormOnly => unsafe {
            dispatcher
                .smoke_vector_add(
                    stream,
                    scratch.d_residual.dev_ptr(),
                    scratch.d_proj_out.dev_ptr(),
                    scratch.d_hidden.dev_ptr(),
                    total_emb,
                )
                .map_err(|e| format!("gpu streamed ffn residual add: {e}"))?;
        },
    }

    Ok(())
}
