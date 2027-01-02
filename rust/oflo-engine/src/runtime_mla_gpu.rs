//! Plan-specialized Blackwell/Ada/Ampere GPU+Hybrid runtime for DeepSeek-V2/V3 (absorbed MLA +
//! quantized 3D `W_UK`/`W_UV` + `sm_120` MLA/CSA2 kernels) and DeepSeek-V4.1 (lagged 4-stream
//! mHC Sinkhorn-20 + 512-dim K==V + offset-448 Normal/YaRN RoPE + inverse RoPE + ratio-2
//! compressed KV + ReLU Lightning Indexer + Engram + `sqrt_softplus` + `swiglu_clamp=10.0`).
//!
//! Strictly guards every GDDR7 allocation through `try_reserve_vram` (`WddmVramBudget`),
//! reserving KV caches and GPU scratch workspaces BEFORE preloading static/3D/MoE weights so
//! WDDM non-local spill stays `0.0 MiB` on consumer Blackwell cards (RTX 5080 16 GiB).

use crate::arch::deepseek41::{
    dsv41_compress_kv_group_f32, dsv41_engram_apply_f32, dsv41_hc_init, dsv41_hc_mix_f32,
    dsv41_hc_post_f32, dsv41_hc_pre_f32, dsv41_lightning_indexer_select_parallel_f32,
    dsv41_mqa_sinks_and_derope_parallel_f32,
};
use crate::arch::{
    apply_rope_f32, rms_norm_offset_f32, rms_norm_unweighted_f32,
    route_moe_canonical_with_scratch_f32, sigmoid_f32, MoeGatingFunc,
};
use crate::contract::{
    ExpertStorageBinding, FfnActivationKind, MlaKvUpBinding, MlaQueryBinding, TensorId,
    ValidatedFfn, ValidatedLayerContract, ValidatedMixer, ValidatedModelContract,
};
use crate::dsv41_gpu_trunk::{Dsv41GpuDeviceBuffers, Dsv41GpuMatrixRef};
use crate::gpu_moe_pool::{GpuMoeExpertPool, GpuMoeSliceLoader};
use crate::http_server::EngineTelemetry;
use crate::parity_tap::{emit_parity_tap, ParityStage, ParityTapSink};
use crate::remote_moe::{RemoteExpertUploadRef, RemoteMoeBatchExec, RemoteMoePool};
use crate::runtime_cpu_typed::{
    apply_ffn_activation_f32, forward_contract_layer_range, forward_dsv41_trunk,
    forward_dsv41_trunk_batch, forward_standard_layer, lm_head_typed, CpuTypedScratch,
    CpuTypedState, CpuTypedWeightReader, LayerKvState,
};
use crate::runtime_std_gpu::{GpuPreloadSource, LoadedMatrix2d};
use oflo_cpu::WeightLayout;
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaDevicePtr, CudaEvent, CudaStream, CudaStreamHandle,
    KernelDispatcher, OfloActivationDtype, OfloGemvDesc, OfloMlaHeadProjDesc, OfloQuantFormat,
    OfloWeightLayout, PinnedHostBuffer,
};
use oflo_tensor::QuantFormat;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

/// Preloaded quantized 3D weight matrix (`[ne0, ne1, n_head]`) for zero-expansion MLA head projections.
struct GpuMla3dWeight {
    buf: CudaDeviceBuffer,
    head_stride_bytes: u64,
    quant: OfloQuantFormat,
    transposed: u8,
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
fn memcpy_d2h_async(
    ctx: &CudaContext,
    dst: &mut [u8],
    src: CudaDevicePtr,
    stream: CudaStreamHandle,
) -> Result<(), String> {
    if dst.is_empty() {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemcpyDtoHAsync_v2", unsafe {
            (ctx.driver().cu_memcpy_dtoh_async_v2)(
                dst.as_mut_ptr() as *mut c_void,
                src.as_raw(),
                dst.len(),
                stream.as_raw(),
            )
        })
        .map_err(|e| format!("cuMemcpyDtoHAsync_v2: {e}"))
}

#[inline]
fn sync_cuda_stream(ctx: &CudaContext, stream: CudaStreamHandle) -> Result<(), String> {
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuStreamSynchronize", unsafe {
            (ctx.driver().cu_stream_synchronize)(stream.as_raw())
        })
        .map_err(|e| format!("cuStreamSynchronize: {e}"))
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn launch_dsv41_ffn_activation_gpu(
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
        FfnActivationKind::SwiGlu => dispatcher
            .swiglu_clamp_f32(stream, gate_ptr, up_ptr, out_ptr, total_elems, swiglu_clamp)
            .map_err(|e| format!("dsv41 moe swiglu_clamp_f32: {e}")),
        FfnActivationKind::Silu => dispatcher
            .swiglu_clamp_f32(stream, gate_ptr, up_ptr, out_ptr, total_elems, 0.0)
            .map_err(|e| format!("dsv41 moe silu swiglu_clamp_f32: {e}")),
        FfnActivationKind::GeGlu => dispatcher
            .geglu_f32(stream, gate_ptr, up_ptr, out_ptr, total_elems)
            .map_err(|e| format!("dsv41 moe geglu_f32: {e}")),
        FfnActivationKind::Gelu => dispatcher
            .gelu_tanh_f32(stream, gate_ptr, out_ptr, total_elems)
            .map_err(|e| format!("dsv41 moe gelu_tanh_f32: {e}")),
    }
}

/// Preloaded 2D weight matrix in GDDR7 VRAM.
pub(crate) struct GpuMla2dWeight {
    pub(crate) buf: CudaDeviceBuffer,
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) quant: OfloQuantFormat,
    pub(crate) layout: OfloWeightLayout,
    pub(crate) use_iq_gemv: bool,
    pub(crate) hits: u32,
}

impl GpuMla2dWeight {
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn dev_ptr(&self) -> CudaDevicePtr {
        self.buf.dev_ptr()
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn rows(&self) -> u32 {
        self.rows
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn cols(&self) -> u32 {
        self.cols
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn quant(&self) -> OfloQuantFormat {
        self.quant
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn layout(&self) -> OfloWeightLayout {
        self.layout
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn use_iq_gemv(&self) -> bool {
        self.use_iq_gemv
    }

    #[inline]
    pub(crate) fn as_matrix_ref(&self) -> Dsv41GpuMatrixRef {
        Dsv41GpuMatrixRef::new(
            self.buf.dev_ptr(),
            self.rows,
            self.cols,
            self.quant,
            self.layout,
            self.use_iq_gemv,
        )
    }

    #[inline]
    pub(crate) fn gemv_desc(
        &self,
        x_ptr: CudaDevicePtr,
        y_ptr: CudaDevicePtr,
        accumulate: u8,
        scale: f32,
    ) -> OfloGemvDesc {
        OfloGemvDesc {
            weight_ptr: self.buf.dev_ptr().as_raw(),
            x_ptr: x_ptr.as_raw(),
            y_ptr: y_ptr.as_raw(),
            rows: self.rows,
            cols: self.cols,
            quant_format: self.quant as u16,
            weight_layout: self.layout as u8,
            x_dtype: OfloActivationDtype::F32 as u8,
            y_dtype: OfloActivationDtype::F32 as u8,
            accumulate,
            _pad: 0,
            scale,
            _pad2: 0,
        }
    }

    #[inline]
    pub(crate) unsafe fn launch_gemv(
        &self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        x_ptr: CudaDevicePtr,
        y_ptr: CudaDevicePtr,
        accumulate: u8,
        scale: f32,
    ) -> Result<(), String> {
        let desc = self.gemv_desc(x_ptr, y_ptr, accumulate, scale);
        let res = if self.use_iq_gemv && KernelDispatcher::gemv_iq_supports_cols(self.cols) {
            dispatcher.gemv_iq(stream, desc)
        } else {
            dispatcher.gemv(stream, desc)
        };
        res.map_err(|e| format!("gpu_mla_2d gemv: {e}"))
    }
}

#[inline]
fn is_iq_quant(q: QuantFormat) -> bool {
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

/// `'static` cloneable slice loader callback for asynchronous background MoE warming.
pub type BgMlaSliceLoader =
    Arc<dyn Fn(TensorId, usize, usize) -> Result<LoadedMatrix2d, String> + Send + Sync>;

struct BgWarmSlice {
    key: (TensorId, usize),
    bytes: Arc<Vec<u8>>,
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
}

/// Per-layer GPU-resident absorbed MLA weights + compressed latent KV cache (`c_KV || k_pe`).
struct GpuMlaLayer {
    attn_norm: CudaDeviceBuffer,
    q_a: Option<GpuMla2dWeight>,
    q_a_norm: Option<CudaDeviceBuffer>,
    q_b: GpuMla2dWeight,
    kv_a_mqa: GpuMla2dWeight,
    kv_a_norm: CudaDeviceBuffer,
    w_uk: GpuMla3dWeight,
    w_uv: GpuMla3dWeight,
    wo: GpuMla2dWeight,
    /// Flat FP32 compressed latent cache `[max_seq_len, kv_lora_rank]` + `[max_seq_len, rope_dim]`.
    c_kv_cache: CudaDeviceBuffer,
    k_pe_cache: CudaDeviceBuffer,
}

/// Reusable GPU scratch workspace for absorbed MLA & DeepSeek-V4.1 GPU kernels.
struct GpuMlaScratch {
    d_hidden: CudaDeviceBuffer,
    d_normed: CudaDeviceBuffer,
    d_q_latent: CudaDeviceBuffer,
    d_q_full: CudaDeviceBuffer,
    d_q_nope: CudaDeviceBuffer,
    d_q_abs: CudaDeviceBuffer,
    d_q_pe: CudaDeviceBuffer,
    d_kv_a: CudaDeviceBuffer,
    d_c_kv: CudaDeviceBuffer,
    d_k_pe: CudaDeviceBuffer,
    d_latent_ctx: CudaDeviceBuffer,
    d_attn_v: CudaDeviceBuffer,
    d_proj_out: CudaDeviceBuffer,
    d_positions: CudaDeviceBuffer,
}

/// Optional 3D weight preload trait extending [`GpuPreloadSource`] for `attn_k_b`/`attn_v_b`,
/// grouped `wo_a` slices, and routed MoE expert slices `(gate, up, down)`.
pub trait GpuMlaPreloadSource: GpuPreloadSource {
    fn load_3d_raw_bytes(&self, id: TensorId) -> Result<(Arc<Vec<u8>>, usize, QuantFormat), String>;

    #[allow(clippy::type_complexity)]
    fn load_3d_slice_bytes(
        &self,
        _id: TensorId,
        _slice_idx: usize,
        _expected_rows: usize,
    ) -> Result<(Arc<Vec<u8>>, usize, usize, QuantFormat, WeightLayout), String> {
        Err("load_3d_slice_bytes unsupported".to_string())
    }

    /// Zero-bounce borrowed 3D slice access reusing caller-owned `scratch_bytes` to avoid
    /// per-miss `Vec<u8>` heap allocation on hot MoE admission paths.
    fn with_3d_slice_bytes<R>(
        &self,
        id: TensorId,
        slice_idx: usize,
        expected_rows: usize,
        _scratch_bytes: &mut Vec<u8>,
        f: impl FnOnce(&[u8], usize, usize, QuantFormat, WeightLayout) -> R,
    ) -> Result<R, String> {
        let (bytes, rows, cols, quant, layout) =
            self.load_3d_slice_bytes(id, slice_idx, expected_rows)?;
        Ok(f(&bytes, rows, cols, quant, layout))
    }

    /// Optional metadata-only exact byte size of one MoE slice (`0 ms`, `0` disk I/O),
    /// enabling accurate mixed-quant VRAM slot pre-reservation (e.g. Unsloth Dynamic `UD-IQ1_S`).
    fn moe_slice_byte_len(&self, _id: TensorId, _expected_rows: usize) -> Option<usize> {
        None
    }

    /// Optional `'static` loader handle enabling asynchronous background MoE warming off the
    /// boot critical path (replaces the legacy synchronous `10.0s` preload stall).
    fn clone_bg_warm_loader(&self) -> Option<BgMlaSliceLoader> {
        None
    }

    fn evict_host_3d_slice(&self, _id: TensorId, _slice_idx: usize) {}
}

/// Maximum concurrent non-blocking async H2D MoE slice uploads in flight on `bg_copy_stream`
/// (6 slots = 2 complete `(gate, up, down)` triples streaming concurrently across PCIe DMA).
const MAX_ASYNC_UPLOAD_SLOTS: usize = 6;

/// Maximum simultaneous GPU expert output slots reserved for overlapped hybrid MoE execution
/// (up to 16 routed experts + 1 shared expert, merged in exact canonical ascending FP32 order).
const MAX_OVERLAP_GPU_SLOTS: usize = 17;

/// Outcome of attempting to admit a MoE expert weight slice into [`GpuMoeSlicePool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdmitOutcome {
    /// Already resident in GDDR7 VRAM (ready for immediate GPU compute).
    AlreadyResident,
    /// Already uploading asynchronously on `bg_copy_stream`.
    AlreadyInFlight,
    /// Enqueued non-blocking async H2D copy on `bg_copy_stream`; compute current token on CPU.
    EnqueuedAsync { bytes: usize },
    /// Synchronously uploaded (only when no async copy stream is available); immediately resident.
    AdmittedSync { bytes: usize },
    /// Deferred because all async staging slots are currently busy (`0` stream blocking).
    DeferredBusy,
    /// Rejected (capacity 0, no free slot & not hotter than sampled LFU victims, or copy error).
    Rejected,
}

/// Summary of completed async H2D uploads committed by [`GpuMoeSlicePool::poll_async_uploads`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct AsyncUploadCompletions {
    pub(crate) total: usize,
    pub(crate) bg_warm: usize,
    pub(crate) live_lfu: usize,
}

struct AsyncStagingSlot {
    pinned: Option<PinnedHostBuffer>,
    fallback_host: Vec<u8>,
    in_use: bool,
}

struct InFlightSliceUpload {
    key: (TensorId, usize),
    buf: CudaDeviceBuffer,
    rows: u32,
    cols: u32,
    quant: OfloQuantFormat,
    layout: OfloWeightLayout,
    use_iq_gemv: bool,
    initial_hits: u32,
    from_bg_warm: bool,
    staging_slot_idx: usize,
    done_event: CudaEvent,
    /// Optional GPU-side compute dependency event kept alive until this evicted-slot upload finishes.
    _dep_event: Option<CudaEvent>,
}

/// Dynamic frequency-aware (2-hit LFU) GDDR7 VRAM pool for routed MoE expert slices (`0.0 MiB`
/// WDDM spill). Never evicts a hotter resident expert for a 1-hit cold expert; cold experts
/// execute on AVX-512 CPU from Tier-2 DDR5 RAM instead of thrashing PCIe.
///
/// Uses a dedicated non-blocking async CUDA copy stream (`bg_copy_stream`) + pinned host
/// staging buffers + `CudaEvent` completion polling (`cuEventQuery`) so neither background
/// warming nor live LFU promotion ever stalls the active decode compute stream.
pub(crate) struct GpuMoeSlicePool {
    ctx: Option<Arc<CudaContext>>,
    pub(crate) entries: HashMap<(TensorId, usize), GpuMla2dWeight>,
    order: VecDeque<(TensorId, usize)>,
    hit_counts: HashMap<(TensorId, usize), u32>,
    pub(crate) free_slots: Vec<CudaDeviceBuffer>,
    pub(crate) max_entries: usize,
    /// Dedicated non-blocking async CUDA copy stream for background warming & live LFU promotion.
    bg_copy_stream: Option<CudaStream>,
    /// Pre-allocated pinned host staging buffers (`MAX_ASYNC_UPLOAD_SLOTS`, `0.0 MiB` VRAM).
    staging_slots: Vec<AsyncStagingSlot>,
    /// Non-blocking H2D slice transfers currently executing on `bg_copy_stream`.
    in_flight: Vec<InFlightSliceUpload>,
}

impl Drop for GpuMoeSlicePool {
    fn drop(&mut self) {
        self.sync_async_uploads();
    }
}

impl GpuMoeSlicePool {
    pub(crate) fn empty() -> Self {
        Self {
            ctx: None,
            entries: HashMap::new(),
            order: VecDeque::new(),
            hit_counts: HashMap::new(),
            free_slots: Vec::new(),
            max_entries: 0,
            bg_copy_stream: None,
            staging_slots: Vec::new(),
            in_flight: Vec::new(),
        }
    }

    /// Initializes the dedicated non-blocking async copy stream and pinned host staging slots
    /// (`0.0 MiB` VRAM / WDDM spill) for smooth background warming and non-blocking live LFU promotion.
    pub(crate) fn init_async_copy(&mut self, ctx: Arc<CudaContext>, sample_slice_bytes: usize) {
        self.ctx = Some(Arc::clone(&ctx));
        if self.bg_copy_stream.is_some() {
            return;
        }
        let Ok(stream) = CudaStream::new(Arc::clone(&ctx)) else {
            return;
        };
        let mut slots = Vec::with_capacity(MAX_ASYNC_UPLOAD_SLOTS);
        for _ in 0..MAX_ASYNC_UPLOAD_SLOTS {
            let pinned = if sample_slice_bytes > 0 {
                PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), sample_slice_bytes).ok()
            } else {
                None
            };
            slots.push(AsyncStagingSlot {
                pinned,
                fallback_host: Vec::new(),
                in_use: false,
            });
        }
        self.bg_copy_stream = Some(stream);
        self.staging_slots = slots;
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.max_entries
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn resident_len(&self) -> usize {
        self.entries.len()
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn free_slot_count(&self) -> usize {
        self.free_slots.len()
    }

    #[inline]
    pub(crate) fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    #[inline]
    pub(crate) fn has_pending_async_uploads(&self) -> bool {
        !self.in_flight.is_empty()
    }

    #[inline]
    pub(crate) fn has_async_copy_stream(&self) -> bool {
        self.bg_copy_stream.is_some()
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn bg_copy_stream(&self) -> Option<&CudaStream> {
        self.bg_copy_stream.as_ref()
    }

    #[inline]
    pub(crate) fn has_free_staging_slot(&self) -> bool {
        self.staging_slots.iter().any(|s| !s.in_use)
    }

    #[inline]
    pub(crate) fn contains(&self, key: &(TensorId, usize)) -> bool {
        self.entries.contains_key(key)
    }

    #[inline]
    pub(crate) fn is_in_flight(&self, key: &(TensorId, usize)) -> bool {
        self.in_flight.iter().any(|u| &u.key == key)
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn get(&self, key: &(TensorId, usize)) -> Option<&GpuMla2dWeight> {
        self.entries.get(key)
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn get_mut(&mut self, key: &(TensorId, usize)) -> Option<&mut GpuMla2dWeight> {
        self.entries.get_mut(key)
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_expert_triple_resident(
        &self,
        gate: TensorId,
        up: TensorId,
        down: TensorId,
        eid: usize,
    ) -> bool {
        self.entries.contains_key(&(gate, eid))
            && self.entries.contains_key(&(up, eid))
            && self.entries.contains_key(&(down, eid))
    }

    #[inline]
    pub(crate) fn record_access(&mut self, key: (TensorId, usize)) -> u32 {
        let c = self.hit_counts.entry(key).or_insert(0);
        *c = c.saturating_add(1);
        *c
    }

    /// Non-blocking `cuEventQuery` poll: commits every completed async H2D upload into
    /// `self.entries` and releases its pinned host staging slot with `0` stream blocking.
    pub(crate) fn poll_async_uploads(&mut self) -> AsyncUploadCompletions {
        let mut completions = AsyncUploadCompletions::default();
        if self.in_flight.is_empty() {
            return completions;
        }
        let mut idx = 0usize;
        while idx < self.in_flight.len() {
            match self.in_flight[idx].done_event.is_complete() {
                Ok(true) => {
                    let item = self.in_flight.swap_remove(idx);
                    if let Some(slot) = self.staging_slots.get_mut(item.staging_slot_idx) {
                        slot.in_use = false;
                    }
                    match self.entries.entry(item.key) {
                        std::collections::hash_map::Entry::Occupied(_) => {
                            self.free_slots.push(item.buf);
                        }
                        std::collections::hash_map::Entry::Vacant(slot_entry) => {
                            slot_entry.insert(GpuMla2dWeight {
                                buf: item.buf,
                                rows: item.rows,
                                cols: item.cols,
                                quant: item.quant,
                                layout: item.layout,
                                use_iq_gemv: item.use_iq_gemv,
                                hits: item.initial_hits,
                            });
                            self.order.push_back(item.key);
                            completions.total += 1;
                            if item.from_bg_warm {
                                completions.bg_warm += 1;
                            } else {
                                completions.live_lfu += 1;
                            }
                        }
                    }
                }
                Ok(false) => {
                    idx += 1;
                }
                Err(_) => {
                    let item = self.in_flight.swap_remove(idx);
                    if let Some(slot) = self.staging_slots.get_mut(item.staging_slot_idx) {
                        slot.in_use = false;
                    }
                    self.free_slots.push(item.buf);
                }
            }
        }
        completions
    }

    /// Synchronizes any pending async H2D transfers before teardown so GPU DMA never accesses
    /// freed pinned host or device memory. Never called on the active decode hot path.
    pub(crate) fn sync_async_uploads(&mut self) {
        if self.in_flight.is_empty() {
            return;
        }
        if let Some(ref copy_stream) = self.bg_copy_stream {
            let _ = copy_stream.synchronize();
        }
        for item in self.in_flight.drain(..) {
            if let Some(slot) = self.staging_slots.get_mut(item.staging_slot_idx) {
                slot.in_use = false;
            }
            self.free_slots.push(item.buf);
        }
    }

    /// Elastic GDDR7 VRAM reclamation: syncs pending async copy stream, frees unused `free_slots`
    /// first, then evicts coldest (lowest-hit) resident MoE slices down to `min_keep_entries` so
    /// CUDA immediately hands freed VRAM back to Windows/background apps and prevents WDDM spill.
    pub(crate) fn shrink_vram_bytes(
        &mut self,
        target_release_bytes: u64,
        min_keep_entries: usize,
    ) -> u64 {
        if target_release_bytes == 0 {
            return 0;
        }
        self.sync_async_uploads();
        let mut released = 0u64;
        while released < target_release_bytes {
            let Some(buf) = self.free_slots.pop() else {
                break;
            };
            released = released.saturating_add(buf.len() as u64);
            drop(buf);
        }
        if released < target_release_bytes && self.entries.len() > min_keep_entries {
            // Evict lowest-hit-count (coldest) slices first so hot experts stay warm!
            let mut ranked: Vec<((TensorId, usize), u32)> = self
                .entries
                .iter()
                .map(|(k, w)| (*k, self.hit_counts.get(k).copied().unwrap_or(w.hits)))
                .collect();
            ranked.sort_by_key(|&(_, h)| h);
            let mut evicted_keys: std::collections::HashSet<(TensorId, usize)> =
                std::collections::HashSet::new();
            for (k, _) in ranked {
                if released >= target_release_bytes || self.entries.len() <= min_keep_entries {
                    break;
                }
                if let Some(w) = self.entries.remove(&k) {
                    released = released.saturating_add(w.buf.len() as u64);
                    evicted_keys.insert(k);
                    drop(w);
                }
            }
            if !evicted_keys.is_empty() {
                self.order.retain(|k| !evicted_keys.contains(k));
            }
        }
        self.max_entries = self.entries.len() + self.free_slots.len();
        released
    }

    /// Cheap pre-check before touching host RAM/NVMe: returns `true` iff `key` is neither
    /// resident nor already in flight, an async staging slot is available (when async enabled),
    /// AND either a free VRAM slot exists OR `seen_hits >= 2` is strictly hotter than at least
    /// one sampled resident victim.
    pub(crate) fn can_potentially_admit(&self, key: (TensorId, usize), seen_hits: u32) -> bool {
        if self.max_entries == 0 {
            return false;
        }
        if self.entries.contains_key(&key) || self.is_in_flight(&key) {
            return false;
        }
        if self.bg_copy_stream.is_some() && !self.has_free_staging_slot() {
            return false;
        }
        if !self.free_slots.is_empty() {
            return true;
        }
        if seen_hits < 2 || self.entries.is_empty() {
            return false;
        }
        let sample_n = self.order.len().min(24);
        for k in self.order.iter().take(sample_n) {
            if let Some(v) = self.entries.get(k) {
                if seen_hits > v.hits {
                    return true;
                }
            }
        }
        false
    }

    /// Returns `true` if `key` should be admitted into GDDR7 VRAM:
    /// always when a compatible free slot remains, or on 2-hit+ LFU when strictly hotter than
    /// the coldest sampled resident slot.
    pub(crate) fn should_admit(
        &self,
        key: (TensorId, usize),
        seen_hits: u32,
        byte_len: usize,
    ) -> bool {
        if self.max_entries == 0 || byte_len == 0 {
            return false;
        }
        if self.entries.contains_key(&key) || self.is_in_flight(&key) {
            return false;
        }
        if self.bg_copy_stream.is_some() && !self.has_free_staging_slot() {
            return false;
        }
        if self.free_slots.iter().any(|b| b.len() >= byte_len) {
            return true;
        }
        if seen_hits < 2 || self.entries.is_empty() {
            return false;
        }
        let sample_n = self.order.len().min(24);
        let mut min_hits = u32::MAX;
        for k in self.order.iter().take(sample_n) {
            if let Some(v) = self.entries.get(k) {
                if v.buf.len() >= byte_len && v.hits < min_hits {
                    min_hits = v.hits;
                }
            }
        }
        seen_hits > min_hits
    }

    /// Admits `key` into GDDR7 VRAM by reusing a pre-reserved free buffer or recycling the
    /// coldest sampled resident slot (O(1) LFU, zero `cuMemAlloc` churn).
    ///
    /// When `bg_copy_stream` is available, performs a **100% non-blocking async H2D transfer**
    /// from a pinned host staging buffer with a `CudaEvent` completion marker (plus a GPU-side
    /// `cuStreamWaitEvent` on `compute_stream` if recycling an evicted slot so compute never
    /// races or stalls), returning [`AdmitOutcome::EnqueuedAsync`]. Callers compute the active
    /// token immediately on CPU while the slice promotes for subsequent tokens.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn admit(
        &mut self,
        key: (TensorId, usize),
        bytes: &[u8],
        rows: usize,
        cols: usize,
        quant: QuantFormat,
        layout: WeightLayout,
        initial_hits: u32,
        compute_stream: Option<CudaStreamHandle>,
        from_bg_warm: bool,
    ) -> AdmitOutcome {
        if self.max_entries == 0 || bytes.is_empty() {
            return AdmitOutcome::Rejected;
        }
        if self.entries.contains_key(&key) {
            return AdmitOutcome::AlreadyResident;
        }
        if self.is_in_flight(&key) {
            return AdmitOutcome::AlreadyInFlight;
        }

        // If an async copy stream is configured, require a free staging slot BEFORE popping
        // or evicting any VRAM buffer so we never stall or evict unnecessarily.
        let async_slot_idx = if self.bg_copy_stream.is_some() {
            match self.staging_slots.iter().position(|s| !s.in_use) {
                Some(idx) => Some(idx),
                None => return AdmitOutcome::DeferredBusy,
            }
        } else {
            None
        };

        let mut was_evicted = false;
        // Best-fit free slot selection: picks the smallest slot `>= bytes.len()` so mixed-quant
        // models (e.g. Unsloth Dynamic `UD-IQ1_S` where `down` > `gate`/`up`) never waste a large
        // slot on a smaller slice.
        let reused_buf = if let Some((pos, _)) = self
            .free_slots
            .iter()
            .enumerate()
            .filter(|(_, b)| b.len() >= bytes.len())
            .min_by_key(|(_, b)| b.len())
        {
            Some(self.free_slots.swap_remove(pos))
        } else if self.entries.len() + self.in_flight.len() >= self.max_entries
            && !self.entries.is_empty()
        {
                // Sample up to 24 oldest slots and evict the strictly coldest one (`victim.hits < initial_hits`)
                let sample_n = self.order.len().min(24);
                let mut best_idx: Option<usize> = None;
                let mut best_hits = initial_hits;
                for (idx, k) in self.order.iter().take(sample_n).enumerate() {
                    if let Some(v) = self.entries.get(k) {
                        if v.buf.len() >= bytes.len() && v.hits < best_hits {
                            best_hits = v.hits;
                            best_idx = Some(idx);
                        }
                    }
                }
                if let Some(idx) = best_idx {
                    if let Some(victim_key) = self.order.remove(idx) {
                        was_evicted = true;
                        self.entries.remove(&victim_key).map(|v| v.buf)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

        let Some(buf) = reused_buf else {
            return AdmitOutcome::Rejected;
        };

        let oflo_quant = OfloQuantFormat::from(quant);
        let oflo_layout = match layout {
            WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
            WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa,
        };
        let use_iq_gemv =
            is_iq_quant(quant) && KernelDispatcher::gemv_iq_supports_cols(cols as u32);

        // Non-blocking async path on `bg_copy_stream` + pinned host staging buffer.
        if let (Some(slot_idx), Some(ref copy_stream), Some(ref ctx)) =
            (async_slot_idx, &self.bg_copy_stream, &self.ctx)
        {
            let Ok(done_event) = CudaEvent::new(Arc::clone(ctx), false) else {
                self.free_slots.push(buf);
                return AdmitOutcome::Rejected;
            };

            // If we recycled an evicted resident slot, order `bg_copy_stream` behind any
            // previously enqueued compute kernels on `compute_stream` purely on the GPU
            // (`cuEventRecord` + `cuStreamWaitEvent`), with ZERO host or compute-stream stall!
            let mut dep_event: Option<CudaEvent> = None;
            if was_evicted {
                if let Some(c_stream) = compute_stream {
                    if let Ok(ev) = CudaEvent::new(Arc::clone(ctx), false) {
                        let rec_ok = ctx.make_current().is_ok()
                            && ctx
                                .driver()
                                .check("cuEventRecord", unsafe {
                                    (ctx.driver().cu_event_record)(ev.raw(), c_stream.as_raw())
                                })
                                .is_ok();
                        if rec_ok && copy_stream.wait_event(&ev).is_ok() {
                            dep_event = Some(ev);
                        } else {
                            self.free_slots.push(buf);
                            return AdmitOutcome::Rejected;
                        }
                    } else {
                        self.free_slots.push(buf);
                        return AdmitOutcome::Rejected;
                    }
                }
            }

            let slot = &mut self.staging_slots[slot_idx];
            if slot.pinned.as_ref().is_none_or(|p| p.len() < bytes.len()) {
                if let Ok(grown) =
                    PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(ctx), bytes.len())
                {
                    slot.pinned = Some(grown);
                }
            }
            let copy_res = if let Some(ref mut pinned) = slot.pinned {
                if pinned.len() >= bytes.len() {
                    pinned.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
                    buf.copy_from_host_async(&pinned.as_slice()[..bytes.len()], copy_stream)
                } else {
                    slot.fallback_host.clear();
                    slot.fallback_host.extend_from_slice(bytes);
                    buf.copy_from_host_async(&slot.fallback_host[..bytes.len()], copy_stream)
                }
            } else {
                slot.fallback_host.clear();
                slot.fallback_host.extend_from_slice(bytes);
                buf.copy_from_host_async(&slot.fallback_host[..bytes.len()], copy_stream)
            };

            if copy_res.is_err() || copy_stream.record_event(&done_event).is_err() {
                self.free_slots.push(buf);
                return AdmitOutcome::Rejected;
            }

            slot.in_use = true;
            self.in_flight.push(InFlightSliceUpload {
                key,
                buf,
                rows: rows as u32,
                cols: cols as u32,
                quant: oflo_quant,
                layout: oflo_layout,
                use_iq_gemv,
                initial_hits,
                from_bg_warm,
                staging_slot_idx: slot_idx,
                done_event,
                _dep_event: dep_event,
            });
            return AdmitOutcome::EnqueuedAsync { bytes: bytes.len() };
        }

        // Fallback synchronous path (only when no async copy stream is available).
        if buf.copy_from_host_sync(bytes).is_err() {
            self.free_slots.push(buf);
            return AdmitOutcome::Rejected;
        }
        self.entries.insert(
            key,
            GpuMla2dWeight {
                buf,
                rows: rows as u32,
                cols: cols as u32,
                quant: oflo_quant,
                layout: oflo_layout,
                use_iq_gemv,
                hits: initial_hits,
            },
        );
        self.order.push_back(key);
        AdmitOutcome::AdmittedSync { bytes: bytes.len() }
    }
}

struct MlaMoeLoaderAdapter<'a, S: GpuMlaPreloadSource>(&'a S);

impl<S: GpuMlaPreloadSource> GpuMoeSliceLoader for MlaMoeLoaderAdapter<'_, S> {
    fn load_packed_slice(
        &self,
        id: TensorId,
        slice_idx: usize,
        expected_rows: usize,
    ) -> Result<LoadedMatrix2d, String> {
        self.0.load_3d_slice_bytes(id, slice_idx, expected_rows)
    }

    fn load_unfused_2d(&self, id: TensorId) -> Result<LoadedMatrix2d, String> {
        self.0.load_2d_bytes(id)
    }

    fn evict_host_packed_slice(&self, id: TensorId, slice_idx: usize) {
        self.0.evict_host_3d_slice(id, slice_idx);
    }

    fn evict_host_unfused_2d(&self, id: TensorId) {
        self.0.evict_host_2d(id);
    }
}

/// Plan-specialized GPU+Hybrid runtime for DeepSeek-V2/V3 absorbed MLA and DeepSeek-V4.1.
pub struct MlaGpuRuntime {
    ctx: Arc<CudaContext>,
    mla_layers: Vec<Option<GpuMlaLayer>>,
    active_layers: Option<Range<usize>>,
    scratch: Option<GpuMlaScratch>,
    gpu_static_2d: HashMap<TensorId, GpuMla2dWeight>,
    gpu_pinned_slices: HashMap<(TensorId, usize), GpuMla2dWeight>,
    gpu_moe_pool: GpuMoeSlicePool,
    shared_moe_pool: GpuMoeExpertPool,
    /// Pre-allocated GDDR7 device-buffer scratch & 1D norm cache for zero-intermediate-sync
    /// DeepSeek-V4.1 chained GPU trunk execution (`0.0 MiB` WDDM spill).
    dsv41_gpu_bufs: Option<Dsv41GpuDeviceBuffers>,
    d_vec_in: Option<CudaDeviceBuffer>,
    d_vec_out: Option<CudaDeviceBuffer>,
    vec_in_cap: usize,
    vec_out_cap: usize,
    /// Pinned host staging buffers for zero-stream-0 async H2D/D2H in single-GEMV overlay (`0.0 MiB` VRAM).
    h_vec_in: Option<PinnedHostBuffer>,
    h_vec_out: Option<PinnedHostBuffer>,
    /// Reusable GDDR7 MoE scratch buffers for overlapped GPU-VRAM + CPU-DDR5 hybrid execution
    /// (reserved strictly inside `try_reserve_vram`; `0.0 MiB` WDDM spill).
    d_moe_gate: Option<CudaDeviceBuffer>,
    d_moe_up: Option<CudaDeviceBuffer>,
    d_moe_slots: Option<CudaDeviceBuffer>,
    moe_ffn_cap: usize,
    moe_slot_cap: usize,
    /// Pinned host destination buffer for single-sync async D2H of GPU MoE slot outputs (`0.0 MiB` VRAM).
    h_moe_gpu_out: Option<PinnedHostBuffer>,
    host_moe_gpu_fallback: Vec<f32>,
    host_moe_cpu_slots: Vec<f32>,
    max_seq_len: usize,
    gpu_mla_layer_count: usize,
    cpu_states: HashMap<u32, CpuTypedState>,
    cpu_scratch: CpuTypedScratch,
    /// Reusable host scratch buffer for zero-bounce 3D slice admissions.
    slice_scratch_bytes: Vec<u8>,
    /// Deferred round-robin warm schedule `(tensor_id, expert_id, expected_rows)` for async
    /// background MoE preloading off the boot critical path.
    pending_warm_schedule: Vec<(TensorId, usize, usize)>,
    bg_warm_rx: Option<Receiver<BgWarmSlice>>,
    bg_warm_cancel: Arc<AtomicBool>,
    bg_warm_thread: Option<JoinHandle<()>>,
    /// Smooth non-blocking background MoE warming telemetry.
    bg_warm_admitted: AtomicU64,
    bg_warm_deferred: AtomicU64,
    /// Peak MoE slot count and representative slice size for lazy post-idle VRAM regrow.
    peak_moe_entries: usize,
    sample_moe_slice_bytes: usize,
    /// Optional Remote GDDR7 MoE Expert Tier (`VramRemote`) spanning 1..=N `oflo-rpc` worker GPUs.
    remote_moe_pool: Option<Arc<RemoteMoePool>>,
    /// Host synchronization telemetry per decode token.
    total_decode_host_syncs: AtomicU64,
    total_decode_tokens: AtomicU64,
    last_decode_host_syncs: AtomicU64,
}

impl Drop for MlaGpuRuntime {
    fn drop(&mut self) {
        self.bg_warm_cancel.store(true, Ordering::Release);
        self.bg_warm_rx = None;
        if let Some(handle) = self.bg_warm_thread.take() {
            let _ = handle.join();
        }
        self.gpu_moe_pool.sync_async_uploads();
    }
}

impl MlaGpuRuntime {
    /// Initializes [`MlaGpuRuntime`] across all layers, reserving scratch + latent KV caches inside
    /// `try_reserve_vram` (`WddmVramBudget`) BEFORE preloading any layer weights (`0.0 MiB` spill).
    pub fn try_new<S, R>(
        ctx: Arc<CudaContext>,
        contract: &ValidatedModelContract,
        max_seq_len: usize,
        source: &S,
        try_reserve_vram: R,
    ) -> Result<Self, String>
    where
        S: GpuMlaPreloadSource,
        R: FnMut(u64) -> bool,
    {
        Self::try_new_for_layer_range(ctx, contract, max_seq_len, None, source, try_reserve_vram)
    }

    /// Initializes [`MlaGpuRuntime`] allocating GPU MLA layers, KV caches, and MoE slab pools
    /// strictly for `active_layers` (or all layers when `None`) for stage-selective `oflo-rpc`.
    pub fn try_new_for_layer_range<S, R>(
        ctx: Arc<CudaContext>,
        contract: &ValidatedModelContract,
        max_seq_len: usize,
        active_layers: Option<Range<usize>>,
        source: &S,
        mut try_reserve_vram: R,
    ) -> Result<Self, String>
    where
        S: GpuMlaPreloadSource,
        R: FnMut(u64) -> bool,
    {
        let d_emb = contract.d_emb;
        let is_dsv41 = contract.dsv41_hc_mult.is_some();

        let mut max_qlora = 1usize;
        let mut max_kvlora = 512usize;
        let mut max_rope = 64usize;
        let mut max_nh = 1usize;
        let mut max_nope = 128usize;
        let mut max_vhd = 128usize;
        let mut has_absorbed_mla = false;

        for l in &contract.layers {
            if let ValidatedMixer::Mla(m) = &l.mixer {
                has_absorbed_mla = true;
                max_nh = max_nh.max(m.n_head);
                max_kvlora = max_kvlora.max(m.kv_lora_rank);
                max_rope = max_rope.max(m.rope_dim);
                max_nope = max_nope.max(m.qk_nope_head_dim);
                max_vhd = max_vhd.max(m.v_head_dim);
                if let MlaQueryBinding::LoRa { q_lora_rank, .. } = m.q_proj {
                    max_qlora = max_qlora.max(q_lora_rank);
                }
            }
        }

        let mut mla_layers = Vec::with_capacity(contract.n_layer);
        let mut gpu_mla_layer_count = 0usize;
        let mut scratch = None;

        // Preload absorbed MLA layers (DeepSeek-V2/V3 with kv_lora_rank==512, rope_dim==64 for sm_120 MLA!)
        if has_absorbed_mla && !is_dsv41 {
            let scratch_elems = 3 * d_emb
                + max_qlora
                + max_nh * (max_nope + max_rope)
                + max_nh * max_nope
                + max_nh * max_kvlora
                + max_nh * max_rope
                + (max_kvlora + max_rope) * 2
                + max_nh * max_kvlora
                + max_nh * max_vhd
                + 4;
            if try_reserve_vram((scratch_elems * 4) as u64) {
                let alloc = |n: usize| -> Result<CudaDeviceBuffer, String> {
                    CudaDeviceBuffer::alloc(Arc::clone(&ctx), n.max(1) * 4)
                        .map_err(|e| format!("MlaGpuRuntime alloc: {e}"))
                };
                scratch = Some(GpuMlaScratch {
                    d_hidden: alloc(d_emb)?,
                    d_normed: alloc(d_emb)?,
                    d_q_latent: alloc(max_qlora)?,
                    d_q_full: alloc(max_nh * (max_nope + max_rope))?,
                    d_q_nope: alloc(max_nh * max_nope)?,
                    d_q_abs: alloc(max_nh * max_kvlora)?,
                    d_q_pe: alloc(max_nh * max_rope)?,
                    d_kv_a: alloc(max_kvlora + max_rope)?,
                    d_c_kv: alloc(max_kvlora)?,
                    d_k_pe: alloc(max_rope)?,
                    d_latent_ctx: alloc(max_nh * max_kvlora)?,
                    d_attn_v: alloc(max_nh * max_vhd)?,
                    d_proj_out: alloc(d_emb)?,
                    d_positions: alloc(4)?,
                });
            }

            let mut budget_full = scratch.is_none();
            for (il, l) in contract.layers.iter().enumerate() {
                if let Some(ref range) = active_layers {
                    if !range.contains(&il) {
                        mla_layers.push(None);
                        continue;
                    }
                }
                if budget_full {
                    mla_layers.push(None);
                    continue;
                }
                let ValidatedMixer::Mla(m) = &l.mixer else {
                    mla_layers.push(None);
                    continue;
                };
                let MlaKvUpBinding::Split3D {
                    k_b,
                    v_b,
                    k_b_cols_is_nope,
                    v_b_cols_is_lora,
                } = m.kv_up
                else {
                    mla_layers.push(None);
                    continue;
                };
                // Supports both native Blackwell sm_120 (512, 64) MLA split-KV AND arbitrary
                // (kv_lora_rank, rope_dim) via generic latent attention fallback!

                let kv_bytes = (max_seq_len * (m.kv_lora_rank + m.rope_dim) * 4) as u64;
                if !try_reserve_vram(kv_bytes) {
                    budget_full = true;
                    mla_layers.push(None);
                    continue;
                }

                let upload_1d = |id: TensorId,
                                 reserve: &mut R|
                 -> Result<Option<CudaDeviceBuffer>, String> {
                    let vals = source.load_1d_f32(id)?;
                    if !reserve((vals.len() * 4) as u64) {
                        return Ok(None);
                    }
                    let buf = CudaDeviceBuffer::alloc(Arc::clone(&ctx), vals.len().max(1) * 4)
                        .map_err(|e| format!("mla alloc 1d: {e}"))?;
                    let bytes = unsafe {
                        std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4)
                    };
                    buf.copy_from_host_sync(bytes)
                        .map_err(|e| format!("mla upload 1d: {e}"))?;
                    Ok(Some(buf))
                };
                let upload_2d = |id: TensorId,
                                 reserve: &mut R|
                 -> Result<Option<GpuMla2dWeight>, String> {
                    let (bytes, rows, cols, quant, layout) = source.load_2d_bytes(id)?;
                    if !reserve(bytes.len() as u64) {
                        return Ok(None);
                    }
                    let buf = CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes.len().max(4))
                        .map_err(|e| format!("mla alloc 2d: {e}"))?;
                    buf.copy_from_host_sync(&bytes)
                        .map_err(|e| format!("mla alloc 2d copy: {e}"))?;
                    source.evict_host_2d(id);
                    Ok(Some(GpuMla2dWeight {
                        buf,
                        rows: rows as u32,
                        cols: cols as u32,
                        quant: OfloQuantFormat::from(quant),
                        layout: match layout {
                            WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
                            WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa,
                        },
                        use_iq_gemv: is_iq_quant(quant)
                            && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
                        hits: 1,
                    }))
                };
                let upload_3d = |id: TensorId,
                                 transposed: bool,
                                 reserve: &mut R|
                 -> Result<Option<GpuMla3dWeight>, String> {
                    let (bytes, head_stride, quant) = source.load_3d_raw_bytes(id)?;
                    if !reserve(bytes.len() as u64) {
                        return Ok(None);
                    }
                    let buf = CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes.len().max(4))
                        .map_err(|e| format!("mla alloc 3d: {e}"))?;
                    buf.copy_from_host_sync(&bytes)
                        .map_err(|e| format!("mla upload 3d: {e}"))?;
                    Ok(Some(GpuMla3dWeight {
                        buf,
                        head_stride_bytes: head_stride as u64,
                        quant: OfloQuantFormat::from(quant),
                        transposed: u8::from(transposed),
                    }))
                };

                let built = (|| -> Result<Option<GpuMlaLayer>, String> {
                    let Some(attn_norm) = upload_1d(l.attn_norm, &mut try_reserve_vram)? else {
                        return Ok(None);
                    };
                    let (q_a, q_a_norm, q_b) = match m.q_proj {
                        MlaQueryBinding::LoRa {
                            q_a,
                            q_a_norm,
                            q_b,
                            ..
                        } => {
                            let Some(qa) = upload_2d(q_a, &mut try_reserve_vram)? else {
                                return Ok(None);
                            };
                            let Some(qan) = upload_1d(q_a_norm, &mut try_reserve_vram)? else {
                                return Ok(None);
                            };
                            let Some(qb) = upload_2d(q_b, &mut try_reserve_vram)? else {
                                return Ok(None);
                            };
                            (Some(qa), Some(qan), qb)
                        }
                        MlaQueryBinding::Direct { q } => {
                            let Some(qw) = upload_2d(q, &mut try_reserve_vram)? else {
                                return Ok(None);
                            };
                            (None, None, qw)
                        }
                    };
                    let Some(kv_a_mqa) = upload_2d(m.kv_a_mqa, &mut try_reserve_vram)? else {
                        return Ok(None);
                    };
                    let Some(kv_a_norm) = upload_1d(m.kv_a_norm, &mut try_reserve_vram)? else {
                        return Ok(None);
                    };
                    let Some(w_uk) = upload_3d(k_b, !k_b_cols_is_nope, &mut try_reserve_vram)?
                    else {
                        return Ok(None);
                    };
                    let Some(w_uv) = upload_3d(v_b, !v_b_cols_is_lora, &mut try_reserve_vram)?
                    else {
                        return Ok(None);
                    };
                    let Some(wo) = upload_2d(m.wo, &mut try_reserve_vram)? else {
                        return Ok(None);
                    };
                    let c_kv_cache =
                        CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_seq_len * m.kv_lora_rank * 4)
                            .map_err(|e| format!("alloc c_kv_cache: {e}"))?;
                    let k_pe_cache =
                        CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_seq_len * m.rope_dim * 4)
                            .map_err(|e| format!("alloc k_pe_cache: {e}"))?;
                    Ok(Some(GpuMlaLayer {
                        attn_norm,
                        q_a,
                        q_a_norm,
                        q_b,
                        kv_a_mqa,
                        kv_a_norm,
                        w_uk,
                        w_uv,
                        wo,
                        c_kv_cache,
                        k_pe_cache,
                    }))
                })()?;

                match built {
                    Some(gl) => {
                        gpu_mla_layer_count += 1;
                        mla_layers.push(Some(gl));
                    }
                    None => {
                        budget_full = true;
                        mla_layers.push(None);
                    }
                }
            }
        } else {
            mla_layers.resize_with(contract.n_layer, || None);
        }

        // Preload hot 2D quantized weights (lm_head + DeepSeek-V4.1 attention/mHC/shared-expert
        // matrices) into GDDR7 VRAM inside WddmVramBudget (`0.0 MiB` spill!), freeing their host
        // RAM copies immediately via `evict_host_2d`.
        let mut gpu_static_2d: HashMap<TensorId, GpuMla2dWeight> = HashMap::new();
        let mut gpu_pinned_slices: HashMap<(TensorId, usize), GpuMla2dWeight> = HashMap::new();
        let mut gpu_moe_pool = GpuMoeSlicePool::empty();
        let mut pending_warm_schedule: Vec<(TensorId, usize, usize)> = Vec::new();
        let mut d_vec_in: Option<CudaDeviceBuffer> = None;
        let mut d_vec_out: Option<CudaDeviceBuffer> = None;
        let mut vec_in_cap = 0usize;
        let mut vec_out_cap = 0usize;
        let mut h_vec_in: Option<PinnedHostBuffer> = None;
        let mut h_vec_out: Option<PinnedHostBuffer> = None;
        let mut d_moe_gate: Option<CudaDeviceBuffer> = None;
        let mut d_moe_up: Option<CudaDeviceBuffer> = None;
        let mut d_moe_slots: Option<CudaDeviceBuffer> = None;
        let mut moe_ffn_cap = 0usize;
        let mut moe_slot_cap = 0usize;
        let mut h_moe_gpu_out: Option<PinnedHostBuffer> = None;
        if is_dsv41 || gpu_mla_layer_count > 0 {
            let mut max_in = d_emb.max(4 * d_emb);
            let mut max_out = contract.vocab_size.max(5 * d_emb);
            let mut max_moe_ffn_dim = 0usize;
            let mut candidates: Vec<TensorId> = Vec::with_capacity(contract.n_layer * 14 + 2);
            let mut wo_a_targets: Vec<(TensorId, usize, usize)> = Vec::new();
            let mut moe_layer_triples: Vec<(TensorId, TensorId, TensorId, usize, usize)> =
                Vec::new();
            candidates.push(contract.lm_head);
            if is_dsv41 {
                for l in &contract.layers {
                    if let ValidatedMixer::DeepSeek41(ref d41) = l.mixer {
                        let g_in = (d41.n_head / d41.o_group_count.max(1)) * d41.head_dim;
                        max_in = max_in
                            .max(d41.q_lora_rank)
                            .max(d41.o_group_count * d41.o_lora_rank)
                            .max(g_in);
                        max_out = max_out
                            .max(d41.n_head * d41.head_dim)
                            .max(d41.o_lora_rank)
                            .max(d41.indexer_n_head * d41.indexer_head_size);
                        wo_a_targets.push((d41.wo_a, d41.o_group_count, d41.o_lora_rank));
                        candidates.push(d41.wq_a);
                        candidates.push(d41.wq_b);
                        candidates.push(d41.wkv);
                        candidates.push(d41.wo_b);
                        candidates.push(d41.hc_attn_fn);
                        candidates.push(d41.hc_ffn_fn);
                        if let Some(id) = d41.comp_wkv {
                            candidates.push(id);
                        }
                        if let Some(id) = d41.comp_wgate {
                            candidates.push(id);
                        }
                        if let Some(id) = d41.indexer_attn_k {
                            candidates.push(id);
                        }
                        if let Some(id) = d41.indexer_attn_q_b {
                            candidates.push(id);
                        }
                        if let Some(id) = d41.indexer_proj {
                            candidates.push(id);
                        }
                        if let Some(id) = d41.engram_kv {
                            candidates.push(id);
                        }
                    }
                    match &l.ffn {
                        crate::contract::ValidatedFfn::Dense { binding, .. } => match *binding {
                            crate::contract::DenseFfnBinding::Split {
                                gate,
                                up,
                                down,
                                ffn_dim,
                            } => {
                                max_in = max_in.max(ffn_dim);
                                max_out = max_out.max(ffn_dim);
                                candidates.push(gate);
                                candidates.push(up);
                                candidates.push(down);
                            }
                            crate::contract::DenseFfnBinding::FusedGateUp {
                                gate_up,
                                down,
                                ffn_dim,
                            } => {
                                max_in = max_in.max(ffn_dim);
                                max_out = max_out.max(2 * ffn_dim);
                                candidates.push(gate_up);
                                candidates.push(down);
                            }
                        },
                        crate::contract::ValidatedFfn::Moe {
                            router_w,
                            experts,
                            n_experts,
                            expert_dim,
                            shared,
                            ..
                        } => {
                            max_in = max_in.max(*expert_dim);
                            max_out = max_out.max(*n_experts).max(*expert_dim);
                            max_moe_ffn_dim = max_moe_ffn_dim.max(*expert_dim);
                            candidates.push(*router_w);
                            if let crate::contract::ExpertStorageBinding::Packed3D {
                                gate_exps,
                                up_exps,
                                down_exps,
                            } = experts
                            {
                                moe_layer_triples.push((
                                    *gate_exps,
                                    *up_exps,
                                    *down_exps,
                                    *n_experts,
                                    *expert_dim,
                                ));
                            }
                            if let Some(ref sh) = shared {
                                max_in = max_in.max(sh.shared_dim);
                                max_out = max_out.max(sh.shared_dim);
                                max_moe_ffn_dim = max_moe_ffn_dim.max(sh.shared_dim);
                                candidates.push(sh.gate);
                                candidates.push(sh.up);
                                candidates.push(sh.down);
                            }
                        }
                    }
                }
            }
            let scratch_bytes = ((max_in + max_out) * 4) as u64;
            if try_reserve_vram(scratch_bytes) {
                if let (Ok(bi), Ok(bo)) = (
                    CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_in.max(1) * 4),
                    CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_out.max(1) * 4),
                ) {
                    d_vec_in = Some(bi);
                    d_vec_out = Some(bo);
                    vec_in_cap = max_in;
                    vec_out_cap = max_out;
                    h_vec_in =
                        PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), max_in.max(1) * 4)
                            .ok();
                    h_vec_out = PinnedHostBuffer::alloc_cached_devicemap(
                        Arc::clone(&ctx),
                        max_out.max(1) * 4,
                    )
                    .ok();
                    if max_moe_ffn_dim > 0 {
                        let moe_scratch_bytes =
                            ((max_moe_ffn_dim * 2 + MAX_OVERLAP_GPU_SLOTS * d_emb) * 4) as u64;
                        if try_reserve_vram(moe_scratch_bytes) {
                            if let (Ok(bg), Ok(bu), Ok(bs)) = (
                                CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_moe_ffn_dim * 4),
                                CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_moe_ffn_dim * 4),
                                CudaDeviceBuffer::alloc(
                                    Arc::clone(&ctx),
                                    MAX_OVERLAP_GPU_SLOTS * d_emb * 4,
                                ),
                            ) {
                                d_moe_gate = Some(bg);
                                d_moe_up = Some(bu);
                                d_moe_slots = Some(bs);
                                moe_ffn_cap = max_moe_ffn_dim;
                                moe_slot_cap = MAX_OVERLAP_GPU_SLOTS;
                                h_moe_gpu_out = PinnedHostBuffer::alloc_cached_devicemap(
                                    Arc::clone(&ctx),
                                    MAX_OVERLAP_GPU_SLOTS * d_emb * 4,
                                )
                                .ok();
                            }
                        }
                    }
                    let mut uploaded_bytes = 0u64;
                    for id in candidates {
                        if gpu_static_2d.contains_key(&id) {
                            continue;
                        }
                        let Ok((bytes, rows, cols, quant, layout)) = source.load_2d_bytes(id) else {
                            continue;
                        };
                        if !try_reserve_vram(bytes.len() as u64) {
                            continue;
                        }
                        let Ok(buf) = CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes.len().max(4))
                        else {
                            break;
                        };
                        if buf.copy_from_host_sync(&bytes).is_err() {
                            break;
                        }
                        source.evict_host_2d(id);
                        uploaded_bytes += bytes.len() as u64;
                        gpu_static_2d.insert(
                            id,
                            GpuMla2dWeight {
                                buf,
                                rows: rows as u32,
                                cols: cols as u32,
                                quant: OfloQuantFormat::from(quant),
                                layout: match layout {
                                    WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
                                    WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa,
                                },
                                use_iq_gemv: is_iq_quant(quant)
                                    && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
                                hits: 1,
                            },
                        );
                    }
                    if !gpu_static_2d.is_empty() {
                        eprintln!(
                            "[oflo-engine] MlaGpuRuntime: preloaded {} static 2D matrices ({:.1} MiB) into GDDR7 VRAM (0.0 MiB spill)",
                            gpu_static_2d.len(),
                            uploaded_bytes as f64 / (1024.0 * 1024.0)
                        );
                    }

                    // Phase 2: Pin all grouped `wo_a` attention output slices into GDDR7 VRAM.
                    let mut pinned_wo_a_bytes = 0u64;
                    'woa_outer: for &(wo_a_id, og, ol) in &wo_a_targets {
                        for g in 0..og {
                            let Ok((bytes, rows, cols, quant, layout)) =
                                source.load_3d_slice_bytes(wo_a_id, g, ol)
                            else {
                                continue;
                            };
                            if !try_reserve_vram(bytes.len() as u64) {
                                break 'woa_outer;
                            }
                            let Ok(buf) =
                                CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes.len().max(4))
                            else {
                                break 'woa_outer;
                            };
                            if buf.copy_from_host_sync(&bytes).is_err() {
                                break 'woa_outer;
                            }
                            source.evict_host_3d_slice(wo_a_id, g);
                            pinned_wo_a_bytes += bytes.len() as u64;
                            gpu_pinned_slices.insert(
                                (wo_a_id, g),
                                GpuMla2dWeight {
                                    buf,
                                    rows: rows as u32,
                                    cols: cols as u32,
                                    quant: OfloQuantFormat::from(quant),
                                    layout: match layout {
                                        WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
                                        WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa,
                                    },
                                    use_iq_gemv: is_iq_quant(quant)
                                        && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
                                    hits: 1,
                                },
                            );
                        }
                    }

                    // Phase 3: Instant metadata-exact VRAM slot pre-reservation + ASYNCHRONOUS
                    // background MoE warming (0 ms probe I/O when metadata available, mixed-quant
                    // triple-aware slot sizing so Unsloth Dynamic `UD-IQ1_S` `down` slices fit 100%).
                    let mut moe_preloaded_bytes = 0u64;
                    let mut moe_free_bytes = 0u64;
                    let mut max_slice_bytes = 0usize;
                    let mut min_slice_bytes = usize::MAX;
                    let mut triple_sizes: Vec<(usize, usize, usize)> = Vec::new();
                    if !moe_layer_triples.is_empty() {
                        let max_exp = moe_layer_triples
                            .iter()
                            .map(|t| t.3)
                            .max()
                            .unwrap_or(0);
                        let mut budget_full = false;
                        // 1. Metadata-exact sizing across ALL `(gate, up, down)` of ALL MoE layers
                        //    (`0 ms`, `0` disk I/O).
                        for &(g_id, u_id, d_id, n_exp, ed) in &moe_layer_triples {
                            if n_exp == 0 {
                                continue;
                            }
                            if let (Some(gb), Some(ub), Some(db)) = (
                                source.moe_slice_byte_len(g_id, ed),
                                source.moe_slice_byte_len(u_id, ed),
                                source.moe_slice_byte_len(d_id, d_emb),
                            ) {
                                triple_sizes.push((gb, ub, db));
                                for b in [gb, ub, db] {
                                    max_slice_bytes = max_slice_bytes.max(b);
                                    min_slice_bytes = min_slice_bytes.min(b);
                                }
                            }
                        }

                        // 2. Fallback probe if `moe_slice_byte_len` is unsupported (synthetic tests):
                        //    probe ALL THREE `(gate, up, down)` of expert 0 of layer 0 so `down`
                        //    is never underestimated.
                        if triple_sizes.is_empty() {
                            if let Some(&(g_id, u_id, d_id, n_exp, ed)) = moe_layer_triples
                                .iter()
                                .find(|t| t.3 > 0)
                            {
                                let _ = n_exp;
                                let mut probed = [0usize; 3];
                                for (idx, &(tid, exp_rows)) in
                                    [(g_id, ed), (u_id, ed), (d_id, d_emb)].iter().enumerate()
                                {
                                    let Ok((bytes, rows, cols, quant, layout)) =
                                        source.load_3d_slice_bytes(tid, 0, exp_rows)
                                    else {
                                        continue;
                                    };
                                    probed[idx] = bytes.len();
                                    max_slice_bytes = max_slice_bytes.max(bytes.len());
                                    min_slice_bytes = min_slice_bytes.min(bytes.len());
                                    if !try_reserve_vram(bytes.len() as u64) {
                                        budget_full = true;
                                        break;
                                    }
                                    let Ok(buf) = CudaDeviceBuffer::alloc(
                                        Arc::clone(&ctx),
                                        bytes.len().max(4),
                                    ) else {
                                        budget_full = true;
                                        break;
                                    };
                                    if buf.copy_from_host_sync(&bytes).is_err() {
                                        budget_full = true;
                                        break;
                                    }
                                    source.evict_host_3d_slice(tid, 0);
                                    moe_preloaded_bytes += bytes.len() as u64;
                                    gpu_moe_pool.entries.insert(
                                        (tid, 0),
                                        GpuMla2dWeight {
                                            buf,
                                            rows: rows as u32,
                                            cols: cols as u32,
                                            quant: OfloQuantFormat::from(quant),
                                            layout: match layout {
                                                WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
                                                WeightLayout::Tile128SoA => {
                                                    OfloWeightLayout::Tile128Soa
                                                }
                                            },
                                            use_iq_gemv: is_iq_quant(quant)
                                                && KernelDispatcher::gemv_iq_supports_cols(
                                                    cols as u32,
                                                ),
                                            hits: 1,
                                        },
                                    );
                                    gpu_moe_pool.order.push_back((tid, 0));
                                }
                                if probed[0] > 0 && probed[1] > 0 && probed[2] > 0 {
                                    triple_sizes.push((probed[0], probed[1], probed[2]));
                                }
                            }
                        }

                        // 3. Pre-reserve remaining free GDDR7 slots in complete `(gate, up, down)`
                        //    triple capacity so live routed experts and background async warming
                        //    fill 100% of usable VRAM with 0.0 MiB spill and 0 mixed-quant rejects!
                        let max_possible_slices: usize =
                            moe_layer_triples.iter().map(|t| t.3 * 3).sum();
                        if !budget_full && max_slice_bytes > 0 {
                            let uniform_slots = triple_sizes.is_empty()
                                || max_slice_bytes <= (min_slice_bytes.saturating_mul(3)) / 2;
                            if uniform_slots {
                                while gpu_moe_pool.entries.len() + gpu_moe_pool.free_slots.len()
                                    < max_possible_slices
                                    && try_reserve_vram(max_slice_bytes as u64)
                                {
                                    match CudaDeviceBuffer::alloc(
                                        Arc::clone(&ctx),
                                        max_slice_bytes,
                                    ) {
                                        Ok(buf) => {
                                            moe_free_bytes += max_slice_bytes as u64;
                                            gpu_moe_pool.free_slots.push(buf);
                                        }
                                        Err(_) => break,
                                    }
                                }
                            } else {
                                // Mixed-quant (e.g. UD-IQ1_S): allocate exact 1:1:1 `(g, u, d)`
                                // slot triples cycling across layers to maximize resident triples.
                                let mut t_cursor = 0usize;
                                'triple_alloc: while gpu_moe_pool.entries.len()
                                    + gpu_moe_pool.free_slots.len()
                                    + 3
                                    <= max_possible_slices
                                {
                                    let (gb, ub, db) =
                                        triple_sizes[t_cursor % triple_sizes.len()];
                                    t_cursor += 1;
                                    let triple_total = (gb + ub + db) as u64;
                                    if !try_reserve_vram(triple_total) {
                                        break;
                                    }
                                    let mut allocated = Vec::with_capacity(3);
                                    for sz in [gb, ub, db] {
                                        match CudaDeviceBuffer::alloc(
                                            Arc::clone(&ctx),
                                            sz.max(4),
                                        ) {
                                            Ok(buf) => allocated.push(buf),
                                            Err(_) => break 'triple_alloc,
                                        }
                                    }
                                    moe_free_bytes += triple_total;
                                    gpu_moe_pool.free_slots.extend(allocated);
                                }
                            }
                        }
                        gpu_moe_pool.max_entries =
                            gpu_moe_pool.entries.len() + gpu_moe_pool.free_slots.len();
                        if gpu_moe_pool.max_entries > 0 {
                            gpu_moe_pool.init_async_copy(Arc::clone(&ctx), max_slice_bytes);
                        }

                        // Build round-robin warm schedule capped at available free slots for
                        // non-blocking background warming off the boot critical path.
                        let target_bg = gpu_moe_pool.free_slots.len();
                        if target_bg > 0 {
                            'sched: for eid in 0..max_exp {
                                for &(g_id, u_id, d_id, n_exp, ed) in &moe_layer_triples {
                                    if eid >= n_exp {
                                        continue;
                                    }
                                    for &(tid, exp_rows) in
                                        &[(g_id, ed), (u_id, ed), (d_id, d_emb)]
                                    {
                                        if gpu_moe_pool.entries.contains_key(&(tid, eid)) {
                                            continue;
                                        }
                                        pending_warm_schedule.push((tid, eid, exp_rows));
                                        if pending_warm_schedule.len() >= target_bg {
                                            break 'sched;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if !gpu_pinned_slices.is_empty() || gpu_moe_pool.max_entries > 0 {
                        eprintln!(
                            "[oflo-engine] MlaGpuRuntime: pinned {} wo_a slices ({:.1} MiB) + {} GDDR7 MoE expert slots ({:.1} MiB probed + {:.1} MiB async/live pool, {} scheduled bg warm, 0.0 MiB spill)",
                            gpu_pinned_slices.len(),
                            pinned_wo_a_bytes as f64 / (1024.0 * 1024.0),
                            gpu_moe_pool.max_entries,
                            moe_preloaded_bytes as f64 / (1024.0 * 1024.0),
                            moe_free_bytes as f64 / (1024.0 * 1024.0),
                            pending_warm_schedule.len(),
                        );
                    }
                }
            }
        }

        // For non-DeepSeek41 MLA MoE models (e.g. DeepSeek-V2/V3), initialize shared `GpuMoeExpertPool`
        // with instant slot pre-reservation (0.0s sync warm cap -> zero boot stall!).
        let shared_moe_pool = if !is_dsv41 {
            let adapter = MlaMoeLoaderAdapter(source);
            GpuMoeExpertPool::try_init_for_contract(
                Arc::clone(&ctx),
                contract,
                active_layers.clone(),
                0.0,
                &adapter,
                &mut try_reserve_vram,
            )
        } else {
            GpuMoeExpertPool::empty()
        };

        // Allocate DeepSeek-V4.1 device-buffer trunk scratch + preload 1D norm weights inside
        // WddmVramBudget (`0.0 MiB` spill) to collapse ~36 syncs/layer down to ~5-6 syncs/layer.
        let dsv41_gpu_bufs = if is_dsv41 {
            match Dsv41GpuDeviceBuffers::try_new(Arc::clone(&ctx), contract, &mut try_reserve_vram)
            {
                Ok(mut bufs) => {
                    let _ = bufs.preload_1d_norm_weights(
                        contract,
                        active_layers.clone(),
                        source,
                        &mut try_reserve_vram,
                    );
                    Some(bufs)
                }
                Err(_) => None,
            }
        } else {
            None
        };

        let bg_warm_cancel = Arc::new(AtomicBool::new(false));
        let peak_moe_entries = gpu_moe_pool.max_entries;
        let sample_moe_slice_bytes = gpu_moe_pool
            .free_slots
            .first()
            .map(|b| b.len())
            .or_else(|| gpu_moe_pool.entries.values().next().map(|w| w.buf.len()))
            .unwrap_or(0);
        let cpu_scratch = CpuTypedScratch::new(contract, max_seq_len);
        let mut runtime = Self {
            ctx,
            mla_layers,
            active_layers,
            scratch,
            gpu_static_2d,
            gpu_pinned_slices,
            gpu_moe_pool,
            shared_moe_pool,
            dsv41_gpu_bufs,
            d_vec_in,
            d_vec_out,
            vec_in_cap,
            vec_out_cap,
            h_vec_in,
            h_vec_out,
            d_moe_gate,
            d_moe_up,
            d_moe_slots,
            moe_ffn_cap,
            moe_slot_cap,
            h_moe_gpu_out,
            host_moe_gpu_fallback: Vec::new(),
            host_moe_cpu_slots: Vec::new(),
            max_seq_len,
            gpu_mla_layer_count,
            cpu_states: HashMap::new(),
            cpu_scratch,
            slice_scratch_bytes: Vec::new(),
            pending_warm_schedule,
            bg_warm_rx: None,
            bg_warm_cancel,
            bg_warm_thread: None,
            bg_warm_admitted: AtomicU64::new(0),
            bg_warm_deferred: AtomicU64::new(0),
            peak_moe_entries,
            sample_moe_slice_bytes,
            remote_moe_pool: None,
            total_decode_host_syncs: AtomicU64::new(0),
            total_decode_tokens: AtomicU64::new(0),
            last_decode_host_syncs: AtomicU64::new(0),
        };
        if let Some(bg_loader) = source.clone_bg_warm_loader() {
            runtime.spawn_bg_moe_warm(bg_loader);
        }
        Ok(runtime)
    }

    /// Spawns a non-blocking background thread to stream deferred MoE warm slices into the
    /// pre-reserved GDDR7 `free_slots` without stalling boot or decode.
    pub fn spawn_bg_moe_warm(&mut self, loader: BgMlaSliceLoader) {
        if self.bg_warm_thread.is_some() || self.pending_warm_schedule.is_empty() {
            return;
        }
        let schedule = std::mem::take(&mut self.pending_warm_schedule);
        let cancel = Arc::clone(&self.bg_warm_cancel);
        let (tx, rx) = mpsc::sync_channel::<BgWarmSlice>(24);
        self.bg_warm_rx = Some(rx);
        if let Ok(handle) = std::thread::Builder::new()
            .name("oflo-mla-moe-warm".into())
            .spawn(move || {
                for (tid, eid, exp_rows) in schedule {
                    if cancel.load(Ordering::Acquire) {
                        break;
                    }
                    let Ok((bytes, rows, cols, quant, layout)) = loader(tid, eid, exp_rows) else {
                        continue;
                    };
                    if tx
                        .send(BgWarmSlice {
                            key: (tid, eid),
                            bytes,
                            rows,
                            cols,
                            quant,
                            layout,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
        {
            self.bg_warm_thread = Some(handle);
        }
    }

    /// Non-blocking `cuEventQuery` poll for any in-flight async MoE slice uploads, committing
    /// finished slices into `gpu_moe_pool.entries` and updating `bg_warm_admitted`.
    #[inline]
    pub(crate) fn poll_bg_warm_completions(&mut self) -> AsyncUploadCompletions {
        let completed = self.gpu_moe_pool.poll_async_uploads();
        if completed.bg_warm > 0 {
            self.bg_warm_admitted
                .fetch_add(completed.bg_warm as u64, Ordering::Relaxed);
        }
        completed
    }

    /// Smoothly drains at most `1..=2` asynchronously pre-read MoE slices per step onto the
    /// dedicated non-blocking `bg_copy_stream` ONLY when all previous async upload events have
    /// already completed (`0` decode stream blocking, eliminating jagged frame spikes).
    fn drain_bg_warm_slices(&mut self, max_per_step: usize) {
        let _ = self.poll_bg_warm_completions();

        let Some(ref rx) = self.bg_warm_rx else {
            return;
        };
        if self.gpu_moe_pool.free_slots.is_empty() {
            self.bg_warm_cancel.store(true, Ordering::Release);
            return;
        }
        // Never block decode or pile onto an active PCIe DMA transfer: wait until the previous
        // async upload event has completed via `cuEventQuery`.
        if self.gpu_moe_pool.has_pending_async_uploads() {
            self.bg_warm_deferred.fetch_add(1, Ordering::Relaxed);
            return;
        }

        let budget = max_per_step.clamp(1, MAX_ASYNC_UPLOAD_SLOTS);
        let mut disconnected = false;
        let mut started = 0usize;
        while started < budget {
            if self.gpu_moe_pool.free_slots.is_empty() {
                self.bg_warm_cancel.store(true, Ordering::Release);
                break;
            }
            if self.gpu_moe_pool.has_async_copy_stream()
                && !self.gpu_moe_pool.has_free_staging_slot()
            {
                self.bg_warm_deferred.fetch_add(1, Ordering::Relaxed);
                break;
            }
            match rx.try_recv() {
                Ok(item) => {
                    if self.gpu_moe_pool.contains(&item.key)
                        || self.gpu_moe_pool.is_in_flight(&item.key)
                    {
                        continue;
                    }
                    match self.gpu_moe_pool.admit(
                        item.key,
                        &item.bytes,
                        item.rows,
                        item.cols,
                        item.quant,
                        item.layout,
                        1,
                        None,
                        true,
                    ) {
                        AdmitOutcome::EnqueuedAsync { .. } => {
                            started += 1;
                        }
                        AdmitOutcome::AdmittedSync { .. } => {
                            self.bg_warm_admitted.fetch_add(1, Ordering::Relaxed);
                            started += 1;
                        }
                        AdmitOutcome::DeferredBusy => {
                            self.bg_warm_deferred.fetch_add(1, Ordering::Relaxed);
                            break;
                        }
                        AdmitOutcome::AlreadyResident
                        | AdmitOutcome::AlreadyInFlight
                        | AdmitOutcome::Rejected => {}
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        if disconnected {
            self.bg_warm_rx = None;
        }
    }

    /// Elastic VRAM reclamation for external background-app pressure or idle scale-down.
    /// Returns the total GDDR7 VRAM bytes released back to CUDA/Windows.
    pub fn reclaim_vram_bytes(&mut self, target_release_bytes: u64, idle_mode: bool) -> u64 {
        if idle_mode {
            self.bg_warm_cancel.store(true, Ordering::Release);
            self.cpu_states.clear();
        }
        let min_keep = if idle_mode {
            (self.peak_moe_entries / 8).clamp(32, 2048)
        } else {
            64
        };
        let mut freed = self
            .gpu_moe_pool
            .shrink_vram_bytes(target_release_bytes, min_keep);
        if freed < target_release_bytes {
            freed = freed.saturating_add(
                self.shared_moe_pool
                    .shrink_vram_bytes(target_release_bytes - freed, min_keep),
            );
        }
        freed
    }

    /// Lazily regrows MoE VRAM free slots after an idle scale-down when a new prompt arrives
    /// and the GPU has ample live headroom (time-bounded to `<= 35 ms` per prompt so TTFT stays
    /// snappy while quickly restoring full active MoE cache capacity within 1–2 turns).
    pub fn maybe_regrow_vram_after_idle<R>(&mut self, mut try_reserve_vram: R) -> usize
    where
        R: FnMut(u64) -> bool,
    {
        if self.sample_moe_slice_bytes == 0 || self.gpu_moe_pool.max_entries >= self.peak_moe_entries {
            return 0;
        }
        let t0 = std::time::Instant::now();
        let mut added = 0usize;
        let step_cap = 8192usize;
        while added < step_cap
            && self.gpu_moe_pool.entries.len() + self.gpu_moe_pool.free_slots.len()
                < self.peak_moe_entries
            && try_reserve_vram(self.sample_moe_slice_bytes as u64)
        {
            match CudaDeviceBuffer::alloc(Arc::clone(&self.ctx), self.sample_moe_slice_bytes) {
                Ok(buf) => {
                    self.gpu_moe_pool.free_slots.push(buf);
                    added += 1;
                }
                Err(_) => break,
            }
            if (added & 63) == 0 && t0.elapsed() >= std::time::Duration::from_millis(35) {
                break;
            }
        }
        if added > 0 {
            self.gpu_moe_pool.max_entries =
                self.gpu_moe_pool.entries.len() + self.gpu_moe_pool.free_slots.len();
        }
        added
    }

    /// Total background-warmed MoE slices admitted into GDDR7 VRAM.
    #[inline]
    pub fn bg_warm_admitted(&self) -> u64 {
        self.bg_warm_admitted.load(Ordering::Relaxed)
    }

    /// Number of decode/prefill steps where background MoE warming deferred admitting new slices
    /// because the previous non-blocking async upload event had not yet completed (`0` stall).
    #[inline]
    pub fn bg_warm_deferred(&self) -> u64 {
        self.bg_warm_deferred.load(Ordering::Relaxed)
    }

    /// Number of non-blocking async MoE slice uploads currently in flight on `bg_copy_stream`.
    #[inline]
    pub fn bg_warm_in_flight(&self) -> usize {
        self.gpu_moe_pool.in_flight_count()
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn cuda_context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn gpu_static_2d(&self) -> &HashMap<TensorId, GpuMla2dWeight> {
        &self.gpu_static_2d
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn gpu_pinned_slices(&self) -> &HashMap<(TensorId, usize), GpuMla2dWeight> {
        &self.gpu_pinned_slices
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn gpu_moe_pool(&self) -> &GpuMoeSlicePool {
        &self.gpu_moe_pool
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn gpu_moe_pool_mut(&mut self) -> &mut GpuMoeSlicePool {
        &mut self.gpu_moe_pool
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn vec_scratch_buffers(
        &self,
    ) -> Option<(&CudaDeviceBuffer, &CudaDeviceBuffer, usize, usize)> {
        match (&self.d_vec_in, &self.d_vec_out) {
            (Some(di), Some(do_)) => Some((di, do_, self.vec_in_cap, self.vec_out_cap)),
            _ => None,
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn record_decode_host_syncs(&self, syncs: u64) {
        self.last_decode_host_syncs.store(syncs, Ordering::Relaxed);
        self.total_decode_host_syncs
            .fetch_add(syncs, Ordering::Relaxed);
        self.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
    }

    /// Concurrent GPU-VRAM + CPU-DDR5 Hybrid MoE Overlap execution for DeepSeek-V4.1 & MLA:
    /// 1. Partitions `routed_selected` (in canonical ascending `expert_id` order) into
    ///    `(gpu_resident, cpu_ddr5_or_cold)` without blocking on host copies.
    /// 2. Launches ALL `gpu_resident` routed expert GEMVs (and the shared expert when all 3 of
    ///    its matrices are GPU-resident in `gpu_static_2d`) asynchronously on `stream` FIRST,
    ///    followed by an async D2H copy of the per-expert GPU output slots into pinned host RAM.
    /// 3. Concurrently executes ALL `cpu_ddr5_or_cold` routed experts (and CPU shared expert if
    ///    not GPU-resident) on host CPU (DDR5 / NVMe) while the GPU executes in parallel, then
    ///    triggers non-blocking async LFU promotion on `bg_copy_stream` for hot misses.
    /// 4. Performs AT MOST ONE `cuStreamSynchronize(stream)` (`0` if all experts ran on CPU) and
    ///    merges GPU + CPU expert outputs into `ffn_acc_out[..d_emb]` in **exact canonical
    ///    ascending `expert_id` FP32 order**, followed by the shared expert.
    ///
    /// Pass `d_normed_in: Some(ptr)` when `normed_in` is already resident on GPU to avoid even
    /// the small H2D upload of the input activation vector. Returns host sync count (`0` or `1`).
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn execute_dsv41_moe_hybrid_overlapped<
        W: CpuTypedWeightReader + GpuMlaPreloadSource,
    >(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        layer: &ValidatedLayerContract,
        weights: &W,
        normed_in: &[f32],
        d_normed_in: Option<CudaDevicePtr>,
        routed_selected: &[(usize, f32)],
        d_emb: usize,
        ffn_acc_out: &mut [f32],
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<u64, String> {
        let ValidatedFfn::Moe {
            router_cfg,
            experts,
            expert_dim,
            swiglu_clamp_exp,
            shared,
            swiglu_clamp_shexp,
            ..
        } = &layer.ffn
        else {
            return Err(format!("layer {} is not MoE", layer.layer_idx));
        };

        if normed_in.len() < d_emb || ffn_acc_out.len() < d_emb {
            return Err(format!(
                "execute_dsv41_moe_hybrid_overlapped: buffer len < d_emb={d_emb}"
            ));
        }

        // Poll completed non-blocking async promotions before partitioning so freshly landed
        // slices are immediately eligible for GPU execution.
        let _ = self.poll_bg_warm_completions();

        let ed = *expert_dim;
        let act_kind = layer.ffn_activation;
        let is_llama4_input_scale = router_cfg.gating_func == MoeGatingFunc::Llama4InputScale;

        // Guarantee canonical ascending `expert_id` order regardless of caller ordering.
        let mut routed_sorted: Vec<(usize, f32)> = routed_selected.to_vec();
        if !routed_sorted.windows(2).all(|w| w[0].0 <= w[1].0) {
            routed_sorted.sort_unstable_by_key(|&(eid, _)| eid);
        }

        // Check shared expert scale & GPU residency upfront so we reserve 1 GPU slot if eligible.
        let (shared_scale, shared_can_gpu) = if let Some(sh) = shared {
            let sdim = sh.shared_dim;
            let sh_scale = if let Some(gi) = sh.gate_inp_sigmoid {
                weights.read_1d_f32(gi, &mut self.cpu_scratch.shexp_gate_inp[..d_emb])?;
                let mut dot = 0.0_f64;
                for (&g, &x) in self.cpu_scratch.shexp_gate_inp[..d_emb]
                    .iter()
                    .zip(&normed_in[..d_emb])
                {
                    dot += (g as f64) * (x as f64);
                }
                sigmoid_f32(dot as f32)
            } else {
                1.0
            };
            let sh_gpu = self.d_moe_gate.is_some()
                && self.d_moe_up.is_some()
                && self.d_moe_slots.is_some()
                && (d_normed_in.is_some() || (self.d_vec_in.is_some() && d_emb <= self.vec_in_cap))
                && sdim <= self.moe_ffn_cap
                && self.moe_slot_cap >= 1
                && matches!(
                    (
                        self.gpu_static_2d.get(&sh.gate),
                        self.gpu_static_2d.get(&sh.up),
                        self.gpu_static_2d.get(&sh.down),
                    ),
                    (Some(gw), Some(uw), Some(dw))
                        if gw.cols as usize == d_emb
                            && gw.rows as usize == sdim
                            && uw.cols as usize == d_emb
                            && uw.rows as usize == sdim
                            && dw.cols as usize == sdim
                            && dw.rows as usize == d_emb
                );
            (sh_scale, sh_gpu)
        } else {
            (1.0, false)
        };

        let can_gpu_routed = !is_llama4_input_scale
            && self.d_moe_gate.is_some()
            && self.d_moe_up.is_some()
            && self.d_moe_slots.is_some()
            && (d_normed_in.is_some() || (self.d_vec_in.is_some() && d_emb <= self.vec_in_cap))
            && ed <= self.moe_ffn_cap;
        let max_routed_gpu_slots = self
            .moe_slot_cap
            .saturating_sub(if shared_can_gpu { 1 } else { 0 });

        // 1. Partition routed experts into `(local_gpu_resident, remote_gpu_resident, cpu_ddr5_or_cold)`.
        let remote_pool = self.remote_moe_pool.clone();
        if let Some(ref pool) = remote_pool {
            pool.mark_forward_active();
            if let Some(tel) = telemetry {
                tel.remote_moe_uploads_total
                    .store(pool.remote_uploads_total(), Ordering::Relaxed);
            }
        }
        let layer_idx_u16 = layer.layer_idx as u16;
        let mut routed_placements: Vec<OverlapSlotPlacement> =
            Vec::with_capacity(routed_sorted.len());
        let mut gpu_routed: Vec<(usize, f32, usize)> = Vec::with_capacity(routed_sorted.len());
        let mut remote_batches: Vec<RemoteMoeBatchExec> = Vec::new();
        let mut cpu_routed: Vec<(usize, f32, usize)> = Vec::with_capacity(routed_sorted.len());
        let mut promote_candidates: Vec<(TensorId, usize, usize, u32)> = Vec::new();
        let mut next_gpu_slot = 0usize;
        let mut next_cpu_slot = 0usize;

        for &(eid, w) in &routed_sorted {
            let out_scale = if is_llama4_input_scale { 1.0 } else { w };
            let triple_gpu_ready = if can_gpu_routed && next_gpu_slot < max_routed_gpu_slots {
                match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let gk = (*gate_exps, eid);
                        let uk = (*up_exps, eid);
                        let dk = (*down_exps, eid);
                        matches!(
                            (
                                self.gpu_moe_pool.entries.get(&gk),
                                self.gpu_moe_pool.entries.get(&uk),
                                self.gpu_moe_pool.entries.get(&dk),
                            ),
                            (Some(gw), Some(uw), Some(dw))
                                if gw.cols as usize == d_emb
                                    && gw.rows as usize == ed
                                    && uw.cols as usize == d_emb
                                    && uw.rows as usize == ed
                                    && dw.cols as usize == ed
                                    && dw.rows as usize == d_emb
                        )
                    }
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let gid = gate_exps[eid];
                        let uid = up_exps[eid];
                        let did = down_exps[eid];
                        let lookup = |tid: TensorId| {
                            self.gpu_static_2d
                                .get(&tid)
                                .or_else(|| self.gpu_moe_pool.entries.get(&(tid, 0)))
                        };
                        matches!(
                            (lookup(gid), lookup(uid), lookup(did)),
                            (Some(gw), Some(uw), Some(dw))
                                if gw.cols as usize == d_emb
                                    && gw.rows as usize == ed
                                    && uw.cols as usize == d_emb
                                    && uw.rows as usize == ed
                                    && dw.cols as usize == ed
                                    && dw.rows as usize == d_emb
                        )
                    }
                }
            } else {
                false
            };

            if triple_gpu_ready {
                let slot = next_gpu_slot;
                next_gpu_slot += 1;
                if let ExpertStorageBinding::Packed3D {
                    gate_exps,
                    up_exps,
                    down_exps,
                } = experts
                {
                    for key in [(*gate_exps, eid), (*up_exps, eid), (*down_exps, eid)] {
                        if let Some(gw) = self.gpu_moe_pool.entries.get_mut(&key) {
                            gw.hits = gw.hits.saturating_add(1);
                        }
                    }
                }
                if let Some(tel) = telemetry {
                    tel.moe_cache_hits_total.fetch_add(3, Ordering::Relaxed);
                }
                routed_placements.push(OverlapSlotPlacement::Gpu { slot });
                gpu_routed.push((eid, out_scale, slot));
            } else {
                let slot = next_cpu_slot;
                next_cpu_slot += 1;
                let remote_peer = if !is_llama4_input_scale
                    && matches!(experts, ExpertStorageBinding::Packed3D { .. })
                {
                    remote_pool
                        .as_ref()
                        .and_then(|p| p.lookup_eligible_peer(layer_idx_u16, eid as u16))
                } else {
                    None
                };

                if let Some(peer_idx) = remote_peer {
                    routed_placements.push(OverlapSlotPlacement::Cpu { slot });
                    if let Some(batch) =
                        remote_batches.iter_mut().find(|b| b.peer_idx == peer_idx)
                    {
                        batch.experts.push((eid as u16, out_scale, slot));
                    } else {
                        remote_batches.push(RemoteMoeBatchExec {
                            peer_idx,
                            experts: vec![(eid as u16, out_scale, slot)],
                        });
                    }
                } else {
                    if let ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } = experts
                    {
                        if self.gpu_moe_pool.max_entries > 0 {
                            for (tid, exp_rows) in
                                [(*gate_exps, ed), (*up_exps, ed), (*down_exps, d_emb)]
                            {
                                let key = (tid, eid);
                                if let Some(gw) = self.gpu_moe_pool.entries.get_mut(&key) {
                                    gw.hits = gw.hits.saturating_add(1);
                                    if let Some(tel) = telemetry {
                                        tel.moe_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                                    }
                                } else {
                                    let seen = self.gpu_moe_pool.record_access(key);
                                    if let Some(tel) = telemetry {
                                        tel.moe_cache_misses_total.fetch_add(1, Ordering::Relaxed);
                                    }
                                    promote_candidates.push((tid, eid, exp_rows, seen));
                                }
                            }
                        }
                    }
                    routed_placements.push(OverlapSlotPlacement::Cpu { slot });
                    cpu_routed.push((eid, w, slot));
                }
            }
        }

        let shared_placement = if shared.is_some() {
            if shared_can_gpu {
                let slot = next_gpu_slot;
                next_gpu_slot += 1;
                Some(OverlapSlotPlacement::Gpu { slot })
            } else {
                let slot = next_cpu_slot;
                next_cpu_slot += 1;
                Some(OverlapSlotPlacement::Cpu { slot })
            }
        } else {
            None
        };

        let total_gpu_slots = next_gpu_slot;
        let total_cpu_slots = next_cpu_slot;
        let mut used_pinned_d2h = false;

        // 2. LAUNCH ALL GPU-RESIDENT EXPERTS (+ SHARED EXPERT) ASYNCHRONOUSLY FIRST (0 syncs!).
        if total_gpu_slots > 0 {
            let d_x_ptr = if let Some(ptr) = d_normed_in {
                ptr
            } else {
                let d_in = self
                    .d_vec_in
                    .as_ref()
                    .ok_or_else(|| "execute_dsv41_moe_hybrid_overlapped: missing d_vec_in".to_string())?;
                let x_nbytes = d_emb * 4;
                let x_bytes = unsafe {
                    std::slice::from_raw_parts(normed_in.as_ptr() as *const u8, x_nbytes)
                };
                if let Some(ref mut pinned_in) = self.h_vec_in {
                    if pinned_in.len() >= x_nbytes {
                        pinned_in.as_mut_slice()[..x_nbytes].copy_from_slice(x_bytes);
                        memcpy_h2d_async(
                            &self.ctx,
                            d_in.dev_ptr(),
                            &pinned_in.as_slice()[..x_nbytes],
                            stream,
                        )?;
                    } else {
                        memcpy_h2d_async(&self.ctx, d_in.dev_ptr(), x_bytes, stream)?;
                    }
                } else {
                    memcpy_h2d_async(&self.ctx, d_in.dev_ptr(), x_bytes, stream)?;
                }
                d_in.dev_ptr()
            };

            let d_gate_ptr = self.d_moe_gate.as_ref().unwrap().dev_ptr();
            let d_up_ptr = self.d_moe_up.as_ref().unwrap().dev_ptr();
            let d_slots_base = self.d_moe_slots.as_ref().unwrap().dev_ptr();

            for &(eid, out_scale, slot) in &gpu_routed {
                let d_slot_ptr =
                    CudaDevicePtr(d_slots_base.as_raw() + (slot * d_emb * 4) as u64);
                let (gw, uw, dw) = match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => (
                        &self.gpu_moe_pool.entries[&(*gate_exps, eid)],
                        &self.gpu_moe_pool.entries[&(*up_exps, eid)],
                        &self.gpu_moe_pool.entries[&(*down_exps, eid)],
                    ),
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let lookup = |tid: TensorId| {
                            self.gpu_static_2d
                                .get(&tid)
                                .or_else(|| self.gpu_moe_pool.entries.get(&(tid, 0)))
                                .unwrap()
                        };
                        (
                            lookup(gate_exps[eid]),
                            lookup(up_exps[eid]),
                            lookup(down_exps[eid]),
                        )
                    }
                };
                unsafe {
                    gw.launch_gemv(dispatcher, stream, d_x_ptr, d_gate_ptr, 0, 1.0)?;
                    uw.launch_gemv(dispatcher, stream, d_x_ptr, d_up_ptr, 0, 1.0)?;
                    launch_dsv41_ffn_activation_gpu(
                        dispatcher,
                        stream,
                        act_kind,
                        d_gate_ptr,
                        d_up_ptr,
                        d_gate_ptr,
                        ed as u32,
                        *swiglu_clamp_exp,
                    )?;
                    dw.launch_gemv(dispatcher, stream, d_gate_ptr, d_slot_ptr, 0, out_scale)?;
                }
            }

            if let (Some(sh), Some(OverlapSlotPlacement::Gpu { slot })) = (shared, shared_placement)
            {
                let sdim = sh.shared_dim;
                let d_slot_ptr =
                    CudaDevicePtr(d_slots_base.as_raw() + (slot * d_emb * 4) as u64);
                let sh_g = &self.gpu_static_2d[&sh.gate];
                let sh_u = &self.gpu_static_2d[&sh.up];
                let sh_d = &self.gpu_static_2d[&sh.down];
                unsafe {
                    sh_g.launch_gemv(dispatcher, stream, d_x_ptr, d_gate_ptr, 0, 1.0)?;
                    sh_u.launch_gemv(dispatcher, stream, d_x_ptr, d_up_ptr, 0, 1.0)?;
                    launch_dsv41_ffn_activation_gpu(
                        dispatcher,
                        stream,
                        act_kind,
                        d_gate_ptr,
                        d_up_ptr,
                        d_gate_ptr,
                        sdim as u32,
                        *swiglu_clamp_shexp,
                    )?;
                    sh_d.launch_gemv(dispatcher, stream, d_gate_ptr, d_slot_ptr, 0, shared_scale)?;
                }
            }

            // Enqueue async D2H of all GPU expert output slots on `stream` before CPU work starts.
            let gpu_out_nbytes = total_gpu_slots * d_emb * 4;
            if let Some(ref mut pinned_out) = self.h_moe_gpu_out {
                if pinned_out.len() >= gpu_out_nbytes
                    && (pinned_out.host_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>())
                {
                    memcpy_d2h_async(
                        &self.ctx,
                        &mut pinned_out.as_mut_slice()[..gpu_out_nbytes],
                        d_slots_base,
                        stream,
                    )?;
                    used_pinned_d2h = true;
                }
            }
        }

        // 3. CONCURRENTLY EXECUTE REMOTE GDDR7 MoE EXPERTS + LOCAL CPU EXPERTS WHILE LOCAL GPU RUNS!
        if total_cpu_slots > 0 {
            let needed_cpu_f32 = total_cpu_slots * d_emb;
            if self.host_moe_cpu_slots.len() < needed_cpu_f32 {
                self.host_moe_cpu_slots.resize(needed_cpu_f32, 0.0);
            }

            let has_local_cpu_work = !cpu_routed.is_empty()
                || matches!(shared_placement, Some(OverlapSlotPlacement::Cpu { .. }));
            let remote_results = if !remote_batches.is_empty() {
                if let Some(ref pool) = remote_pool {
                    if !has_local_cpu_work {
                        pool.exec_batches_inline(
                            layer_idx_u16,
                            d_emb as u32,
                            ed as u32,
                            act_kind,
                            *swiglu_clamp_exp,
                            &normed_in[..d_emb],
                            &remote_batches,
                        )
                    } else {
                        pool.exec_batches_overlapped(
                            layer_idx_u16,
                            d_emb as u32,
                            ed as u32,
                            act_kind,
                            *swiglu_clamp_exp,
                            &normed_in[..d_emb],
                            &remote_batches,
                            || {
                                if let ExpertStorageBinding::Packed3D {
                                    gate_exps,
                                    up_exps,
                                    down_exps,
                                } = experts
                                {
                                    if !cpu_routed.is_empty() {
                                        let mut eids = [0usize; 32];
                                        let n = cpu_routed.len().min(eids.len());
                                        for (i, &(eid, _, _)) in
                                            cpu_routed.iter().take(n).enumerate()
                                        {
                                            eids[i] = eid;
                                        }
                                        weights.prefetch_moe_slices(
                                            *gate_exps,
                                            *up_exps,
                                            *down_exps,
                                            &eids[..n],
                                        );
                                    }
                                }

                                let cpu_t0 = std::time::Instant::now();
                                for &(eid, w, cpu_slot) in &cpu_routed {
                                    let x_in: &[f32] = if is_llama4_input_scale {
                                        for (dst, &x) in self.cpu_scratch.scaled_in[..d_emb]
                                            .iter_mut()
                                            .zip(&normed_in[..d_emb])
                                        {
                                            *dst = x * w;
                                        }
                                        &self.cpu_scratch.scaled_in[..d_emb]
                                    } else {
                                        &normed_in[..d_emb]
                                    };
                                    let out_scale = if is_llama4_input_scale { 1.0 } else { w };
                                    let slot_dst = &mut self.host_moe_cpu_slots
                                        [cpu_slot * d_emb..(cpu_slot + 1) * d_emb];
                                    slot_dst.fill(0.0);

                                    match experts {
                                        ExpertStorageBinding::Packed3D {
                                            gate_exps,
                                            up_exps,
                                            down_exps,
                                        } => {
                                            weights.matvec_3d_slice(
                                                *gate_exps,
                                                eid,
                                                false,
                                                x_in,
                                                &mut self.cpu_scratch.ffn_gate[..ed],
                                            )?;
                                            weights.matvec_3d_slice(
                                                *up_exps,
                                                eid,
                                                false,
                                                x_in,
                                                &mut self.cpu_scratch.ffn_up[..ed],
                                            )?;
                                            for i in 0..ed {
                                                self.cpu_scratch.ffn_gate[i] =
                                                    apply_ffn_activation_f32(
                                                        act_kind,
                                                        self.cpu_scratch.ffn_gate[i],
                                                        self.cpu_scratch.ffn_up[i],
                                                        *swiglu_clamp_exp,
                                                    );
                                            }
                                            weights.matvec_3d_slice(
                                                *down_exps,
                                                eid,
                                                false,
                                                &self.cpu_scratch.ffn_gate[..ed],
                                                slot_dst,
                                            )?;
                                            if out_scale != 1.0 {
                                                for v in slot_dst.iter_mut() {
                                                    *v *= out_scale;
                                                }
                                            }
                                        }
                                        ExpertStorageBinding::UnfusedPerExpert {
                                            gate_exps,
                                            up_exps,
                                            down_exps,
                                        } => {
                                            weights.matvec_2d(
                                                gate_exps[eid],
                                                x_in,
                                                &mut self.cpu_scratch.ffn_gate[..ed],
                                            )?;
                                            weights.matvec_2d(
                                                up_exps[eid],
                                                x_in,
                                                &mut self.cpu_scratch.ffn_up[..ed],
                                            )?;
                                            for i in 0..ed {
                                                self.cpu_scratch.ffn_gate[i] =
                                                    apply_ffn_activation_f32(
                                                        act_kind,
                                                        self.cpu_scratch.ffn_gate[i],
                                                        self.cpu_scratch.ffn_up[i],
                                                        *swiglu_clamp_exp,
                                                    );
                                            }
                                            weights.matvec_2d(
                                                down_exps[eid],
                                                &self.cpu_scratch.ffn_gate[..ed],
                                                slot_dst,
                                            )?;
                                            if out_scale != 1.0 {
                                                for v in slot_dst.iter_mut() {
                                                    *v *= out_scale;
                                                }
                                            }
                                        }
                                    }
                                }
                                if !cpu_routed.is_empty() {
                                    pool.record_local_miss_us(
                                        cpu_t0.elapsed().as_micros() as u64,
                                        cpu_routed.len(),
                                    );
                                }

                                if let (
                                    Some(sh),
                                    Some(OverlapSlotPlacement::Cpu { slot: cpu_slot }),
                                ) = (shared, shared_placement)
                                {
                                    let sdim = sh.shared_dim;
                                    let slot_dst = &mut self.host_moe_cpu_slots
                                        [cpu_slot * d_emb..(cpu_slot + 1) * d_emb];
                                    slot_dst.fill(0.0);
                                    weights.matvec_2d(
                                        sh.gate,
                                        &normed_in[..d_emb],
                                        &mut self.cpu_scratch.ffn_gate[..sdim],
                                    )?;
                                    weights.matvec_2d(
                                        sh.up,
                                        &normed_in[..d_emb],
                                        &mut self.cpu_scratch.ffn_up[..sdim],
                                    )?;
                                    for i in 0..sdim {
                                        self.cpu_scratch.ffn_gate[i] = apply_ffn_activation_f32(
                                            act_kind,
                                            self.cpu_scratch.ffn_gate[i],
                                            self.cpu_scratch.ffn_up[i],
                                            *swiglu_clamp_shexp,
                                        );
                                    }
                                    weights.matvec_2d(
                                        sh.down,
                                        &self.cpu_scratch.ffn_gate[..sdim],
                                        slot_dst,
                                    )?;
                                    if shared_scale != 1.0 {
                                        for v in slot_dst.iter_mut() {
                                            *v *= shared_scale;
                                        }
                                    }
                                }
                                Ok(())
                            },
                        )?
                    }
                } else {
                    Vec::new()
                }
            } else {
                if let ExpertStorageBinding::Packed3D {
                    gate_exps,
                    up_exps,
                    down_exps,
                } = experts
                {
                    if !cpu_routed.is_empty() {
                        let mut eids = [0usize; 32];
                        let n = cpu_routed.len().min(eids.len());
                        for (i, &(eid, _, _)) in cpu_routed.iter().take(n).enumerate() {
                            eids[i] = eid;
                        }
                        weights.prefetch_moe_slices(*gate_exps, *up_exps, *down_exps, &eids[..n]);
                    }
                }

                let cpu_t0 = std::time::Instant::now();
                for &(eid, w, cpu_slot) in &cpu_routed {
                    let x_in: &[f32] = if is_llama4_input_scale {
                        for (dst, &x) in self.cpu_scratch.scaled_in[..d_emb]
                            .iter_mut()
                            .zip(&normed_in[..d_emb])
                        {
                            *dst = x * w;
                        }
                        &self.cpu_scratch.scaled_in[..d_emb]
                    } else {
                        &normed_in[..d_emb]
                    };
                    let out_scale = if is_llama4_input_scale { 1.0 } else { w };
                    let slot_dst =
                        &mut self.host_moe_cpu_slots[cpu_slot * d_emb..(cpu_slot + 1) * d_emb];
                    slot_dst.fill(0.0);

                    match experts {
                        ExpertStorageBinding::Packed3D {
                            gate_exps,
                            up_exps,
                            down_exps,
                        } => {
                            weights.matvec_3d_slice(
                                *gate_exps,
                                eid,
                                false,
                                x_in,
                                &mut self.cpu_scratch.ffn_gate[..ed],
                            )?;
                            weights.matvec_3d_slice(
                                *up_exps,
                                eid,
                                false,
                                x_in,
                                &mut self.cpu_scratch.ffn_up[..ed],
                            )?;
                            for i in 0..ed {
                                self.cpu_scratch.ffn_gate[i] = apply_ffn_activation_f32(
                                    act_kind,
                                    self.cpu_scratch.ffn_gate[i],
                                    self.cpu_scratch.ffn_up[i],
                                    *swiglu_clamp_exp,
                                );
                            }
                            weights.matvec_3d_slice(
                                *down_exps,
                                eid,
                                false,
                                &self.cpu_scratch.ffn_gate[..ed],
                                slot_dst,
                            )?;
                            if out_scale != 1.0 {
                                for v in slot_dst.iter_mut() {
                                    *v *= out_scale;
                                }
                            }
                        }
                        ExpertStorageBinding::UnfusedPerExpert {
                            gate_exps,
                            up_exps,
                            down_exps,
                        } => {
                            weights.matvec_2d(
                                gate_exps[eid],
                                x_in,
                                &mut self.cpu_scratch.ffn_gate[..ed],
                            )?;
                            weights.matvec_2d(
                                up_exps[eid],
                                x_in,
                                &mut self.cpu_scratch.ffn_up[..ed],
                            )?;
                            for i in 0..ed {
                                self.cpu_scratch.ffn_gate[i] = apply_ffn_activation_f32(
                                    act_kind,
                                    self.cpu_scratch.ffn_gate[i],
                                    self.cpu_scratch.ffn_up[i],
                                    *swiglu_clamp_exp,
                                );
                            }
                            weights.matvec_2d(
                                down_exps[eid],
                                &self.cpu_scratch.ffn_gate[..ed],
                                slot_dst,
                            )?;
                            if out_scale != 1.0 {
                                for v in slot_dst.iter_mut() {
                                    *v *= out_scale;
                                }
                            }
                        }
                    }
                }
                if let Some(ref pool) = remote_pool {
                    if !cpu_routed.is_empty() {
                        pool.record_local_miss_us(
                            cpu_t0.elapsed().as_micros() as u64,
                            cpu_routed.len(),
                        );
                    }
                }

                if let (Some(sh), Some(OverlapSlotPlacement::Cpu { slot: cpu_slot })) =
                    (shared, shared_placement)
                {
                    let sdim = sh.shared_dim;
                    let slot_dst =
                        &mut self.host_moe_cpu_slots[cpu_slot * d_emb..(cpu_slot + 1) * d_emb];
                    slot_dst.fill(0.0);
                    weights.matvec_2d(
                        sh.gate,
                        &normed_in[..d_emb],
                        &mut self.cpu_scratch.ffn_gate[..sdim],
                    )?;
                    weights.matvec_2d(
                        sh.up,
                        &normed_in[..d_emb],
                        &mut self.cpu_scratch.ffn_up[..sdim],
                    )?;
                    for i in 0..sdim {
                        self.cpu_scratch.ffn_gate[i] = apply_ffn_activation_f32(
                            act_kind,
                            self.cpu_scratch.ffn_gate[i],
                            self.cpu_scratch.ffn_up[i],
                            *swiglu_clamp_shexp,
                        );
                    }
                    weights.matvec_2d(
                        sh.down,
                        &self.cpu_scratch.ffn_gate[..sdim],
                        slot_dst,
                    )?;
                    if shared_scale != 1.0 {
                        for v in slot_dst.iter_mut() {
                            *v *= shared_scale;
                        }
                    }
                }
                Vec::new()
            };

            // Unpack remote GPU outputs into their canonical `host_moe_cpu_slots`; any evicted
            // or failed expert seamlessly falls back to local CPU (100% bit-exact, zero errors).
            if !remote_batches.is_empty() {
                let mut remote_fallback: Vec<(usize, f32, usize)> = Vec::new();
                for (batch_idx, batch) in remote_batches.iter().enumerate() {
                    let res = remote_results.get(batch_idx);
                    let mask = res.map(|r| r.executed_mask).unwrap_or(0);
                    let outputs = res.map(|r| r.outputs.as_slice()).unwrap_or(&[]);
                    let mut out_cursor = 0usize;
                    for (bit, &(eid_u16, out_scale, cpu_slot)) in batch.experts.iter().enumerate() {
                        if (mask & (1u64 << bit)) != 0
                            && (out_cursor + 1) * d_emb <= outputs.len()
                        {
                            self.host_moe_cpu_slots[cpu_slot * d_emb..(cpu_slot + 1) * d_emb]
                                .copy_from_slice(
                                    &outputs[out_cursor * d_emb..(out_cursor + 1) * d_emb],
                                );
                            out_cursor += 1;
                            if let Some(tel) = telemetry {
                                tel.moe_cache_hits_total.fetch_add(3, Ordering::Relaxed);
                                tel.remote_moe_hits_total.fetch_add(1, Ordering::Relaxed);
                                if let Some(ref p) = remote_pool {
                                    tel.remote_moe_uploads_total
                                        .store(p.remote_uploads_total(), Ordering::Relaxed);
                                }
                            }
                        } else {
                            remote_fallback.push((eid_u16 as usize, out_scale, cpu_slot));
                        }
                    }
                }
                if !remote_fallback.is_empty() {
                    if let ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } = experts
                    {
                        for (eid, out_scale, cpu_slot) in remote_fallback {
                            let slot_dst = &mut self.host_moe_cpu_slots
                                [cpu_slot * d_emb..(cpu_slot + 1) * d_emb];
                            slot_dst.fill(0.0);
                            weights.matvec_3d_slice(
                                *gate_exps,
                                eid,
                                false,
                                &normed_in[..d_emb],
                                &mut self.cpu_scratch.ffn_gate[..ed],
                            )?;
                            weights.matvec_3d_slice(
                                *up_exps,
                                eid,
                                false,
                                &normed_in[..d_emb],
                                &mut self.cpu_scratch.ffn_up[..ed],
                            )?;
                            for i in 0..ed {
                                self.cpu_scratch.ffn_gate[i] = apply_ffn_activation_f32(
                                    act_kind,
                                    self.cpu_scratch.ffn_gate[i],
                                    self.cpu_scratch.ffn_up[i],
                                    *swiglu_clamp_exp,
                                );
                            }
                            weights.matvec_3d_slice(
                                *down_exps,
                                eid,
                                false,
                                &self.cpu_scratch.ffn_gate[..ed],
                                slot_dst,
                            )?;
                            if out_scale != 1.0 {
                                for v in slot_dst.iter_mut() {
                                    *v *= out_scale;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Zero-copy, zero-I/O hot miss enqueue for Remote GDDR7 MoE Expert Tier (~40 bytes/ref).
        // Actual weight loading and TCP upload run on the background thread during quiet LAN
        // windows (>200 ms idle) so StoreExpert NEVER head-of-line blocks live ExecMoeExperts!
        if let Some(ref pool) = remote_pool {
            if !is_llama4_input_scale && !cpu_routed.is_empty() && pool.has_upload_capacity() {
                if let ExpertStorageBinding::Packed3D {
                    gate_exps,
                    up_exps,
                    down_exps,
                } = experts
                {
                    for &(eid, _, _) in &cpu_routed {
                        pool.try_enqueue_ref(RemoteExpertUploadRef {
                            layer_idx: layer_idx_u16,
                            expert_id: eid as u16,
                            gate_tid: *gate_exps,
                            up_tid: *up_exps,
                            down_tid: *down_exps,
                            d_emb: d_emb as u32,
                            ed: ed as u32,
                        });
                    }
                }
            }
        }

        // Kick off non-blocking async LFU promotion on `bg_copy_stream` for hot cold-miss slices
        // (strictly AFTER CPU finished reading them; eviction waits GPU-side on `stream` event).
        // Prioritize experts that ALREADY have 1 or 2 slices resident in GDDR7 VRAM so we complete
        // runnable `(gate, up, down)` triples first instead of stranding partial triples!
        if promote_candidates.len() > 1 {
            if let ExpertStorageBinding::Packed3D {
                gate_exps,
                up_exps,
                down_exps,
            } = experts
            {
                let pool_ref = &self.gpu_moe_pool;
                promote_candidates.sort_by_key(|&(_, eid, _, seen)| {
                    let have = usize::from(pool_ref.entries.contains_key(&(*gate_exps, eid)))
                        + usize::from(pool_ref.entries.contains_key(&(*up_exps, eid)))
                        + usize::from(pool_ref.entries.contains_key(&(*down_exps, eid)));
                    (std::cmp::Reverse(have), std::cmp::Reverse(seen))
                });
            }
        }
        for (tid, eid, exp_rows, seen_hits) in promote_candidates {
            let key = (tid, eid);
            if !self.gpu_moe_pool.can_potentially_admit(key, seen_hits) {
                continue;
            }
            let gpu_moe_pool = &mut self.gpu_moe_pool;
            let outcome = weights
                .with_3d_slice_bytes(
                    tid,
                    eid,
                    exp_rows,
                    &mut self.slice_scratch_bytes,
                    |bytes, rows, cols, quant, layout| {
                        if !gpu_moe_pool.should_admit(key, seen_hits, bytes.len()) {
                            return AdmitOutcome::Rejected;
                        }
                        gpu_moe_pool.admit(
                            key,
                            bytes,
                            rows,
                            cols,
                            quant,
                            layout,
                            seen_hits,
                            Some(stream),
                            false,
                        )
                    },
                )
                .unwrap_or(AdmitOutcome::Rejected);
            match outcome {
                AdmitOutcome::EnqueuedAsync { bytes } | AdmitOutcome::AdmittedSync { bytes } => {
                    weights.evict_host_3d_slice(tid, eid);
                    if let Some(tel) = telemetry {
                        tel.moe_cache_bytes_uploaded_total
                            .fetch_add(bytes as u64, Ordering::Relaxed);
                    }
                }
                AdmitOutcome::DeferredBusy => break,
                AdmitOutcome::AlreadyResident
                | AdmitOutcome::AlreadyInFlight
                | AdmitOutcome::Rejected => {}
            }
        }

        // 4. ONE SINGLE STREAM SYNC + EXACT CANONICAL ASCENDING FP32 MERGE.
        let mut syncs = 0u64;
        if total_gpu_slots > 0 {
            sync_cuda_stream(&self.ctx, stream)?;
            syncs = 1;
            if !used_pinned_d2h {
                let needed_gpu_f32 = total_gpu_slots * d_emb;
                if self.host_moe_gpu_fallback.len() < needed_gpu_f32 {
                    self.host_moe_gpu_fallback.resize(needed_gpu_f32, 0.0);
                }
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.host_moe_gpu_fallback.as_mut_ptr() as *mut u8,
                        needed_gpu_f32 * 4,
                    )
                };
                self.d_moe_slots
                    .as_ref()
                    .unwrap()
                    .copy_to_host_sync(dst_bytes)
                    .map_err(|e| format!("dsv41 moe fallback d2h: {e}"))?;
            }
        }

        let gpu_out_f32: &[f32] = if total_gpu_slots == 0 {
            &[]
        } else if used_pinned_d2h {
            let pinned_out = self.h_moe_gpu_out.as_ref().unwrap();
            unsafe {
                std::slice::from_raw_parts(
                    pinned_out.host_ptr() as *const f32,
                    total_gpu_slots * d_emb,
                )
            }
        } else {
            &self.host_moe_gpu_fallback[..total_gpu_slots * d_emb]
        };

        merge_overlapped_moe_canonical_f32(
            &routed_placements,
            shared_placement,
            gpu_out_f32,
            &self.host_moe_cpu_slots,
            d_emb,
            &mut ffn_acc_out[..d_emb],
        );

        Ok(syncs)
    }

    /// Mean host synchronization roundtrips per decode token (`cuStreamSynchronize` / `ctx.synchronize`).
    #[inline]
    pub fn host_syncs_per_decode_token(&self) -> f64 {
        let toks = self.total_decode_tokens.load(Ordering::Relaxed);
        if toks == 0 {
            0.0
        } else {
            (self.total_decode_host_syncs.load(Ordering::Relaxed) as f64) / (toks as f64)
        }
    }

    /// Host synchronizations recorded during the most recent decode token.
    #[inline]
    pub fn last_decode_host_syncs(&self) -> u64 {
        self.last_decode_host_syncs.load(Ordering::Relaxed)
    }

    /// Cumulative host synchronizations across all decode tokens.
    #[inline]
    pub fn total_decode_host_syncs(&self) -> u64 {
        self.total_decode_host_syncs.load(Ordering::Relaxed)
    }

    pub fn gpu_mla_layer_count(&self) -> usize {
        self.gpu_mla_layer_count
    }

    /// Attaches a Remote GDDR7 MoE Expert Tier (`oflo-rpc`) pool for overflow routed experts.
    pub fn attach_remote_moe_pool(&mut self, pool: Arc<RemoteMoePool>) {
        self.remote_moe_pool = Some(pool);
    }

    /// Returns the approximate number of MoE experts per layer that fit in local primary GPU VRAM,
    /// used to offset remote worker pre-warming so cluster GPUs hold disjoint expert sets.
    pub fn local_moe_experts_per_layer(&self) -> usize {
        let total_triples = self.gpu_moe_pool.max_entries / 3;
        let n_layers = self.mla_layers.len().max(1);
        (total_triples / n_layers).max(8)
    }

    pub fn rollback_seq(&mut self, contract: &ValidatedModelContract, seq_id: u32, new_kv_len: usize) {
        let _ = self.try_rollback_seq(contract, seq_id, new_kv_len);
    }

    /// Rolls back sequence KV/compressed-KV state, returning `Err` if a DeepSeek-V4.1 odd-position
    /// truncation exceeded `PendingRollbackRing` capacity and required a full cache reset.
    pub fn try_rollback_seq(
        &mut self,
        contract: &ValidatedModelContract,
        seq_id: u32,
        new_kv_len: usize,
    ) -> Result<(), String> {
        if let Some(st) = self.cpu_states.get_mut(&seq_id) {
            st.try_rollback(contract, new_kv_len)?;
        }
        Ok(())
    }

    /// Executes a contiguous slice of validated MLA / DeepSeek-V4.1 layers `layer_range`
    /// in-place on `hidden_io` (`[batch_tokens * stream_w]`) for unified stage dispatch
    /// (local, distributed `--rpc`, failover, and `oflo-rpc` workers).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layer_range<W: CpuTypedWeightReader + GpuMlaPreloadSource>(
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
        let hc_mult = contract.dsv41_hc_mult.unwrap_or(1);
        let stream_w = d_emb * hc_mult;
        if hidden_io.len() < batch_tokens * stream_w {
            return Err(format!(
                "MlaGpuRuntime::forward_layer_range: hidden_io len {} < {}",
                hidden_io.len(),
                batch_tokens * stream_w
            ));
        }
        if start_pos + batch_tokens > self.max_seq_len {
            return Err(format!(
                "MlaGpuRuntime::forward_layer_range end_pos={} > max_seq_len={}",
                start_pos + batch_tokens,
                self.max_seq_len
            ));
        }

        let lo = layer_range.start.min(contract.n_layer);
        let hi = layer_range.end.min(contract.n_layer);
        if contract.dsv41_hc_mult.is_some() {
            self.drain_bg_warm_slices(if batch_tokens == 1 { 3 } else { 6 });
        }
        let active_layers_clone = self.active_layers.clone();
        let cpu_state = self
            .cpu_states
            .entry(seq_id)
            .or_insert_with(|| {
                CpuTypedState::new_for_layer_range(contract, self.max_seq_len, active_layers_clone)
            });

        if contract.dsv41_hc_mult.is_some() {
            // DeepSeek-V4.1 4-stream mHC stage slice: accelerate 2D/3D/MoE matvecs via GPU reader when available
            if let (Some(ref d_in), Some(ref d_out)) = (&self.d_vec_in, &self.d_vec_out) {
                let pool_cell = RefCell::new(&mut self.gpu_moe_pool);
                let tmp_buf = RefCell::new(Vec::with_capacity(d_emb.max(4096)));
                let slice_scratch = RefCell::new(&mut self.slice_scratch_bytes);
                let h_in_cell = RefCell::new(&mut self.h_vec_in);
                let h_out_cell = RefCell::new(&mut self.h_vec_out);
                let sync_counter = AtomicU64::new(0);
                let gpu_reader = Dsv41GpuWeightReader {
                    inner: weights,
                    ctx: &self.ctx,
                    dispatcher,
                    stream,
                    gpu_2d: &self.gpu_static_2d,
                    gpu_pinned_slices: &self.gpu_pinned_slices,
                    gpu_moe_pool: &pool_cell,
                    tmp_buf: &tmp_buf,
                    slice_scratch: &slice_scratch,
                    d_in,
                    d_out,
                    h_in: &h_in_cell,
                    h_out: &h_out_cell,
                    in_cap: self.vec_in_cap,
                    out_cap: self.vec_out_cap,
                    telemetry,
                    host_syncs: &sync_counter,
                    bg_warm_admitted: &self.bg_warm_admitted,
                };
                forward_contract_layer_range(
                    contract,
                    &gpu_reader,
                    cpu_state,
                    &mut self.cpu_scratch,
                    start_pos,
                    lo..hi,
                    hidden_io,
                    batch_tokens,
                    compute_lm_head,
                    logits_out,
                )?;
                let n_syncs = sync_counter.load(Ordering::Relaxed);
                if batch_tokens == 1 {
                    self.last_decode_host_syncs.store(n_syncs, Ordering::Relaxed);
                    self.total_decode_host_syncs.fetch_add(n_syncs, Ordering::Relaxed);
                    self.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
                }
                let _ = self.poll_bg_warm_completions();
            } else {
                forward_contract_layer_range(
                    contract,
                    weights,
                    cpu_state,
                    &mut self.cpu_scratch,
                    start_pos,
                    lo..hi,
                    hidden_io,
                    batch_tokens,
                    compute_lm_head,
                    logits_out,
                )?;
            }
            return Ok(());
        }

        // Standard DeepSeek-V2/V3 absorbed MLA stage slice
        let loader = MlaMoeLoaderAdapter(weights);
        for ti in 0..batch_tokens {
            let pos = start_pos + ti;
            let row = &mut hidden_io[ti * stream_w..ti * stream_w + d_emb];
            self.cpu_scratch.hidden[..d_emb].copy_from_slice(row);
            for il in lo..hi {
                let layer = &contract.layers[il];
                if let (Some(ref gl), Some(ref sc), ValidatedMixer::Mla(ref m)) =
                    (&self.mla_layers[il], &self.scratch, &layer.mixer)
                {
                    self.cpu_scratch.residual[..d_emb]
                        .copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                    execute_gpu_absorbed_mla_attention(
                        &self.ctx,
                        dispatcher,
                        stream,
                        layer,
                        m,
                        gl,
                        sc,
                        &mut self.cpu_scratch,
                        d_emb,
                        pos,
                    )?;
                    for i in 0..d_emb {
                        self.cpu_scratch.hidden[i] =
                            self.cpu_scratch.residual[i] + self.cpu_scratch.proj_out[i];
                    }
                    self.cpu_scratch.residual[..d_emb]
                        .copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
                    crate::runtime_cpu_typed::apply_norm_kind_f32(
                        &self.cpu_scratch.residual[..d_emb],
                        layer.ffn_norm,
                        layer.ffn_norm_kind,
                        weights,
                        &mut self.cpu_scratch.norm_w,
                        &mut self.cpu_scratch.bias_tmp,
                        &mut self.cpu_scratch.normed,
                    )?;
                    if matches!(layer.ffn, crate::contract::ValidatedFfn::Moe { .. })
                        && self.shared_moe_pool.capacity() > 0
                    {
                        self.shared_moe_pool.execute_moe_ffn_hybrid(
                            &self.ctx,
                            dispatcher,
                            stream,
                            layer,
                            weights,
                            &loader,
                            &mut self.cpu_scratch,
                            d_emb,
                            pos,
                            telemetry,
                            &mut None,
                        )?;
                    } else {
                        run_ffn_only_cpu(layer, weights, &mut self.cpu_scratch, d_emb, pos, &mut None)?;
                    }
                    for i in 0..d_emb {
                        self.cpu_scratch.hidden[i] =
                            self.cpu_scratch.residual[i] + self.cpu_scratch.ffn_acc[i];
                    }
                } else {
                    forward_standard_layer(
                        layer,
                        weights,
                        &mut cpu_state.layers[il],
                        &mut self.cpu_scratch,
                        pos,
                        &mut None,
                    )?;
                }
            }
            row.copy_from_slice(&self.cpu_scratch.hidden[..d_emb]);
        }

        if compute_lm_head {
            if let Some(out) = logits_out {
                out.resize(batch_tokens * contract.vocab_size, 0.0);
                lm_head_typed(
                    contract,
                    weights,
                    &mut self.cpu_scratch,
                    hidden_io,
                    batch_tokens,
                    out,
                )?;
            }
        }
        Ok(())
    }

    /// Batched prefill / multi-token forward pass for DeepSeek-V4.1 & MLA:
    /// runs layer-major grouped MoE batching when `tokens.len() > 1 && dsv41` so every cold
    /// expert is loaded ONCE per prompt batch instead of `tokens.len()` times (`3-15x` faster TTFT).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tokens<W: CpuTypedWeightReader + GpuMlaPreloadSource>(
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
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<(), String> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(());
        }
        let vocab = contract.vocab_size;
        // Short interactive prompts (`n_tok <= 32`) with chained GPU buffers run through our
        // mega-fused `forward_token` path (~3 WDDM syncs/layer + pinned DMA + overlapped GPU/CPU
        // MoE) instead of unchained `Dsv41GpuWeightReader` (~35 syncs/layer).
        if n_tok == 1
            || contract.dsv41_hc_mult.is_none()
            || (n_tok <= 32 && self.dsv41_gpu_bufs.is_some())
        {
            let mut scratch_row = vec![0.0_f32; vocab];
            for (ti, &tok) in tokens.iter().enumerate() {
                let pos = start_pos + ti;
                let need_logits = compute_lm_head && (return_all_logits || ti + 1 == n_tok);
                let dst: &mut [f32] = if return_all_logits && compute_lm_head {
                    &mut logits_dst[ti * vocab..(ti + 1) * vocab]
                } else if compute_lm_head && ti + 1 == n_tok {
                    &mut logits_dst[..vocab]
                } else {
                    &mut scratch_row[..vocab]
                };
                self.forward_token(
                    dispatcher,
                    stream,
                    contract,
                    weights,
                    seq_id,
                    tok,
                    pos,
                    need_logits,
                    dst,
                    None,
                    telemetry,
                )?;
            }
            return Ok(());
        }

        if start_pos + n_tok > self.max_seq_len {
            return Err(format!(
                "MlaGpuRuntime batch end_pos={} > max_seq_len={}",
                start_pos + n_tok,
                self.max_seq_len
            ));
        }

        let d_emb = contract.d_emb;
        self.drain_bg_warm_slices(6);
        let cpu_state = self
            .cpu_states
            .entry(seq_id)
            .or_insert_with(|| CpuTypedState::new(contract, self.max_seq_len));
        let mut hidden_out_flat = vec![0.0_f32; n_tok * d_emb];

        if let (Some(ref d_in), Some(ref d_out)) = (&self.d_vec_in, &self.d_vec_out) {
            let pool_cell = RefCell::new(&mut self.gpu_moe_pool);
            let tmp_buf = RefCell::new(Vec::with_capacity(d_emb.max(4096)));
            let slice_scratch = RefCell::new(&mut self.slice_scratch_bytes);
            let h_in_cell = RefCell::new(&mut self.h_vec_in);
            let h_out_cell = RefCell::new(&mut self.h_vec_out);
            let sync_counter = AtomicU64::new(0);
            let gpu_reader = Dsv41GpuWeightReader {
                inner: weights,
                ctx: &self.ctx,
                dispatcher,
                stream,
                gpu_2d: &self.gpu_static_2d,
                gpu_pinned_slices: &self.gpu_pinned_slices,
                gpu_moe_pool: &pool_cell,
                tmp_buf: &tmp_buf,
                slice_scratch: &slice_scratch,
                d_in,
                d_out,
                h_in: &h_in_cell,
                h_out: &h_out_cell,
                in_cap: self.vec_in_cap,
                out_cap: self.vec_out_cap,
                telemetry,
                host_syncs: &sync_counter,
                bg_warm_admitted: &self.bg_warm_admitted,
            };
            forward_dsv41_trunk_batch(
                contract,
                &gpu_reader,
                cpu_state,
                &mut self.cpu_scratch,
                tokens,
                start_pos,
                &mut hidden_out_flat,
            )?;

            if !compute_lm_head {
                return Ok(());
            }
            weights.read_1d_f32(contract.output_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
            let range = if return_all_logits { 0..n_tok } else { (n_tok - 1)..n_tok };
            for ti in range {
                crate::arch::rms_norm_offset_f32(
                    &hidden_out_flat[ti * d_emb..(ti + 1) * d_emb],
                    &self.cpu_scratch.norm_w[..d_emb],
                    contract.output_norm_spec.eps,
                    contract.output_norm_spec.weight_offset,
                    &mut self.cpu_scratch.normed[..d_emb],
                );
                let out_slice = if return_all_logits {
                    &mut logits_dst[ti * vocab..(ti + 1) * vocab]
                } else {
                    &mut logits_dst[..vocab]
                };
                gpu_reader.matvec_2d(
                    contract.lm_head,
                    &self.cpu_scratch.normed[..d_emb],
                    out_slice,
                )?;
                crate::arch::logit_scale_softcap_f32(
                    out_slice,
                    contract.logit_scale,
                    contract.final_logit_softcap,
                );
            }
            Ok(())
        } else {
            forward_dsv41_trunk_batch(
                contract,
                weights,
                cpu_state,
                &mut self.cpu_scratch,
                tokens,
                start_pos,
                &mut hidden_out_flat,
            )?;
            if !compute_lm_head {
                return Ok(());
            }
            weights.read_1d_f32(contract.output_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
            let range = if return_all_logits { 0..n_tok } else { (n_tok - 1)..n_tok };
            for ti in range {
                crate::arch::rms_norm_offset_f32(
                    &hidden_out_flat[ti * d_emb..(ti + 1) * d_emb],
                    &self.cpu_scratch.norm_w[..d_emb],
                    contract.output_norm_spec.eps,
                    contract.output_norm_spec.weight_offset,
                    &mut self.cpu_scratch.normed[..d_emb],
                );
                let out_slice = if return_all_logits {
                    &mut logits_dst[ti * vocab..(ti + 1) * vocab]
                } else {
                    &mut logits_dst[..vocab]
                };
                weights.matvec_2d(
                    contract.lm_head,
                    &self.cpu_scratch.normed[..d_emb],
                    out_slice,
                )?;
                crate::arch::logit_scale_softcap_f32(
                    out_slice,
                    contract.logit_scale,
                    contract.final_logit_softcap,
                );
            }
            Ok(())
        }
    }

    /// Executes one token forward pass for DeepSeek-V2/V3 or DeepSeek-V4.1, accelerating
    /// GPU-resident absorbed MLA layers via quantized 3D `mla_head_{absorb_q,expand_v}_f32` +
    /// `mla_decode_sm120` and seamlessly executing DeepSeek-V4.1 / hybrid cold experts / overflow
    /// layers on Zen 5 AVX-512 CPU via [`runtime_cpu_typed`].
    #[allow(clippy::too_many_arguments)]
    pub fn forward_token<W: CpuTypedWeightReader + GpuMlaPreloadSource>(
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
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<(), String> {
        let d_emb = contract.d_emb;
        if pos >= self.max_seq_len {
            return Err(format!(
                "MlaGpuRuntime pos={pos} >= max_seq_len={}",
                self.max_seq_len
            ));
        }

        self.drain_bg_warm_slices(6);
        {
            let cpu_state = self
                .cpu_states
                .entry(seq_id)
                .or_insert_with(|| CpuTypedState::new(contract, self.max_seq_len));
            if cpu_state.token_history.len() <= pos {
                cpu_state.token_history.resize(pos + 1, 0);
            }
            cpu_state.token_history[pos] = token_id as i32;
        }

        weights.gather_row_f32(
            contract.tok_embd,
            token_id as usize,
            &mut self.cpu_scratch.hidden[..d_emb],
        )?;
        emit_parity_tap(
            &mut tap,
            ParityStage::T1Embedding,
            None,
            "embd",
            pos,
            &self.cpu_scratch.hidden[..d_emb],
        );

        let token_syncs = AtomicU64::new(0);

        if contract.dsv41_hc_mult.is_some() {
            // DeepSeek-V4.1: chained GDDR7 device-buffer trunk (`dsv41_gpu_trunk`) + concurrent
            // GPU-VRAM / CPU-DDR5 overlapped MoE execution (`execute_dsv41_moe_hybrid_overlapped`),
            // eliminating ~85-92% of per-token host sync stalls while preserving exact parity.
            if self.dsv41_gpu_bufs.is_some()
                && (!self.gpu_static_2d.is_empty()
                    || !self.gpu_pinned_slices.is_empty()
                    || self.gpu_moe_pool.max_entries > 0)
            {
                self.forward_dsv41_trunk_chained(
                    dispatcher,
                    stream,
                    contract,
                    weights,
                    seq_id,
                    token_id,
                    pos,
                    &mut tap,
                    telemetry,
                    &token_syncs,
                )?;
            } else if let (Some(ref d_in), Some(ref d_out)) = (&self.d_vec_in, &self.d_vec_out) {
                let cpu_state = self
                    .cpu_states
                    .get_mut(&seq_id)
                    .expect("cpu_state initialized");
                if !self.gpu_static_2d.is_empty()
                    || !self.gpu_pinned_slices.is_empty()
                    || self.gpu_moe_pool.max_entries > 0
                {
                    let pool_cell = RefCell::new(&mut self.gpu_moe_pool);
                    let tmp_buf = RefCell::new(Vec::with_capacity(d_emb.max(4096)));
                    let slice_scratch = RefCell::new(&mut self.slice_scratch_bytes);
                    let h_in_cell = RefCell::new(&mut self.h_vec_in);
                    let h_out_cell = RefCell::new(&mut self.h_vec_out);
                    let gpu_reader = Dsv41GpuWeightReader {
                        inner: weights,
                        ctx: &self.ctx,
                        dispatcher,
                        stream,
                        gpu_2d: &self.gpu_static_2d,
                        gpu_pinned_slices: &self.gpu_pinned_slices,
                        gpu_moe_pool: &pool_cell,
                        tmp_buf: &tmp_buf,
                        slice_scratch: &slice_scratch,
                        d_in,
                        d_out,
                        h_in: &h_in_cell,
                        h_out: &h_out_cell,
                        in_cap: self.vec_in_cap,
                        out_cap: self.vec_out_cap,
                        telemetry,
                        host_syncs: &token_syncs,
                        bg_warm_admitted: &self.bg_warm_admitted,
                    };
                    forward_dsv41_trunk(
                        contract,
                        &gpu_reader,
                        cpu_state,
                        &mut self.cpu_scratch,
                        token_id,
                        pos,
                        &mut tap,
                    )?;
                } else {
                    forward_dsv41_trunk(
                        contract,
                        weights,
                        cpu_state,
                        &mut self.cpu_scratch,
                        token_id,
                        pos,
                        &mut tap,
                    )?;
                }
            } else {
                let cpu_state = self
                    .cpu_states
                    .get_mut(&seq_id)
                    .expect("cpu_state initialized");
                forward_dsv41_trunk(
                    contract,
                    weights,
                    cpu_state,
                    &mut self.cpu_scratch,
                    token_id,
                    pos,
                    &mut tap,
                )?;
            }
        } else {
            let cpu_state = self
                .cpu_states
                .get_mut(&seq_id)
                .expect("cpu_state initialized");
            // DeepSeek-V2/V3: use GPU absorbed MLA kernel on VRAM-resident layers + CPU for FFN/MoE/overflow
            for il in 0..contract.n_layer {
                let layer = &contract.layers[il];
                if let (Some(ref gl), Some(ref sc), ValidatedMixer::Mla(m)) =
                    (&self.mla_layers[il], &self.scratch, &layer.mixer)
                {
                    execute_gpu_absorbed_mla_attention(
                        &self.ctx,
                        dispatcher,
                        stream,
                        layer,
                        m,
                        gl,
                        sc,
                        &mut self.cpu_scratch,
                        d_emb,
                        pos,
                    )?;
                    token_syncs.fetch_add(1, Ordering::Relaxed);
                    // Add residual & run layer FFN/MoE via exact canonical CPU path
                    for i in 0..d_emb {
                        self.cpu_scratch.hidden[i] += self.cpu_scratch.proj_out[i];
                    }
                    weights.read_1d_f32(layer.ffn_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
                    crate::arch::rms_norm_offset_f32(
                        &self.cpu_scratch.hidden[..d_emb],
                        &self.cpu_scratch.norm_w[..d_emb],
                        layer.ffn_norm_spec.eps,
                        layer.ffn_norm_spec.weight_offset,
                        &mut self.cpu_scratch.normed[..d_emb],
                    );
                    // Reuse canonical CPU layer FFN (handles dense + 256/384E MoE + shared expert)
                    // by calling `forward_standard_layer` only on layers without GPU MLA, or
                    // running FFN directly here:
                    run_ffn_only_cpu(layer, weights, &mut self.cpu_scratch, d_emb, pos, &mut tap)?;
                    for i in 0..d_emb {
                        self.cpu_scratch.hidden[i] += self.cpu_scratch.ffn_acc[i];
                    }
                } else {
                    forward_standard_layer(
                        layer,
                        weights,
                        &mut cpu_state.layers[il],
                        &mut self.cpu_scratch,
                        pos,
                        &mut tap,
                    )?;
                }
            }
        }

        if !compute_lm_head {
            return Ok(());
        }

        // Final norm + LM head (prefer chained 1-sync GDDR7 `run_final_norm_and_lm_head_gpu`)
        let logits = &mut logits_out[..contract.vocab_size];
        let mut lm_head_done = false;
        if let (Some(ref bufs), Some(lm_w)) =
            (&self.dsv41_gpu_bufs, self.gpu_static_2d.get(&contract.lm_head))
        {
            if bufs.has_norm_weight_1d(contract.output_norm)
                && lm_w.cols as usize == d_emb
                && lm_w.rows as usize == contract.vocab_size
            {
                bufs.run_final_norm_and_lm_head_gpu(
                    &self.ctx,
                    dispatcher,
                    stream,
                    &self.cpu_scratch.hidden[..d_emb],
                    contract.output_norm,
                    contract.output_norm_spec,
                    lm_w.as_matrix_ref(),
                    contract.logit_scale,
                    contract.final_logit_softcap,
                    logits,
                    Some(&token_syncs),
                )?;
                lm_head_done = true;
            }
        }
        if !lm_head_done {
            weights.read_1d_f32(contract.output_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
            crate::arch::rms_norm_offset_f32(
                &self.cpu_scratch.hidden[..d_emb],
                &self.cpu_scratch.norm_w[..d_emb],
                contract.output_norm_spec.eps,
                contract.output_norm_spec.weight_offset,
                &mut self.cpu_scratch.normed[..d_emb],
            );
            if let (Some(ref d_in), Some(ref d_out)) = (&self.d_vec_in, &self.d_vec_out) {
                if self.gpu_static_2d.contains_key(&contract.lm_head) {
                    let pool_cell = RefCell::new(&mut self.gpu_moe_pool);
                    let tmp_buf = RefCell::new(Vec::with_capacity(d_emb.max(4096)));
                    let slice_scratch = RefCell::new(&mut self.slice_scratch_bytes);
                    let h_in_cell = RefCell::new(&mut self.h_vec_in);
                    let h_out_cell = RefCell::new(&mut self.h_vec_out);
                    let gpu_reader = Dsv41GpuWeightReader {
                        inner: weights,
                        ctx: &self.ctx,
                        dispatcher,
                        stream,
                        gpu_2d: &self.gpu_static_2d,
                        gpu_pinned_slices: &self.gpu_pinned_slices,
                        gpu_moe_pool: &pool_cell,
                        tmp_buf: &tmp_buf,
                        slice_scratch: &slice_scratch,
                        d_in,
                        d_out,
                        h_in: &h_in_cell,
                        h_out: &h_out_cell,
                        in_cap: self.vec_in_cap,
                        out_cap: self.vec_out_cap,
                        telemetry,
                        host_syncs: &token_syncs,
                        bg_warm_admitted: &self.bg_warm_admitted,
                    };
                    gpu_reader.matvec_2d(
                        contract.lm_head,
                        &self.cpu_scratch.normed[..d_emb],
                        logits,
                    )?;
                } else {
                    weights.matvec_2d(
                        contract.lm_head,
                        &self.cpu_scratch.normed[..d_emb],
                        logits,
                    )?;
                }
            } else {
                weights.matvec_2d(
                    contract.lm_head,
                    &self.cpu_scratch.normed[..d_emb],
                    logits,
                )?;
            }
            crate::arch::logit_scale_softcap_f32(
                logits,
                contract.logit_scale,
                contract.final_logit_softcap,
            );
        }
        let _ = self.poll_bg_warm_completions();
        let n_syncs = token_syncs.load(Ordering::Relaxed);
        self.last_decode_host_syncs.store(n_syncs, Ordering::Relaxed);
        self.total_decode_host_syncs
            .fetch_add(n_syncs, Ordering::Relaxed);
        self.total_decode_tokens.fetch_add(1, Ordering::Relaxed);
        emit_parity_tap(&mut tap, ParityStage::T6Logits, None, "result_output", pos, logits);
        Ok(())
    }

    /// Chained zero-intermediate-sync GPU+Hybrid trunk for DeepSeek-V4.1 (`deepseek41`):
    /// uses [`Dsv41GpuDeviceBuffers`] for QKV, grouped `wo_a -> wo_b`, mHC mix projections, and
    /// pre-FFN norm + router, paired with [`Self::execute_dsv41_moe_hybrid_overlapped`] for
    /// concurrent GPU-VRAM + CPU-DDR5 MoE execution (exact canonical ascending FP32 parity).
    #[allow(clippy::too_many_arguments)]
    fn forward_dsv41_trunk_chained<W: CpuTypedWeightReader + GpuMlaPreloadSource>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        seq_id: u32,
        token_id: u32,
        pos: usize,
        tap: &mut Option<&mut dyn ParityTapSink>,
        telemetry: Option<&EngineTelemetry>,
        token_syncs: &AtomicU64,
    ) -> Result<(), String> {
        let mut cpu_state = self
            .cpu_states
            .remove(&seq_id)
            .unwrap_or_else(|| CpuTypedState::new(contract, self.max_seq_len));
        let res = self.forward_dsv41_trunk_chained_inner(
            dispatcher,
            stream,
            contract,
            weights,
            &mut cpu_state,
            token_id,
            pos,
            tap,
            telemetry,
            token_syncs,
        );
        self.cpu_states.insert(seq_id, cpu_state);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_dsv41_trunk_chained_inner<W: CpuTypedWeightReader + GpuMlaPreloadSource>(
        &mut self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        contract: &ValidatedModelContract,
        weights: &W,
        state: &mut CpuTypedState,
        token_id: u32,
        pos: usize,
        tap: &mut Option<&mut dyn ParityTapSink>,
        telemetry: Option<&EngineTelemetry>,
        token_syncs: &AtomicU64,
    ) -> Result<(), String> {
        let d_emb = contract.d_emb;
        let hc_dim = 4 * d_emb;
        dsv41_hc_init(
            &self.cpu_scratch.hidden[..d_emb],
            &mut self.cpu_scratch.hc_streams[..hc_dim],
        );

        let mut pre_prev = [0.0_f32; 4];
        let mut has_pre_prev = false;
        let mut attn_pre = [0.0_f32; 4];
        let mut attn_post = [0.0_f32; 4];
        let mut attn_comb = [0.0_f32; 16];
        let mut ffn_pre = [0.0_f32; 4];
        let mut ffn_post = [0.0_f32; 4];
        let mut ffn_comb = [0.0_f32; 16];
        let mut wo_a_refs: Vec<Dsv41GpuMatrixRef> = Vec::with_capacity(16);
        let mut normed_ffn_copy = vec![0.0_f32; d_emb];
        let mut ffn_acc_tmp = vec![0.0_f32; d_emb];
        let mut routed_copy: Vec<(usize, f32)> = Vec::with_capacity(16);
        let mut comp_latent_buf: Vec<f32> = Vec::new();
        let mut comp_ik_buf: Vec<f32> = Vec::new();
        let mut cand_blocks_copy: Vec<usize> = Vec::with_capacity(32);
        let mut topk_tmp: Vec<usize> = Vec::with_capacity(512);
        let mut cand_out_tmp: Vec<usize> = Vec::with_capacity(32);

        for il in 0..contract.n_layer {
            let layer = &contract.layers[il];
            let ValidatedMixer::DeepSeek41(ref d41) = layer.mixer else {
                return Err(format!("expected DeepSeek41 mixer at layer {il}"));
            };

            // Optional Engram conditional memory injection on 4-stream `hc_streams`.
            if let (Some(e_idx), Some(ekv_id), Some(eg_id), Some(ecfg), Some(ple_id)) = (
                d41.engram_module_idx,
                d41.engram_kv,
                d41.engram_gate,
                contract.dsv41_engram.as_ref(),
                contract.per_layer_tok_embd,
            ) {
                let n_prev = ecfg.ngram_size.saturating_sub(1);
                let hist_start = pos.saturating_sub(n_prev);
                let n_cols = ecfg.n_cols();
                if pos >= n_prev {
                    let prev_slice = &state.token_history[hist_start..pos];
                    ecfg.hash_token_into(
                        e_idx,
                        Some(token_id as i32),
                        pos,
                        prev_slice,
                        &mut self.cpu_scratch.engram_ids[..n_cols],
                    );
                } else {
                    let mut tmp_prev = [-1_i32; 16];
                    let pad_left = n_prev - pos;
                    tmp_prev[pad_left..(pos + pad_left)]
                        .copy_from_slice(&state.token_history[..pos]);
                    ecfg.hash_token_into(
                        e_idx,
                        Some(token_id as i32),
                        pos,
                        &tmp_prev[..n_prev],
                        &mut self.cpu_scratch.engram_ids[..n_cols],
                    );
                }
                let hdim = ecfg.head_dim;
                for c in 0..n_cols {
                    let row_id = self.cpu_scratch.engram_ids[c] as usize;
                    weights.gather_row_f32(
                        ple_id,
                        row_id,
                        &mut self.cpu_scratch.engram_rows[c * hdim..(c + 1) * hdim],
                    )?;
                }
                dsv41_matvec_2d_gpu_or_cpu(
                    &self.ctx,
                    &self.gpu_static_2d,
                    self.d_vec_in.as_ref(),
                    self.d_vec_out.as_ref(),
                    &mut self.h_vec_in,
                    &mut self.h_vec_out,
                    self.vec_in_cap,
                    self.vec_out_cap,
                    dispatcher,
                    stream,
                    weights,
                    ekv_id,
                    &self.cpu_scratch.engram_rows[..n_cols * hdim],
                    &mut self.cpu_scratch.engram_kv_out[..5 * d_emb],
                    token_syncs,
                )?;
                weights.read_1d_f32(eg_id, &mut self.cpu_scratch.engram_gate_w[..4 * d_emb])?;
                dsv41_engram_apply_f32(
                    &mut self.cpu_scratch.hc_streams[..hc_dim],
                    &self.cpu_scratch.engram_kv_out[..5 * d_emb],
                    &self.cpu_scratch.engram_gate_w[..4 * d_emb],
                    contract.rms_eps,
                    1.0,
                    &mut self.cpu_scratch.engram_x_norm[..d_emb],
                    &mut self.cpu_scratch.engram_k_norm[..d_emb],
                );
            }

            // 1 + 2. Mega-fused GPU batch: mHC attn mix + attn_norm + Q-LoRA + KV-norm +
            // optional KV compressor & Lightning Indexer projections in ONE single stream sync!
            // `hc_pre_f32` uses `pre_prev` from layer `il-1`, so it is 100% independent of `hc_attn_fn`.
            self.cpu_scratch.hc_residual[..hc_dim]
                .copy_from_slice(&self.cpu_scratch.hc_streams[..hc_dim]);
            if has_pre_prev {
                dsv41_hc_pre_f32(
                    &self.cpu_scratch.hc_streams[..hc_dim],
                    &pre_prev,
                    &mut self.cpu_scratch.hidden[..d_emb],
                );
            } else {
                self.cpu_scratch.hidden[..d_emb]
                    .copy_from_slice(&self.cpu_scratch.hc_streams[..d_emb]);
            }

            let ql = d41.q_lora_rank;
            let hd = d41.head_dim;
            let nh = d41.n_head;
            let want_comp = d41.compress_ratio > 0 && d41.kv_source_layer == il as i32;
            let want_idx = d41.compress_ratio > 0 && d41.topk_source_layer == il as i32;
            let idxh = d41.indexer_n_head;
            let idxd = d41.indexer_head_size;

            let hc_attn_ref = self
                .gpu_static_2d
                .get(&d41.hc_attn_fn)
                .map(|w| w.as_matrix_ref());
            let comp_wkv_ref = if want_comp {
                d41.comp_wkv
                    .and_then(|id| self.gpu_static_2d.get(&id))
                    .map(|w| w.as_matrix_ref())
            } else {
                None
            };
            let comp_wgate_ref = if want_comp {
                d41.comp_wgate
                    .and_then(|id| self.gpu_static_2d.get(&id))
                    .map(|w| w.as_matrix_ref())
            } else {
                None
            };
            let idx_q_ref = if want_idx {
                d41.indexer_attn_q_b
                    .and_then(|id| self.gpu_static_2d.get(&id))
                    .map(|w| w.as_matrix_ref())
            } else {
                None
            };
            let idx_w_ref = if want_idx {
                d41.indexer_proj
                    .and_then(|id| self.gpu_static_2d.get(&id))
                    .map(|w| w.as_matrix_ref())
            } else {
                None
            };

            let need_normed_host = tap.is_some()
                || (want_comp
                    && (comp_wkv_ref.is_none()
                        || (d41.comp_wgate.is_some() && comp_wgate_ref.is_none())))
                || (want_idx && idx_w_ref.is_none());
            let need_q_latent_host = want_idx && idx_q_ref.is_none();

            let mut hc_attn_gpu_done = false;
            let mut comp_wkv_gpu_done = false;
            let mut comp_wgate_gpu_done = false;
            let mut idx_q_gpu_done = false;
            let mut idx_w_gpu_done = false;

            let qkv_gpu_done = if let (Some(ref bufs), Some(wqa), Some(wqb), Some(wkv)) = (
                &self.dsv41_gpu_bufs,
                self.gpu_static_2d.get(&d41.wq_a),
                self.gpu_static_2d.get(&d41.wq_b),
                self.gpu_static_2d.get(&d41.wkv),
            ) {
                if bufs.has_norm_weight_1d(layer.attn_norm)
                    && bufs.has_norm_weight_1d(d41.attn_q_a_norm)
                    && bufs.has_norm_weight_1d(d41.attn_kv_norm)
                {
                    let hc_opt = hc_attn_ref.map(|w| {
                        (
                            &self.cpu_scratch.hc_streams[..hc_dim],
                            w,
                            &mut self.cpu_scratch.hc_mixes[..24],
                        )
                    });
                    let cw_opt = comp_wkv_ref
                        .map(|w| (w, &mut self.cpu_scratch.comp_state_kv[..hd]));
                    let cg_opt = comp_wgate_ref
                        .map(|w| (w, &mut self.cpu_scratch.comp_state_score[..hd]));
                    let iq_opt = idx_q_ref
                        .map(|w| (w, &mut self.cpu_scratch.idx_q[..idxh * idxd]));
                    let iw_opt = idx_w_ref.map(|w| (w, &mut self.cpu_scratch.idx_w[..idxh]));
                    let normed_dst = if need_normed_host {
                        Some(&mut self.cpu_scratch.normed[..d_emb])
                    } else {
                        None
                    };
                    let ql_dst = if need_q_latent_host {
                        Some(&mut self.cpu_scratch.q_latent_norm[..ql])
                    } else {
                        None
                    };

                    bufs.run_hc_and_attn_qkv_chain_gpu(
                        &self.ctx,
                        dispatcher,
                        stream,
                        hc_opt,
                        &self.cpu_scratch.hidden[..d_emb],
                        layer.attn_norm,
                        layer.attn_norm_spec,
                        wqa.as_matrix_ref(),
                        d41.attn_q_a_norm,
                        wqb.as_matrix_ref(),
                        wkv.as_matrix_ref(),
                        d41.attn_kv_norm,
                        contract.rms_eps,
                        cw_opt,
                        cg_opt,
                        iq_opt,
                        iw_opt,
                        normed_dst,
                        &mut self.cpu_scratch.q_buf[..nh * hd],
                        &mut self.cpu_scratch.k_buf[..hd],
                        ql_dst,
                        Some(token_syncs),
                    )?;
                    hc_attn_gpu_done = hc_attn_ref.is_some();
                    comp_wkv_gpu_done = comp_wkv_ref.is_some();
                    comp_wgate_gpu_done = comp_wgate_ref.is_some();
                    idx_q_gpu_done = idx_q_ref.is_some();
                    idx_w_gpu_done = idx_w_ref.is_some();
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !hc_attn_gpu_done {
                if let (Some(ref bufs), Some(hc_w)) = (&self.dsv41_gpu_bufs, hc_attn_ref) {
                    bufs.run_hc_mix_proj_gpu(
                        &self.ctx,
                        dispatcher,
                        stream,
                        &self.cpu_scratch.hc_streams[..hc_dim],
                        hc_w,
                        contract.rms_eps,
                        &mut self.cpu_scratch.hc_mixes[..24],
                        Some(token_syncs),
                    )?;
                } else {
                    rms_norm_unweighted_f32(
                        &self.cpu_scratch.hc_streams[..hc_dim],
                        contract.rms_eps,
                        &mut self.cpu_scratch.hc_flat_norm[..hc_dim],
                    );
                    weights.matvec_2d(
                        d41.hc_attn_fn,
                        &self.cpu_scratch.hc_flat_norm[..hc_dim],
                        &mut self.cpu_scratch.hc_mixes[..24],
                    )?;
                }
            }
            weights.read_1d_f32(d41.hc_attn_scale, &mut self.cpu_scratch.hc_scale[..3])?;
            weights.read_1d_f32(d41.hc_attn_base, &mut self.cpu_scratch.hc_base[..24])?;
            dsv41_hc_mix_f32(
                &self.cpu_scratch.hc_mixes[..24],
                &self.cpu_scratch.hc_scale[..3],
                &self.cpu_scratch.hc_base[..24],
                contract.dsv41_hc_eps,
                contract.dsv41_hc_sinkhorn_iters,
                &mut attn_pre,
                &mut attn_post,
                &mut attn_comb,
            );

            if !qkv_gpu_done {
                weights.read_1d_f32(layer.attn_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
                rms_norm_offset_f32(
                    &self.cpu_scratch.hidden[..d_emb],
                    &self.cpu_scratch.norm_w[..d_emb],
                    layer.attn_norm_spec.eps,
                    layer.attn_norm_spec.weight_offset,
                    &mut self.cpu_scratch.normed[..d_emb],
                );
                dsv41_matvec_2d_gpu_or_cpu(
                    &self.ctx,
                    &self.gpu_static_2d,
                    self.d_vec_in.as_ref(),
                    self.d_vec_out.as_ref(),
                    &mut self.h_vec_in,
                    &mut self.h_vec_out,
                    self.vec_in_cap,
                    self.vec_out_cap,
                    dispatcher,
                    stream,
                    weights,
                    d41.wq_a,
                    &self.cpu_scratch.normed[..d_emb],
                    &mut self.cpu_scratch.q_latent[..ql],
                    token_syncs,
                )?;
                weights.read_1d_f32(d41.attn_q_a_norm, &mut self.cpu_scratch.norm_w[..ql])?;
                rms_norm_offset_f32(
                    &self.cpu_scratch.q_latent[..ql],
                    &self.cpu_scratch.norm_w[..ql],
                    contract.rms_eps,
                    0.0,
                    &mut self.cpu_scratch.q_latent_norm[..ql],
                );
                dsv41_matvec_2d_gpu_or_cpu(
                    &self.ctx,
                    &self.gpu_static_2d,
                    self.d_vec_in.as_ref(),
                    self.d_vec_out.as_ref(),
                    &mut self.h_vec_in,
                    &mut self.h_vec_out,
                    self.vec_in_cap,
                    self.vec_out_cap,
                    dispatcher,
                    stream,
                    weights,
                    d41.wq_b,
                    &self.cpu_scratch.q_latent_norm[..ql],
                    &mut self.cpu_scratch.q_buf[..nh * hd],
                    token_syncs,
                )?;
                dsv41_matvec_2d_gpu_or_cpu(
                    &self.ctx,
                    &self.gpu_static_2d,
                    self.d_vec_in.as_ref(),
                    self.d_vec_out.as_ref(),
                    &mut self.h_vec_in,
                    &mut self.h_vec_out,
                    self.vec_in_cap,
                    self.vec_out_cap,
                    dispatcher,
                    stream,
                    weights,
                    d41.wkv,
                    &self.cpu_scratch.normed[..d_emb],
                    &mut self.cpu_scratch.k_buf[..hd],
                    token_syncs,
                )?;
                weights.read_1d_f32(d41.attn_kv_norm, &mut self.cpu_scratch.norm_w[..hd])?;
                let mut ssq = 0.0_f64;
                for &v in &self.cpu_scratch.k_buf[..hd] {
                    ssq += (v as f64) * (v as f64);
                }
                let inv =
                    (1.0_f64 / ((ssq / (hd as f64)) + (contract.rms_eps as f64)).sqrt()) as f32;
                for d in 0..hd {
                    self.cpu_scratch.k_buf[d] *= inv * self.cpu_scratch.norm_w[d];
                }
            }
            if need_normed_host {
                emit_parity_tap(
                    tap,
                    ParityStage::T2PostNorm,
                    Some(il),
                    "attn_norm",
                    pos,
                    &self.cpu_scratch.normed[..d_emb],
                );
            }

            apply_rope_f32(&mut self.cpu_scratch.q_buf[..nh * hd], nh, hd, pos, &d41.rope_fwd);
            apply_rope_f32(&mut self.cpu_scratch.k_buf[..hd], 1, hd, pos, &d41.rope_fwd);

            {
                let LayerKvState::DeepSeek41(ref mut kv_c) = state.layers[il] else {
                    return Err(format!("expected DeepSeek41 KV cache at layer {il}"));
                };
                kv_c.write_raw(pos, &self.cpu_scratch.k_buf[..hd])?;
            }

            // Ratio-2 KV compression on `kv_source_layer == il`
            if want_comp {
                let ratio = d41.compress_ratio as usize;
                let cw = d41.comp_wkv.ok_or("missing comp_wkv")?;
                let cn = d41.comp_norm.ok_or("missing comp_norm")?;
                let ik_id = d41.indexer_attn_k.ok_or("missing indexer_attn_k")?;
                let ikn_id = d41.indexer_k_norm.ok_or("missing indexer_k_norm")?;

                if !comp_wkv_gpu_done {
                    dsv41_matvec_2d_gpu_or_cpu(
                        &self.ctx,
                        &self.gpu_static_2d,
                        self.d_vec_in.as_ref(),
                        self.d_vec_out.as_ref(),
                        &mut self.h_vec_in,
                        &mut self.h_vec_out,
                        self.vec_in_cap,
                        self.vec_out_cap,
                        dispatcher,
                        stream,
                        weights,
                        cw,
                        &self.cpu_scratch.normed[..d_emb],
                        &mut self.cpu_scratch.comp_state_kv[..hd],
                        token_syncs,
                    )?;
                }
                if let Some(cg) = d41.comp_wgate {
                    if !comp_wgate_gpu_done {
                        dsv41_matvec_2d_gpu_or_cpu(
                            &self.ctx,
                            &self.gpu_static_2d,
                            self.d_vec_in.as_ref(),
                            self.d_vec_out.as_ref(),
                            &mut self.h_vec_in,
                            &mut self.h_vec_out,
                            self.vec_in_cap,
                            self.vec_out_cap,
                            dispatcher,
                            stream,
                            weights,
                            cg,
                            &self.cpu_scratch.normed[..d_emb],
                            &mut self.cpu_scratch.comp_state_score[..hd],
                            token_syncs,
                        )?;
                    }
                } else {
                    self.cpu_scratch.comp_state_score[..hd].fill(0.0);
                }

                let flush_group = {
                    let LayerKvState::DeepSeek41(ref mut kv_c) = state.layers[il] else {
                        return Err(format!("expected DeepSeek41 KV cache at layer {il}"));
                    };
                    if kv_c.push_pending(
                        pos,
                        ratio,
                        &self.cpu_scratch.comp_state_kv[..hd],
                        &self.cpu_scratch.comp_state_score[..hd],
                    ) {
                        Some(kv_c.pending_first_pos)
                    } else {
                        None
                    }
                };
                if let Some(first_pos) = flush_group {
                    weights.read_1d_f32(cn, &mut self.cpu_scratch.comp_norm_w[..hd])?;
                    weights.read_1d_f32(ikn_id, &mut self.cpu_scratch.comp_ik_norm_w[..idxd])?;
                    let LayerKvState::DeepSeek41(ref mut kv_c) = state.layers[il] else {
                        return Err(format!("expected DeepSeek41 KV cache at layer {il}"));
                    };
                    comp_latent_buf.resize(hd, 0.0);
                    comp_ik_buf.resize(idxd, 0.0);
                    dsv41_compress_kv_group_f32(
                        &kv_c.pending_kv[..ratio * hd],
                        &kv_c.pending_score[..ratio * hd],
                        ratio,
                        hd,
                        &self.cpu_scratch.comp_norm_w[..hd],
                        &self.cpu_scratch.comp_ik_norm_w[..idxd],
                        contract.rms_eps,
                        first_pos,
                        &d41.rope_fwd,
                        &d41.rope_idx,
                        |lat, out_ik| {
                            dsv41_matvec_2d_gpu_or_cpu(
                                &self.ctx,
                                &self.gpu_static_2d,
                                self.d_vec_in.as_ref(),
                                self.d_vec_out.as_ref(),
                                &mut self.h_vec_in,
                                &mut self.h_vec_out,
                                self.vec_in_cap,
                                self.vec_out_cap,
                                dispatcher,
                                stream,
                                weights,
                                ik_id,
                                lat,
                                out_ik,
                                token_syncs,
                            )
                        },
                        &mut comp_latent_buf[..hd],
                        &mut comp_ik_buf[..idxd],
                    )?;
                    let cidx = kv_c.comp_len;
                    kv_c.comp_k[cidx * hd..(cidx + 1) * hd].copy_from_slice(&comp_latent_buf[..hd]);
                    kv_c.comp_ik[cidx * idxd..(cidx + 1) * idxd]
                        .copy_from_slice(&comp_ik_buf[..idxd]);
                    kv_c.comp_pos.push(first_pos);
                    kv_c.comp_len += 1;
                    kv_c.pending_count = 0;
                }
            }

            // Lightning Indexer top-k selection on `topk_source_layer == il`
            if want_idx {
                let kv_src = d41.kv_source_layer as usize;
                let iq_id = d41.indexer_attn_q_b.ok_or("missing indexer_attn_q_b")?;
                let iw_id = d41.indexer_proj.ok_or("missing indexer_proj")?;

                if !idx_q_gpu_done {
                    dsv41_matvec_2d_gpu_or_cpu(
                        &self.ctx,
                        &self.gpu_static_2d,
                        self.d_vec_in.as_ref(),
                        self.d_vec_out.as_ref(),
                        &mut self.h_vec_in,
                        &mut self.h_vec_out,
                        self.vec_in_cap,
                        self.vec_out_cap,
                        dispatcher,
                        stream,
                        weights,
                        iq_id,
                        &self.cpu_scratch.q_latent_norm[..ql],
                        &mut self.cpu_scratch.idx_q[..idxh * idxd],
                        token_syncs,
                    )?;
                }
                apply_rope_f32(
                    &mut self.cpu_scratch.idx_q[..idxh * idxd],
                    idxh,
                    idxd,
                    pos,
                    &d41.rope_idx,
                );
                if !idx_w_gpu_done {
                    dsv41_matvec_2d_gpu_or_cpu(
                        &self.ctx,
                        &self.gpu_static_2d,
                        self.d_vec_in.as_ref(),
                        self.d_vec_out.as_ref(),
                        &mut self.h_vec_in,
                        &mut self.h_vec_out,
                        self.vec_in_cap,
                        self.vec_out_cap,
                        dispatcher,
                        stream,
                        weights,
                        iw_id,
                        &self.cpu_scratch.normed[..d_emb],
                        &mut self.cpu_scratch.idx_w[..idxh],
                        token_syncs,
                    )?;
                }

                // Exact llama.cpp (`llama-kv-cache-dsv4.cpp:521`) & DeepSeek-V4.1 reference
                // (`inference/model.py:565`): `n_visible = (pos + 1) / ratio` (`cp + ratio <= pos + 1`).
                let (n_comp, n_vis) = {
                    let LayerKvState::DeepSeek41(ref kv_src_c) = state.layers[kv_src] else {
                        return Err("invalid kv_src cache".into());
                    };
                    let ratio = d41.compress_ratio as usize;
                    let vis = kv_src_c
                        .comp_pos
                        .iter()
                        .take(kv_src_c.comp_len)
                        .take_while(|&&cp| cp + ratio <= pos + 1)
                        .count();
                    (kv_src_c.comp_len, vis)
                };

                cand_blocks_copy.clear();
                let allowed_cand = if d41.uses_cand_blocks {
                    let cs_layer = contract.layers.iter().position(
                        |cl| matches!(&cl.mixer, ValidatedMixer::DeepSeek41(x) if x.is_cand_source),
                    );
                    if let Some(csl) = cs_layer {
                        if let LayerKvState::DeepSeek41(ref csc) = state.layers[csl] {
                            cand_blocks_copy.extend_from_slice(&csc.last_cand_blocks);
                        }
                        Some(cand_blocks_copy.as_slice())
                    } else {
                        None
                    }
                } else {
                    None
                };

                topk_tmp.clear();
                cand_out_tmp.clear();
                {
                    let LayerKvState::DeepSeek41(ref kv_src_c) = state.layers[kv_src] else {
                        return Err("invalid kv_src cache".into());
                    };
                    dsv41_lightning_indexer_select_parallel_f32(
                        &self.cpu_scratch.idx_q[..idxh * idxd],
                        &self.cpu_scratch.idx_w[..idxh],
                        &kv_src_c.comp_ik[..n_comp * idxd],
                        n_comp,
                        n_vis,
                        idxh,
                        idxd,
                        d41.indexer_top_k,
                        d41.is_cand_source,
                        d41.cand_block_size,
                        d41.cand_topk_blocks,
                        allowed_cand,
                        &mut self.cpu_scratch.idx_scores[..n_vis.max(1)],
                        &mut self.cpu_scratch.idx_ranked,
                        &mut self.cpu_scratch.cand_block_scores,
                        &mut cand_out_tmp,
                        &mut topk_tmp,
                        weights.cpu_pool(),
                    );
                }
                if let LayerKvState::DeepSeek41(ref mut self_c) = state.layers[il] {
                    self_c.last_topk.clear();
                    self_c.last_topk.extend_from_slice(&topk_tmp);
                    if d41.is_cand_source {
                        self_c.last_cand_blocks.clear();
                        self_c.last_cand_blocks.extend_from_slice(&cand_out_tmp);
                    }
                }
            }

            // MQA over [raw SWA window | selected compressed rows] + attn_sinks + inverse RoPE
            weights.read_1d_f32(d41.attn_sinks, &mut self.cpu_scratch.attn_sinks[..nh])?;
            {
                let LayerKvState::DeepSeek41(ref raw_c) = state.layers[il] else {
                    return Err("invalid raw cache".into());
                };
                let (comp_slice, sel_slice): (Option<&[f32]>, &[usize]) = if d41.compress_ratio > 0
                    && d41.kv_source_layer >= 0
                    && d41.topk_source_layer >= 0
                {
                    let LayerKvState::DeepSeek41(ref kvs) =
                        state.layers[d41.kv_source_layer as usize]
                    else {
                        return Err("invalid kv source cache".into());
                    };
                    let LayerKvState::DeepSeek41(ref tks) =
                        state.layers[d41.topk_source_layer as usize]
                    else {
                        return Err("invalid topk source cache".into());
                    };
                    (
                        Some(&kvs.comp_k[..kvs.comp_len * hd]),
                        tks.last_topk.as_slice(),
                    )
                } else {
                    (None, &[])
                };
                dsv41_mqa_sinks_and_derope_parallel_f32(
                    &self.cpu_scratch.q_buf[..nh * hd],
                    &raw_c.raw_k[..raw_c.raw_len * hd],
                    pos,
                    d41.swa_window,
                    comp_slice,
                    sel_slice,
                    &self.cpu_scratch.attn_sinks[..nh],
                    nh,
                    hd,
                    &d41.rope_inv,
                    &mut self.cpu_scratch.attn_ctx[..nh * hd],
                    weights.cpu_pool(),
                );
            }
            emit_parity_tap(
                tap,
                ParityStage::T3Attention,
                Some(il),
                "attn_derope",
                pos,
                &self.cpu_scratch.attn_ctx[..nh * hd],
            );

            // Chained GPU grouped `wo_a -> wo_b` (1 sync instead of `og + 1 = 9`!)
            let og = d41.o_group_count;
            let ol = d41.o_lora_rank;
            let g_in = (nh / og) * hd;
            wo_a_refs.clear();
            for g in 0..og {
                if let Some(gw) = self.gpu_pinned_slices.get(&(d41.wo_a, g)) {
                    if gw.cols as usize == g_in && gw.rows as usize == ol {
                        wo_a_refs.push(gw.as_matrix_ref());
                    }
                }
            }
            if wo_a_refs.len() == og {
                if let (Some(ref bufs), Some(wo_b_w)) =
                    (&self.dsv41_gpu_bufs, self.gpu_static_2d.get(&d41.wo_b))
                {
                    bufs.run_grouped_wo_chain_gpu(
                        &self.ctx,
                        dispatcher,
                        stream,
                        &self.cpu_scratch.attn_ctx[..nh * hd],
                        &wo_a_refs,
                        wo_b_w.as_matrix_ref(),
                        &mut self.cpu_scratch.proj_out[..d_emb],
                        Some(token_syncs),
                    )?;
                } else {
                    for g in 0..og {
                        weights.matvec_3d_slice(
                            d41.wo_a,
                            g,
                            false,
                            &self.cpu_scratch.attn_ctx[g * g_in..(g + 1) * g_in],
                            &mut self.cpu_scratch.wo_a_out[g * ol..(g + 1) * ol],
                        )?;
                    }
                    dsv41_matvec_2d_gpu_or_cpu(
                        &self.ctx,
                        &self.gpu_static_2d,
                        self.d_vec_in.as_ref(),
                        self.d_vec_out.as_ref(),
                        &mut self.h_vec_in,
                        &mut self.h_vec_out,
                        self.vec_in_cap,
                        self.vec_out_cap,
                        dispatcher,
                        stream,
                        weights,
                        d41.wo_b,
                        &self.cpu_scratch.wo_a_out[..og * ol],
                        &mut self.cpu_scratch.proj_out[..d_emb],
                        token_syncs,
                    )?;
                }
            } else {
                for g in 0..og {
                    weights.matvec_3d_slice(
                        d41.wo_a,
                        g,
                        false,
                        &self.cpu_scratch.attn_ctx[g * g_in..(g + 1) * g_in],
                        &mut self.cpu_scratch.wo_a_out[g * ol..(g + 1) * ol],
                    )?;
                }
                dsv41_matvec_2d_gpu_or_cpu(
                    &self.ctx,
                    &self.gpu_static_2d,
                    self.d_vec_in.as_ref(),
                    self.d_vec_out.as_ref(),
                    &mut self.h_vec_in,
                    &mut self.h_vec_out,
                    self.vec_in_cap,
                    self.vec_out_cap,
                    dispatcher,
                    stream,
                    weights,
                    d41.wo_b,
                    &self.cpu_scratch.wo_a_out[..og * ol],
                    &mut self.cpu_scratch.proj_out[..d_emb],
                    token_syncs,
                )?;
            }

            // 3. Attention mHC post-update
            dsv41_hc_post_f32(
                &self.cpu_scratch.proj_out[..d_emb],
                &self.cpu_scratch.hc_residual[..hc_dim],
                &attn_post,
                &attn_comb,
                &mut self.cpu_scratch.hc_streams[..hc_dim],
            );

            // 4 + 5. Mega-fused FFN mHC mix + ffn_norm + MoE router in ONE single stream sync!
            // `dsv41_hc_pre_f32` uses `attn_pre` (from Step 1), independent of `hc_ffn_fn`.
            self.cpu_scratch.hc_residual[..hc_dim]
                .copy_from_slice(&self.cpu_scratch.hc_streams[..hc_dim]);
            dsv41_hc_pre_f32(
                &self.cpu_scratch.hc_streams[..hc_dim],
                &attn_pre,
                &mut self.cpu_scratch.hidden[..d_emb],
            );

            let hc_ffn_ref = self
                .gpu_static_2d
                .get(&d41.hc_ffn_fn)
                .map(|w| w.as_matrix_ref());
            let mut hc_ffn_gpu_done = false;
            let mut d_normed_hot: Option<CudaDevicePtr> = None;

            if let ValidatedFfn::Moe {
                router_w,
                n_experts,
                ..
            } = &layer.ffn
            {
                let n_exp = *n_experts;
                if let (Some(ref bufs), Some(rw)) =
                    (&self.dsv41_gpu_bufs, self.gpu_static_2d.get(router_w))
                {
                    if bufs.has_norm_weight_1d(layer.ffn_norm)
                        && rw.cols as usize == d_emb
                        && rw.rows as usize == n_exp
                    {
                        let hc_opt = hc_ffn_ref.map(|w| {
                            (
                                &self.cpu_scratch.hc_streams[..hc_dim],
                                w,
                                &mut self.cpu_scratch.hc_mixes[..24],
                            )
                        });
                        bufs.run_hc_and_ffn_router_gpu(
                            &self.ctx,
                            dispatcher,
                            stream,
                            hc_opt,
                            &self.cpu_scratch.hidden[..d_emb],
                            layer.ffn_norm,
                            layer.ffn_norm_spec,
                            rw.as_matrix_ref(),
                            contract.rms_eps,
                            &mut self.cpu_scratch.router_logits[..n_exp],
                            Some(&mut self.cpu_scratch.normed[..d_emb]),
                            Some(token_syncs),
                        )?;
                        hc_ffn_gpu_done = hc_ffn_ref.is_some();
                        d_normed_hot = Some(bufs.d_normed_ptr());
                    }
                }
            }

            if !hc_ffn_gpu_done {
                if let (Some(ref bufs), Some(hc_w)) = (&self.dsv41_gpu_bufs, hc_ffn_ref) {
                    bufs.run_hc_mix_proj_gpu(
                        &self.ctx,
                        dispatcher,
                        stream,
                        &self.cpu_scratch.hc_streams[..hc_dim],
                        hc_w,
                        contract.rms_eps,
                        &mut self.cpu_scratch.hc_mixes[..24],
                        Some(token_syncs),
                    )?;
                } else {
                    rms_norm_unweighted_f32(
                        &self.cpu_scratch.hc_streams[..hc_dim],
                        contract.rms_eps,
                        &mut self.cpu_scratch.hc_flat_norm[..hc_dim],
                    );
                    weights.matvec_2d(
                        d41.hc_ffn_fn,
                        &self.cpu_scratch.hc_flat_norm[..hc_dim],
                        &mut self.cpu_scratch.hc_mixes[..24],
                    )?;
                }
            }
            weights.read_1d_f32(d41.hc_ffn_scale, &mut self.cpu_scratch.hc_scale[..3])?;
            weights.read_1d_f32(d41.hc_ffn_base, &mut self.cpu_scratch.hc_base[..24])?;
            dsv41_hc_mix_f32(
                &self.cpu_scratch.hc_mixes[..24],
                &self.cpu_scratch.hc_scale[..3],
                &self.cpu_scratch.hc_base[..24],
                contract.dsv41_hc_eps,
                contract.dsv41_hc_sinkhorn_iters,
                &mut ffn_pre,
                &mut ffn_post,
                &mut ffn_comb,
            );
            pre_prev = ffn_pre;
            has_pre_prev = true;

            // 5. Overlapped GPU-VRAM/CPU-DDR5 MoE (or dense FFN)
            match &layer.ffn {
                ValidatedFfn::Moe {
                    router_w,
                    router_bias,
                    router_cfg,
                    n_experts,
                    ..
                } => {
                    let n_exp = *n_experts;
                    if d_normed_hot.is_none() {
                        weights
                            .read_1d_f32(layer.ffn_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
                        rms_norm_offset_f32(
                            &self.cpu_scratch.hidden[..d_emb],
                            &self.cpu_scratch.norm_w[..d_emb],
                            layer.ffn_norm_spec.eps,
                            layer.ffn_norm_spec.weight_offset,
                            &mut self.cpu_scratch.normed[..d_emb],
                        );
                        dsv41_matvec_2d_gpu_or_cpu(
                            &self.ctx,
                            &self.gpu_static_2d,
                            self.d_vec_in.as_ref(),
                            self.d_vec_out.as_ref(),
                            &mut self.h_vec_in,
                            &mut self.h_vec_out,
                            self.vec_in_cap,
                            self.vec_out_cap,
                            dispatcher,
                            stream,
                            weights,
                            *router_w,
                            &self.cpu_scratch.normed[..d_emb],
                            &mut self.cpu_scratch.router_logits[..n_exp],
                            token_syncs,
                        )?;
                    }
                    let bias_opt = if let Some(rb) = router_bias {
                        weights.read_1d_f32(*rb, &mut self.cpu_scratch.router_bias[..n_exp])?;
                        Some(&self.cpu_scratch.router_bias[..n_exp])
                    } else {
                        None
                    };
                    route_moe_canonical_with_scratch_f32(
                        &self.cpu_scratch.router_logits[..n_exp],
                        bias_opt,
                        router_cfg,
                        &mut self.cpu_scratch.router_scratch,
                        &mut self.cpu_scratch.routed_selected,
                    );
                    normed_ffn_copy.copy_from_slice(&self.cpu_scratch.normed[..d_emb]);
                    routed_copy.clear();
                    routed_copy.extend_from_slice(&self.cpu_scratch.routed_selected);
                    let moe_syncs = self.execute_dsv41_moe_hybrid_overlapped(
                        dispatcher,
                        stream,
                        layer,
                        weights,
                        &normed_ffn_copy,
                        d_normed_hot,
                        &routed_copy,
                        d_emb,
                        &mut ffn_acc_tmp,
                        telemetry,
                    )?;
                    token_syncs.fetch_add(moe_syncs, Ordering::Relaxed);
                    self.cpu_scratch.ffn_acc[..d_emb].copy_from_slice(&ffn_acc_tmp);
                }
                ValidatedFfn::Dense { .. } => {
                    weights.read_1d_f32(layer.ffn_norm, &mut self.cpu_scratch.norm_w[..d_emb])?;
                    rms_norm_offset_f32(
                        &self.cpu_scratch.hidden[..d_emb],
                        &self.cpu_scratch.norm_w[..d_emb],
                        layer.ffn_norm_spec.eps,
                        layer.ffn_norm_spec.weight_offset,
                        &mut self.cpu_scratch.normed[..d_emb],
                    );
                    run_ffn_only_cpu(layer, weights, &mut self.cpu_scratch, d_emb, pos, tap)?;
                }
            }

            // 6. FFN mHC post-update
            dsv41_hc_post_f32(
                &self.cpu_scratch.ffn_acc[..d_emb],
                &self.cpu_scratch.hc_residual[..hc_dim],
                &ffn_post,
                &ffn_comb,
                &mut self.cpu_scratch.hc_streams[..hc_dim],
            );
            emit_parity_tap(
                tap,
                ParityStage::T5LayerOut,
                Some(il),
                "l_out",
                pos,
                &self.cpu_scratch.hc_streams[..hc_dim],
            );
        }

        // Final collapse via last FFN's `pre_prev` (exact match to `deepseek41.cpp:1228`)
        dsv41_hc_pre_f32(
            &self.cpu_scratch.hc_streams[..hc_dim],
            &pre_prev,
            &mut self.cpu_scratch.hidden[..d_emb],
        );
        Ok(())
    }
}

/// Helper for infrequent/optional 2D matvecs (Engram, compressor, indexer) using pinned async
/// GPU GEMV when resident in `gpu_static_2d`, else host CPU. Takes disjoint fields so callers can
/// simultaneously borrow `cpu_scratch` slices without borrow-checker conflicts.
#[allow(clippy::too_many_arguments)]
fn dsv41_matvec_2d_gpu_or_cpu<W: CpuTypedWeightReader>(
    ctx: &CudaContext,
    gpu_static_2d: &HashMap<TensorId, GpuMla2dWeight>,
    d_vec_in: Option<&CudaDeviceBuffer>,
    d_vec_out: Option<&CudaDeviceBuffer>,
    h_vec_in: &mut Option<PinnedHostBuffer>,
    h_vec_out: &mut Option<PinnedHostBuffer>,
    vec_in_cap: usize,
    vec_out_cap: usize,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    weights: &W,
    id: TensorId,
    x: &[f32],
    out: &mut [f32],
    token_syncs: &AtomicU64,
) -> Result<(), String> {
    if let (Some(gw), Some(d_in), Some(d_out)) = (gpu_static_2d.get(&id), d_vec_in, d_vec_out) {
        if x.len() == gw.cols as usize
            && out.len() == gw.rows as usize
            && x.len() <= vec_in_cap
            && out.len() <= vec_out_cap
        {
            let x_bytes =
                unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
            if let Some(ref mut h_in) = h_vec_in {
                if h_in.len() >= x_bytes.len() {
                    h_in.as_mut_slice()[..x_bytes.len()].copy_from_slice(x_bytes);
                    memcpy_h2d_async(
                        ctx,
                        d_in.dev_ptr(),
                        &h_in.as_slice()[..x_bytes.len()],
                        stream,
                    )?;
                } else {
                    d_in.copy_from_host_sync(x_bytes)
                        .map_err(|e| format!("dsv41 gpu upload x: {e}"))?;
                }
            } else {
                d_in.copy_from_host_sync(x_bytes)
                    .map_err(|e| format!("dsv41 gpu upload x: {e}"))?;
            }
            unsafe {
                gw.launch_gemv(dispatcher, stream, d_in.dev_ptr(), d_out.dev_ptr(), 0, 1.0)?;
            }
            let out_bytes = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4)
            };
            if let Some(ref mut h_out) = h_vec_out {
                if h_out.len() >= out_bytes.len() {
                    memcpy_d2h_async(
                        ctx,
                        &mut h_out.as_mut_slice()[..out_bytes.len()],
                        d_out.dev_ptr(),
                        stream,
                    )?;
                    sync_cuda_stream(ctx, stream)?;
                    token_syncs.fetch_add(1, Ordering::Relaxed);
                    out_bytes.copy_from_slice(&h_out.as_slice()[..out_bytes.len()]);
                    return Ok(());
                }
            }
            sync_cuda_stream(ctx, stream)?;
            token_syncs.fetch_add(1, Ordering::Relaxed);
            d_out
                .copy_to_host_sync(out_bytes)
                .map_err(|e| format!("dsv41 gpu download y: {e}"))?;
            return Ok(());
        }
    }
    weights.matvec_2d(id, x, out)
}

/// Slot placement for overlapped GPU-VRAM + CPU-DDR5 MoE execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum OverlapSlotPlacement {
    Gpu { slot: usize },
    Cpu { slot: usize },
}

/// Merges per-expert GPU and CPU MoE outputs into `ffn_acc_out[..d_emb]` in **exact canonical
/// ascending `expert_id` FP32 order**, followed by the optional shared expert.
#[allow(dead_code)]
fn merge_overlapped_moe_canonical_f32(
    routed_placements: &[OverlapSlotPlacement],
    shared_placement: Option<OverlapSlotPlacement>,
    gpu_slots: &[f32],
    cpu_slots: &[f32],
    d_emb: usize,
    ffn_acc_out: &mut [f32],
) {
    ffn_acc_out[..d_emb].fill(0.0);
    for &placement in routed_placements {
        let src: &[f32] = match placement {
            OverlapSlotPlacement::Gpu { slot } => &gpu_slots[slot * d_emb..(slot + 1) * d_emb],
            OverlapSlotPlacement::Cpu { slot } => &cpu_slots[slot * d_emb..(slot + 1) * d_emb],
        };
        for (dst, &v) in ffn_acc_out[..d_emb].iter_mut().zip(src.iter()) {
            *dst += v;
        }
    }
    if let Some(sh_place) = shared_placement {
        let src: &[f32] = match sh_place {
            OverlapSlotPlacement::Gpu { slot } => &gpu_slots[slot * d_emb..(slot + 1) * d_emb],
            OverlapSlotPlacement::Cpu { slot } => &cpu_slots[slot * d_emb..(slot + 1) * d_emb],
        };
        for (dst, &v) in ffn_acc_out[..d_emb].iter_mut().zip(src.iter()) {
            *dst += v;
        }
    }
}

/// Transparent GDDR7-accelerated `CpuTypedWeightReader` overlay for DeepSeek-V4.1 & MLA static
/// 2D projections, pinned `wo_a` slices, and 2-hit LFU cached routed MoE experts,
/// falling back cleanly to AVX-512 CPU + Tier-2 DDR5 RAM for 1-hit cold experts and in-flight
/// async promotions without thrashing PCIe or stalling the active decode compute stream.
struct Dsv41GpuWeightReader<'a, W: CpuTypedWeightReader + GpuMlaPreloadSource> {
    inner: &'a W,
    ctx: &'a CudaContext,
    dispatcher: &'a KernelDispatcher,
    stream: CudaStreamHandle,
    gpu_2d: &'a HashMap<TensorId, GpuMla2dWeight>,
    gpu_pinned_slices: &'a HashMap<(TensorId, usize), GpuMla2dWeight>,
    gpu_moe_pool: &'a RefCell<&'a mut GpuMoeSlicePool>,
    tmp_buf: &'a RefCell<Vec<f32>>,
    slice_scratch: &'a RefCell<&'a mut Vec<u8>>,
    d_in: &'a CudaDeviceBuffer,
    d_out: &'a CudaDeviceBuffer,
    h_in: &'a RefCell<&'a mut Option<PinnedHostBuffer>>,
    h_out: &'a RefCell<&'a mut Option<PinnedHostBuffer>>,
    in_cap: usize,
    out_cap: usize,
    telemetry: Option<&'a EngineTelemetry>,
    host_syncs: &'a AtomicU64,
    bg_warm_admitted: &'a AtomicU64,
}

impl<W: CpuTypedWeightReader + GpuMlaPreloadSource> Dsv41GpuWeightReader<'_, W> {
    #[inline]
    fn run_gpu_gemv(&self, gw: &GpuMla2dWeight, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let x_nbytes = x.len() * 4;
        let out_nbytes = out.len() * 4;
        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x_nbytes) };
        let mut h_in_guard = self.h_in.borrow_mut();
        let mut h_out_guard = self.h_out.borrow_mut();
        let used_pinned_in = if let Some(ref mut pinned_in) = **h_in_guard {
            if pinned_in.len() >= x_nbytes {
                pinned_in.as_mut_slice()[..x_nbytes].copy_from_slice(x_bytes);
                memcpy_h2d_async(
                    self.ctx,
                    self.d_in.dev_ptr(),
                    &pinned_in.as_slice()[..x_nbytes],
                    self.stream,
                )
                .map_err(|e| format!("dsv41 gpu async upload x: {e}"))?;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !used_pinned_in {
            self.d_in
                .copy_from_host_sync(x_bytes)
                .map_err(|e| format!("dsv41 gpu upload x: {e}"))?;
        }
        unsafe {
            gw.launch_gemv(
                self.dispatcher,
                self.stream,
                self.d_in.dev_ptr(),
                self.d_out.dev_ptr(),
                0,
                1.0,
            )
            .map_err(|e| format!("dsv41 gpu gemv: {e}"))?;
        }
        let used_pinned_out = if let Some(ref mut pinned_out) = **h_out_guard {
            if pinned_out.len() >= out_nbytes {
                memcpy_d2h_async(
                    self.ctx,
                    &mut pinned_out.as_mut_slice()[..out_nbytes],
                    self.d_out.dev_ptr(),
                    self.stream,
                )
                .map_err(|e| format!("dsv41 gpu async download y: {e}"))?;
                true
            } else {
                false
            }
        } else {
            false
        };
        sync_cuda_stream(self.ctx, self.stream)
            .map_err(|e| format!("dsv41 gpu stream sync: {e}"))?;
        self.host_syncs.fetch_add(1, Ordering::Relaxed);
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out_nbytes) };
        if used_pinned_out {
            let pinned_out = h_out_guard.as_ref().unwrap();
            out_bytes.copy_from_slice(&pinned_out.as_slice()[..out_nbytes]);
        } else {
            self.d_out
                .copy_to_host_sync(out_bytes)
                .map_err(|e| format!("dsv41 gpu download y: {e}"))?;
        }
        Ok(())
    }
}

impl<W: CpuTypedWeightReader + GpuMlaPreloadSource> CpuTypedWeightReader
    for Dsv41GpuWeightReader<'_, W>
{
    fn read_1d_f32(&self, id: TensorId, dst: &mut [f32]) -> Result<(), String> {
        self.inner.read_1d_f32(id, dst)
    }

    fn gather_row_f32(&self, id: TensorId, row: usize, dst: &mut [f32]) -> Result<(), String> {
        self.inner.gather_row_f32(id, row, dst)
    }

    fn cpu_pool(&self) -> Option<&oflo_cpu::SpinPool> {
        self.inner.cpu_pool()
    }

    fn matvec_2d(&self, id: TensorId, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        if let Some(gw) = self.gpu_2d.get(&id) {
            if x.len() == gw.cols as usize
                && out.len() == gw.rows as usize
                && x.len() <= self.in_cap
                && out.len() <= self.out_cap
            {
                return self.run_gpu_gemv(gw, x, out);
            }
        }
        self.inner.matvec_2d(id, x, out)
    }

    fn matvec_2d_scaled_add(
        &self,
        id: TensorId,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        if self.gpu_2d.contains_key(&id) {
            let mut tmp = self.tmp_buf.borrow_mut();
            tmp.resize(out.len(), 0.0);
            self.matvec_2d(id, x, &mut tmp[..out.len()])?;
            for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
                *dst += scale * v;
            }
            return Ok(());
        }
        self.inner.matvec_2d_scaled_add(id, x, scale, out)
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
        let missing: Vec<usize> = {
            let pool = self.gpu_moe_pool.borrow();
            expert_ids
                .iter()
                .copied()
                .filter(|&eid| {
                    !pool.entries.contains_key(&(gate, eid))
                        || !pool.entries.contains_key(&(up, eid))
                        || !pool.entries.contains_key(&(down, eid))
                })
                .collect()
        };
        if !missing.is_empty() {
            self.inner.prefetch_moe_slices(gate, up, down, &missing);
        }
    }

    fn matvec_3d_slice(
        &self,
        id: TensorId,
        slice_idx: usize,
        transposed: bool,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        if !transposed && x.len() <= self.in_cap && out.len() <= self.out_cap {
            let key = (id, slice_idx);
            // 1. Pinned grouped `wo_a` slice hit
            if let Some(gw) = self.gpu_pinned_slices.get(&key) {
                if x.len() == gw.cols as usize && out.len() == gw.rows as usize {
                    return self.run_gpu_gemv(gw, x, out);
                }
            }
            // 2. Poll any finished non-blocking async uploads (`cuEventQuery`, 0 blocking)
            //    and check dynamic GDDR7 MoE expert slice cache hit (increment LFU counter).
            let hit_ok = {
                let mut pool = self.gpu_moe_pool.borrow_mut();
                let completed = pool.poll_async_uploads();
                if completed.bg_warm > 0 {
                    self.bg_warm_admitted
                        .fetch_add(completed.bg_warm as u64, Ordering::Relaxed);
                }
                if let Some(gw) = pool.entries.get_mut(&key) {
                    if x.len() == gw.cols as usize && out.len() == gw.rows as usize {
                        gw.hits = gw.hits.saturating_add(1);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            };
            if hit_ok {
                if let Some(tel) = self.telemetry {
                    tel.moe_cache_hits_total.fetch_add(1, Ordering::Relaxed);
                }
                let pool = self.gpu_moe_pool.borrow();
                if let Some(gw) = pool.entries.get(&key) {
                    return self.run_gpu_gemv(gw, x, out);
                }
            }
            // 3. Miss -> record access frequency; promote ONLY on free slot or 2-hit+ LFU win.
            //    When `bg_copy_stream` is active, enqueue a non-blocking async H2D copy and
            //    compute the active token immediately on CPU so the critical path NEVER stalls!
            let (can_admit, seen_hits) = {
                let mut pool = self.gpu_moe_pool.borrow_mut();
                let seen = pool.record_access(key);
                (pool.max_entries > 0, seen)
            };
            if can_admit {
                if let Some(tel) = self.telemetry {
                    tel.moe_cache_misses_total.fetch_add(1, Ordering::Relaxed);
                }
                let want_promote = {
                    let pool = self.gpu_moe_pool.borrow();
                    // Pre-check free slot OR strictly hotter than coldest victim (and not
                    // already in flight / async staging free) BEFORE touching host RAM/NVMe!
                    pool.can_potentially_admit(key, seen_hits)
                };
                if want_promote {
                    let mut scratch = self.slice_scratch.borrow_mut();
                    let outcome = self
                        .inner
                        .with_3d_slice_bytes(
                            id,
                            slice_idx,
                            out.len(),
                            &mut scratch,
                            |bytes, rows, cols, quant, layout| {
                                if cols != x.len() || rows != out.len() {
                                    return AdmitOutcome::Rejected;
                                }
                                let should_now = {
                                    let pool = self.gpu_moe_pool.borrow();
                                    pool.should_admit(key, seen_hits, bytes.len())
                                };
                                if !should_now {
                                    return AdmitOutcome::Rejected;
                                }
                                let mut pool = self.gpu_moe_pool.borrow_mut();
                                pool.admit(
                                    key,
                                    bytes,
                                    rows,
                                    cols,
                                    quant,
                                    layout,
                                    seen_hits,
                                    Some(self.stream),
                                    false,
                                )
                            },
                        )
                        .unwrap_or(AdmitOutcome::Rejected);
                    drop(scratch);
                    match outcome {
                        AdmitOutcome::AdmittedSync { bytes } => {
                            self.inner.evict_host_3d_slice(id, slice_idx);
                            if let Some(tel) = self.telemetry {
                                tel.moe_cache_bytes_uploaded_total
                                    .fetch_add(bytes as u64, Ordering::Relaxed);
                            }
                            let pool = self.gpu_moe_pool.borrow();
                            if let Some(gw) = pool.entries.get(&key) {
                                return self.run_gpu_gemv(gw, x, out);
                            }
                        }
                        AdmitOutcome::AlreadyResident => {
                            let pool = self.gpu_moe_pool.borrow();
                            if let Some(gw) = pool.entries.get(&key) {
                                return self.run_gpu_gemv(gw, x, out);
                            }
                        }
                        AdmitOutcome::EnqueuedAsync { bytes } => {
                            // Async H2D promotion is running on `bg_copy_stream` for subsequent
                            // tokens; compute this token immediately on CPU (0 GPU stall!), then
                            // evict host cache copy once CPU matvec completes.
                            if let Some(tel) = self.telemetry {
                                tel.moe_cache_bytes_uploaded_total
                                    .fetch_add(bytes as u64, Ordering::Relaxed);
                            }
                            let res = self.inner.matvec_3d_slice(id, slice_idx, transposed, x, out);
                            self.inner.evict_host_3d_slice(id, slice_idx);
                            return res;
                        }
                        AdmitOutcome::AlreadyInFlight
                        | AdmitOutcome::DeferredBusy
                        | AdmitOutcome::Rejected => {}
                    }
                }
            }
        }
        self.inner.matvec_3d_slice(id, slice_idx, transposed, x, out)
    }

    fn matvec_3d_slice_scaled_add(
        &self,
        id: TensorId,
        slice_idx: usize,
        x: &[f32],
        scale: f32,
        out: &mut [f32],
    ) -> Result<(), String> {
        if x.len() <= self.in_cap && out.len() <= self.out_cap {
            let mut tmp = self.tmp_buf.borrow_mut();
            tmp.resize(out.len(), 0.0);
            self.matvec_3d_slice(id, slice_idx, false, x, &mut tmp[..out.len()])?;
            for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
                *dst += scale * v;
            }
            return Ok(());
        }
        self.inner
            .matvec_3d_slice_scaled_add(id, slice_idx, x, scale, out)
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_gpu_absorbed_mla_attention(
    ctx: &CudaContext,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    layer: &crate::contract::ValidatedLayerContract,
    m: &crate::contract::MlaLayerBinding,
    gl: &GpuMlaLayer,
    sc: &GpuMlaScratch,
    cpu_scratch: &mut CpuTypedScratch,
    d_emb: usize,
    pos: usize,
) -> Result<(), String> {
    let nh = m.n_head;
    let r = m.kv_lora_rank;
    let rd = m.rope_dim;
    let nope = m.qk_nope_head_dim;
    let vhd = m.v_head_dim;
    let qkd = nope + rd;

    let h_bytes = unsafe {
        std::slice::from_raw_parts(cpu_scratch.hidden.as_ptr() as *const u8, d_emb * 4)
    };
    sc.d_hidden
        .copy_from_host_sync(h_bytes)
        .map_err(|e| format!("mla upload hidden: {e}"))?;
    sc.d_positions
        .copy_from_host_sync(&(pos as u32).to_le_bytes())
        .map_err(|e| format!("mla upload pos: {e}"))?;

    let launch_2d = |w: &GpuMla2dWeight, x: CudaDevicePtr, y: CudaDevicePtr| -> Result<(), String> {
        let desc = OfloGemvDesc {
            weight_ptr: w.buf.dev_ptr().as_raw(),
            x_ptr: x.as_raw(),
            y_ptr: y.as_raw(),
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
        let res = unsafe {
            if w.use_iq_gemv && KernelDispatcher::gemv_iq_supports_cols(w.cols) {
                dispatcher.gemv_iq(stream, desc)
            } else {
                dispatcher.gemv(stream, desc)
            }
        };
        res.map_err(|e| format!("mla gemv: {e}"))
    };

    unsafe {
        // 1. Pre-attention RMSNorm
        dispatcher
            .rmsnorm_f32(
                stream,
                sc.d_hidden.dev_ptr(),
                CudaDevicePtr::null(),
                gl.attn_norm.dev_ptr(),
                sc.d_normed.dev_ptr(),
                CudaDevicePtr::null(),
                1,
                d_emb as u32,
                layer.attn_norm_spec.eps,
                0.0,
            )
            .map_err(|e| format!("mla attn norm: {e}"))?;

        // 2. Q projection -> d_q_full [nh * (nope + rd)]
        if let (Some(ref qa), Some(ref qan)) = (&gl.q_a, &gl.q_a_norm) {
            launch_2d(qa, sc.d_normed.dev_ptr(), sc.d_q_latent.dev_ptr())?;
            dispatcher
                .rmsnorm_f32(
                    stream,
                    sc.d_q_latent.dev_ptr(),
                    CudaDevicePtr::null(),
                    qan.dev_ptr(),
                    sc.d_q_latent.dev_ptr(),
                    CudaDevicePtr::null(),
                    1,
                    qa.rows,
                    layer.attn_norm_spec.eps,
                    0.0,
                )
                .map_err(|e| format!("mla q_a norm: {e}"))?;
            launch_2d(&gl.q_b, sc.d_q_latent.dev_ptr(), sc.d_q_full.dev_ptr())?;
        } else {
            launch_2d(&gl.q_b, sc.d_normed.dev_ptr(), sc.d_q_full.dev_ptr())?;
        }

        // 3. KV latent projection -> d_kv_a [r + rd]
        launch_2d(&gl.kv_a_mqa, sc.d_normed.dev_ptr(), sc.d_kv_a.dev_ptr())?;
        dispatcher
            .rmsnorm_f32(
                stream,
                sc.d_kv_a.dev_ptr(),
                CudaDevicePtr::null(),
                gl.kv_a_norm.dev_ptr(),
                sc.d_c_kv.dev_ptr(),
                CudaDevicePtr::null(),
                1,
                r as u32,
                layer.attn_norm_spec.eps,
                0.0,
            )
            .map_err(|e| format!("mla kv_a norm: {e}"))?;

        // Copy k_pe slice & apply Normal/YaRN RoPE V2 on GPU
        let k_pe_src = CudaDevicePtr(sc.d_kv_a.dev_ptr().as_raw() + (r * 4) as u64);
        memcpy_d2d_async(ctx, sc.d_k_pe.dev_ptr(), k_pe_src, rd * 4, stream)?;
        dispatcher
            .rope_apply_v2_f32(
                stream,
                sc.d_k_pe.dev_ptr(),
                sc.d_positions.dev_ptr(),
                1,
                1,
                rd as u32,
                m.rope.to_cuda_params(),
            )
            .map_err(|e| format!("mla k_pe rope: {e}"))?;

        // Append c_kv and k_pe into flat cache at `pos`
        let c_dst = CudaDevicePtr(gl.c_kv_cache.dev_ptr().as_raw() + (pos * r * 4) as u64);
        let p_dst = CudaDevicePtr(gl.k_pe_cache.dev_ptr().as_raw() + (pos * rd * 4) as u64);
        memcpy_d2d_async(ctx, c_dst, sc.d_c_kv.dev_ptr(), r * 4, stream)?;
        memcpy_d2d_async(ctx, p_dst, sc.d_k_pe.dev_ptr(), rd * 4, stream)?;

        // Split d_q_full [nh, nope+rd] -> d_q_nope [nh, nope] & d_q_pe [nh, rd]
        for h in 0..nh {
            let src_nope = CudaDevicePtr(sc.d_q_full.dev_ptr().as_raw() + (h * qkd * 4) as u64);
            let dst_nope = CudaDevicePtr(sc.d_q_nope.dev_ptr().as_raw() + (h * nope * 4) as u64);
            let src_pe =
                CudaDevicePtr(sc.d_q_full.dev_ptr().as_raw() + ((h * qkd + nope) * 4) as u64);
            let dst_pe = CudaDevicePtr(sc.d_q_pe.dev_ptr().as_raw() + (h * rd * 4) as u64);
            memcpy_d2d_async(ctx, dst_nope, src_nope, nope * 4, stream)?;
            memcpy_d2d_async(ctx, dst_pe, src_pe, rd * 4, stream)?;
        }
        dispatcher
            .rope_apply_v2_f32(
                stream,
                sc.d_q_pe.dev_ptr(),
                sc.d_positions.dev_ptr(),
                1,
                nh as u32,
                rd as u32,
                m.rope.to_cuda_params(),
            )
            .map_err(|e| format!("mla q_pe rope: {e}"))?;

        // 4. Quantized 3D W_UK query absorption (0 B FP32 expansion!)
        dispatcher
            .mla_head_absorb_q_f32(
                stream,
                OfloMlaHeadProjDesc {
                    weight_ptr: gl.w_uk.buf.dev_ptr().as_raw(),
                    head_weight_stride_bytes: gl.w_uk.head_stride_bytes,
                    in_ptr: sc.d_q_nope.dev_ptr().as_raw(),
                    out_ptr: sc.d_q_abs.dev_ptr().as_raw(),
                    batch_tokens: 1,
                    n_head: nh as u32,
                    in_dim: nope as u32,
                    out_dim: r as u32,
                    quant_format: gl.w_uk.quant as u16,
                    weight_layout: OfloWeightLayout::RawGguf as u8,
                    weight_transposed: gl.w_uk.transposed,
                    scale: 1.0,
                    _pad: 0,
                },
            )
            .map_err(|e| format!("gpu mla_head_absorb_q_f32: {e}"))?;

        // 5. Blackwell sm_120 absorbed MLA decode in compressed latent space when (512, 64),
        //    or generic latent softmax fallback for arbitrary (kv_lora_rank, rope_dim)!
        if r == 512 && rd == 64 && dispatcher.has_mla_splitkv() {
            dispatcher
                .mla_decode_splitkv_sm120(
                    stream,
                    sc.d_q_abs.dev_ptr(),
                    sc.d_q_pe.dev_ptr(),
                    gl.c_kv_cache.dev_ptr(),
                    gl.k_pe_cache.dev_ptr(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    CudaDevicePtr::null(),
                    sc.d_latent_ctx.dev_ptr(),
                    CudaDevicePtr::null(),
                    1,
                    (pos + 1) as u32,
                    (pos + 1) as u32,
                    nh as u32,
                    1,
                    0,
                    0,
                    m.attn_scale,
                    0, // FP32 flat latent cache
                )
                .map_err(|e| format!("gpu mla_decode_splitkv_sm120: {e}"))?;
        } else {
            ctx.synchronize().map_err(|e| format!("mla generic sync: {e}"))?;
            let kv_len = pos + 1;
            let mut h_q_abs = vec![0.0_f32; nh * r];
            let mut h_q_pe = vec![0.0_f32; nh * rd];
            let mut h_c_kv = vec![0.0_f32; kv_len * r];
            let mut h_k_pe = vec![0.0_f32; kv_len * rd];
            let mut h_out = vec![0.0_f32; nh * r];
            let copy_f32_d2h = |buf: &CudaDeviceBuffer, dst: &mut [f32]| -> Result<(), String> {
                let bytes =
                    std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4);
                buf.copy_to_host_sync(bytes)
                    .map_err(|e| format!("mla generic d2h: {e}"))
            };
            copy_f32_d2h(&sc.d_q_abs, &mut h_q_abs)?;
            copy_f32_d2h(&sc.d_q_pe, &mut h_q_pe)?;
            // Partial slice copy from latent caches
            ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
            ctx.driver()
                .check("cuMemcpyDtoH_v2", (ctx.driver().cu_memcpy_dtoh_v2)(
                    h_c_kv.as_mut_ptr() as *mut std::ffi::c_void,
                    gl.c_kv_cache.dev_ptr().as_raw(),
                    kv_len * r * 4,
                ))
                .map_err(|e| format!("mla generic c_kv d2h: {e}"))?;
            ctx.driver()
                .check("cuMemcpyDtoH_v2", (ctx.driver().cu_memcpy_dtoh_v2)(
                    h_k_pe.as_mut_ptr() as *mut std::ffi::c_void,
                    gl.k_pe_cache.dev_ptr().as_raw(),
                    kv_len * rd * 4,
                ))
                .map_err(|e| format!("mla generic k_pe d2h: {e}"))?;

            let scale = m.attn_scale as f64;
            for h in 0..nh {
                let qa = &h_q_abs[h * r..(h + 1) * r];
                let qp = &h_q_pe[h * rd..(h + 1) * rd];
                let oh = &mut h_out[h * r..(h + 1) * r];
                let mut r_max = f64::NEG_INFINITY;
                let mut r_sum = 0.0_f64;
                for p in 0..kv_len {
                    let ck = &h_c_kv[p * r..(p + 1) * r];
                    let kp = &h_k_pe[p * rd..(p + 1) * rd];
                    let mut dot = 0.0_f64;
                    for d in 0..r {
                        dot += (qa[d] as f64) * (ck[d] as f64);
                    }
                    for d in 0..rd {
                        dot += (qp[d] as f64) * (kp[d] as f64);
                    }
                    let logit = dot * scale;
                    if logit > r_max {
                        let sc_f = if r_sum > 0.0 { (r_max - logit).exp() } else { 0.0 };
                        r_sum = r_sum * sc_f + 1.0;
                        let sf = sc_f as f32;
                        for d in 0..r {
                            oh[d] = oh[d] * sf + ck[d];
                        }
                        r_max = logit;
                    } else {
                        let w = (logit - r_max).exp();
                        r_sum += w;
                        let wf = w as f32;
                        for d in 0..r {
                            oh[d] += wf * ck[d];
                        }
                    }
                }
                let inv = if r_sum > 0.0 { (1.0 / r_sum) as f32 } else { 0.0 };
                for v in oh.iter_mut() {
                    *v *= inv;
                }
            }
            let out_bytes =
                std::slice::from_raw_parts(h_out.as_ptr() as *const u8, h_out.len() * 4);
            sc.d_latent_ctx
                .copy_from_host_sync(out_bytes)
                .map_err(|e| format!("mla generic h2d latent_ctx: {e}"))?;
        }

        // 6. Quantized 3D W_UV value expansion (0 B FP32 expansion!) + wo projection
        dispatcher
            .mla_head_expand_v_f32(
                stream,
                OfloMlaHeadProjDesc {
                    weight_ptr: gl.w_uv.buf.dev_ptr().as_raw(),
                    head_weight_stride_bytes: gl.w_uv.head_stride_bytes,
                    in_ptr: sc.d_latent_ctx.dev_ptr().as_raw(),
                    out_ptr: sc.d_attn_v.dev_ptr().as_raw(),
                    batch_tokens: 1,
                    n_head: nh as u32,
                    in_dim: r as u32,
                    out_dim: vhd as u32,
                    quant_format: gl.w_uv.quant as u16,
                    weight_layout: OfloWeightLayout::RawGguf as u8,
                    weight_transposed: gl.w_uv.transposed,
                    scale: 1.0,
                    _pad: 0,
                },
            )
            .map_err(|e| format!("gpu mla_head_expand_v_f32: {e}"))?;

        launch_2d(&gl.wo, sc.d_attn_v.dev_ptr(), sc.d_proj_out.dev_ptr())?;
    }

    ctx.synchronize().map_err(|e| format!("mla sync: {e}"))?;
    let out_bytes = unsafe {
        std::slice::from_raw_parts_mut(cpu_scratch.proj_out.as_mut_ptr() as *mut u8, d_emb * 4)
    };
    sc.d_proj_out
        .copy_to_host_sync(out_bytes)
        .map_err(|e| format!("mla download proj_out: {e}"))?;
    Ok(())
}

fn run_ffn_only_cpu<W: CpuTypedWeightReader>(
    layer: &crate::contract::ValidatedLayerContract,
    weights: &W,
    scratch: &mut CpuTypedScratch,
    d_emb: usize,
    pos: usize,
    tap: &mut Option<&mut dyn ParityTapSink>,
) -> Result<(), String> {
    use crate::arch::{route_moe_canonical_with_scratch_f32, sigmoid_f32, swiglu_clamp_f32, MoeGatingFunc};
    use crate::contract::{DenseFfnBinding, ExpertStorageBinding, ValidatedFfn};
    use crate::parity_tap::emit_moe_router_tap;

    scratch.ffn_acc[..d_emb].fill(0.0);
    match &layer.ffn {
        ValidatedFfn::Dense {
            binding,
            swiglu_clamp,
        } => match *binding {
            DenseFfnBinding::Split {
                gate,
                up,
                down,
                ffn_dim,
            } => {
                weights.matvec_2d(gate, &scratch.normed[..d_emb], &mut scratch.ffn_gate[..ffn_dim])?;
                weights.matvec_2d(up, &scratch.normed[..d_emb], &mut scratch.ffn_up[..ffn_dim])?;
                for i in 0..ffn_dim {
                    scratch.ffn_gate[i] =
                        swiglu_clamp_f32(scratch.ffn_gate[i], scratch.ffn_up[i], *swiglu_clamp);
                }
                weights.matvec_2d(down, &scratch.ffn_gate[..ffn_dim], &mut scratch.ffn_acc[..d_emb])?;
            }
            DenseFfnBinding::FusedGateUp {
                gate_up,
                down,
                ffn_dim,
            } => {
                weights.matvec_2d(
                    gate_up,
                    &scratch.normed[..d_emb],
                    &mut scratch.ffn_fused_gu[..2 * ffn_dim],
                )?;
                for i in 0..ffn_dim {
                    scratch.ffn_gate[i] = swiglu_clamp_f32(
                        scratch.ffn_fused_gu[i],
                        scratch.ffn_fused_gu[ffn_dim + i],
                        *swiglu_clamp,
                    );
                }
                weights.matvec_2d(down, &scratch.ffn_gate[..ffn_dim], &mut scratch.ffn_acc[..d_emb])?;
            }
        },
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
            let n_exp = *n_experts;
            let ed = *expert_dim;
            weights.matvec_2d(*router_w, &scratch.normed[..d_emb], &mut scratch.router_logits[..n_exp])?;
            let bias_opt = if let Some(rb) = router_bias {
                weights.read_1d_f32(*rb, &mut scratch.router_bias[..n_exp])?;
                Some(&scratch.router_bias[..n_exp])
            } else {
                None
            };
            route_moe_canonical_with_scratch_f32(
                &scratch.router_logits[..n_exp],
                bias_opt,
                router_cfg,
                &mut scratch.router_scratch,
                &mut scratch.routed_selected,
            );
            emit_moe_router_tap(
                tap,
                layer.layer_idx,
                pos,
                &scratch.router_logits[..n_exp],
                &scratch.routed_selected,
            );
            let is_l4 = router_cfg.gating_func == MoeGatingFunc::Llama4InputScale;
            for idx in 0..scratch.routed_selected.len() {
                let (eid, w) = scratch.routed_selected[idx];
                let x_in: &[f32] = if is_l4 {
                    for i in 0..d_emb {
                        scratch.scaled_in[i] = scratch.normed[i] * w;
                    }
                    &scratch.scaled_in[..d_emb]
                } else {
                    &scratch.normed[..d_emb]
                };
                let out_scale = if is_l4 { 1.0 } else { w };
                match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        weights.matvec_3d_slice(*gate_exps, eid, false, x_in, &mut scratch.ffn_gate[..ed])?;
                        weights.matvec_3d_slice(*up_exps, eid, false, x_in, &mut scratch.ffn_up[..ed])?;
                        for i in 0..ed {
                            scratch.ffn_gate[i] = swiglu_clamp_f32(scratch.ffn_gate[i], scratch.ffn_up[i], *swiglu_clamp_exp);
                        }
                        weights.matvec_3d_slice_scaled_add(*down_exps, eid, &scratch.ffn_gate[..ed], out_scale, &mut scratch.ffn_acc[..d_emb])?;
                    }
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        weights.matvec_2d(gate_exps[eid], x_in, &mut scratch.ffn_gate[..ed])?;
                        weights.matvec_2d(up_exps[eid], x_in, &mut scratch.ffn_up[..ed])?;
                        for i in 0..ed {
                            scratch.ffn_gate[i] = swiglu_clamp_f32(scratch.ffn_gate[i], scratch.ffn_up[i], *swiglu_clamp_exp);
                        }
                        weights.matvec_2d_scaled_add(down_exps[eid], &scratch.ffn_gate[..ed], out_scale, &mut scratch.ffn_acc[..d_emb])?;
                    }
                }
            }
            if let Some(sh) = shared {
                let sdim = sh.shared_dim;
                let sh_scale = if let Some(gi) = sh.gate_inp_sigmoid {
                    weights.read_1d_f32(gi, &mut scratch.shexp_gate_inp[..d_emb])?;
                    let dot: f64 = (0..d_emb)
                        .map(|i| (scratch.shexp_gate_inp[i] as f64) * (scratch.normed[i] as f64))
                        .sum();
                    sigmoid_f32(dot as f32)
                } else {
                    1.0
                };
                weights.matvec_2d(sh.gate, &scratch.normed[..d_emb], &mut scratch.ffn_gate[..sdim])?;
                weights.matvec_2d(sh.up, &scratch.normed[..d_emb], &mut scratch.ffn_up[..sdim])?;
                for i in 0..sdim {
                    scratch.ffn_gate[i] = swiglu_clamp_f32(scratch.ffn_gate[i], scratch.ffn_up[i], *swiglu_clamp_shexp);
                }
                weights.matvec_2d_scaled_add(sh.down, &scratch.ffn_gate[..sdim], sh_scale, &mut scratch.ffn_acc[..d_emb])?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_overlapped_moe_preserves_exact_canonical_ascending_fp32_order() {
        // Choose non-associative FP32 magnitudes so adding GPU-first then CPU-second produces
        // different bit patterns than canonical ascending expert_id order:
        // E0 (GPU): +1e7, E1 (CPU): +1.0, E2 (GPU): -1e7, E3 (CPU): +2.0, Shared (GPU): +0.25
        // Canonical order: ((((0 + 1e7) + 1.0) - 1e7) + 2.0) + 0.25
        //   = (((1e7 + 1.0) - 1e7) + 2.0) + 0.25 = (1.0 + 2.0) + 0.25 = 3.25
        // Whereas GPU-only + CPU-only would be (1e7 - 1e7 + 0.25) + (1.0 + 2.0) = 3.25;
        // use 1e8 + 1.0 where (1e8 + 1.0) == 1e8 in FP32!
        // Canonical: ((((0 + 1e8) + 1.0) - 1e8) + 2.0) + 0.25 = 0.0 + 2.0 + 0.25 = 2.25
        // Non-canonical (GPU sum + CPU sum): ((1e8 - 1e8) + (1.0 + 2.0)) + 0.25 = 3.25 != 2.25!
        let d_emb = 4;
        let e0 = [1.0e8_f32, -1.0e8, 0.5, 3.0];
        let e1 = [1.0_f32, 1.0, 0.25, -1.5];
        let e2 = [-1.0e8_f32, 1.0e8, 0.125, 0.5];
        let e3 = [2.0_f32, 4.0, -0.75, 0.25];
        let sh = [0.25_f32, 0.5, 0.0625, 1.0];

        let mut expected = vec![0.0_f32; d_emb];
        for vec_i in [&e0, &e1, &e2, &e3, &sh] {
            for i in 0..d_emb {
                expected[i] += vec_i[i];
            }
        }

        // GPU slots: slot 0 = E0, slot 1 = E2, slot 2 = Shared
        let mut gpu_slots = Vec::with_capacity(3 * d_emb);
        gpu_slots.extend_from_slice(&e0);
        gpu_slots.extend_from_slice(&e2);
        gpu_slots.extend_from_slice(&sh);

        // CPU slots: slot 0 = E1, slot 1 = E3
        let mut cpu_slots = Vec::with_capacity(2 * d_emb);
        cpu_slots.extend_from_slice(&e1);
        cpu_slots.extend_from_slice(&e3);

        let placements = [
            OverlapSlotPlacement::Gpu { slot: 0 },
            OverlapSlotPlacement::Cpu { slot: 0 },
            OverlapSlotPlacement::Gpu { slot: 1 },
            OverlapSlotPlacement::Cpu { slot: 1 },
        ];
        let mut actual = vec![-999.0_f32; d_emb];
        merge_overlapped_moe_canonical_f32(
            &placements,
            Some(OverlapSlotPlacement::Gpu { slot: 2 }),
            &gpu_slots,
            &cpu_slots,
            d_emb,
            &mut actual,
        );

        for i in 0..d_emb {
            assert_eq!(
                actual[i].to_bits(),
                expected[i].to_bits(),
                "lane {i}: actual={} expected={}",
                actual[i],
                expected[i]
            );
        }
    }

    #[test]
    fn gpu_moe_slice_pool_async_admission_and_lfu_gating() {
        let Ok(ctx) = CudaContext::new(0) else {
            return;
        };
        let slice_bytes = 4096usize;
        let mut pool = GpuMoeSlicePool::empty();
        for _ in 0..2 {
            let buf = CudaDeviceBuffer::alloc(Arc::clone(&ctx), slice_bytes)
                .expect("alloc test vram slot");
            pool.free_slots.push(buf);
        }
        pool.max_entries = 2;
        pool.init_async_copy(Arc::clone(&ctx), slice_bytes);
        assert!(pool.has_async_copy_stream());

        let payload = vec![0xA5u8; slice_bytes];
        let k0 = (TensorId(10), 0);
        let k1 = (TensorId(10), 1);
        let k2 = (TensorId(10), 2);

        assert!(pool.can_potentially_admit(k0, 1));
        assert!(pool.should_admit(k0, 1, slice_bytes));

        let out0 = pool.admit(
            k0,
            &payload,
            64,
            64,
            QuantFormat::Q8_0,
            WeightLayout::RawGguf,
            2,
            None,
            true,
        );
        assert_eq!(out0, AdmitOutcome::EnqueuedAsync { bytes: slice_bytes });
        assert!(pool.is_in_flight(&k0));
        // Duplicate admission while in flight must be rejected cleanly without blocking.
        assert!(!pool.can_potentially_admit(k0, 5));
        assert_eq!(
            pool.admit(
                k0,
                &payload,
                64,
                64,
                QuantFormat::Q8_0,
                WeightLayout::RawGguf,
                5,
                None,
                false,
            ),
            AdmitOutcome::AlreadyInFlight
        );

        let out1 = pool.admit(
            k1,
            &payload,
            64,
            64,
            QuantFormat::Q8_0,
            WeightLayout::RawGguf,
            2,
            None,
            false,
        );
        assert_eq!(out1, AdmitOutcome::EnqueuedAsync { bytes: slice_bytes });
        // All 2 async staging slots busy -> must report DeferredBusy / false without stalling.
        assert!(!pool.can_potentially_admit(k2, 10));

        // Synchronize background copy stream so cuEventQuery completes both uploads.
        pool.bg_copy_stream()
            .expect("bg_copy_stream")
            .synchronize()
            .expect("sync bg_copy_stream");
        let done = pool.poll_async_uploads();
        assert_eq!(done.total, 2);
        assert_eq!(done.bg_warm, 1);
        assert_eq!(done.live_lfu, 1);
        assert_eq!(pool.resident_len(), 2);
        assert_eq!(pool.in_flight_count(), 0);
        assert!(pool.contains(&k0));
        assert!(pool.contains(&k1));

        // Both resident slots have hits=2: a 1-hit or 2-hit cold expert must NOT evict them.
        assert!(!pool.can_potentially_admit(k2, 1));
        assert!(!pool.can_potentially_admit(k2, 2));
        // A strictly hotter 3-hit expert CAN evict a 2-hit victim asynchronously!
        assert!(pool.can_potentially_admit(k2, 3));
        assert!(pool.should_admit(k2, 3, slice_bytes));

        let out2 = pool.admit(
            k2,
            &payload,
            64,
            64,
            QuantFormat::Q8_0,
            WeightLayout::RawGguf,
            3,
            None,
            false,
        );
        assert_eq!(out2, AdmitOutcome::EnqueuedAsync { bytes: slice_bytes });
        pool.bg_copy_stream()
            .expect("bg_copy_stream")
            .synchronize()
            .expect("sync bg_copy_stream");
        let done2 = pool.poll_async_uploads();
        assert_eq!(done2.total, 1);
        assert_eq!(done2.live_lfu, 1);
        assert_eq!(pool.resident_len(), 2);
        assert!(pool.contains(&k2));
    }
}
