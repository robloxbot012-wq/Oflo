//! Shared Blackwell GDDR7 VRAM MoE Expert Slab Pool (`GpuMoeExpertPool`).
//!
//! Extracted and generalized from `runtime_mla_gpu.rs` so BOTH [`StandardGpuRuntime`]
//! (Class 2 Regular MoE & Class 4 Oversized MoE: OLMoE, Qwen1.5/3-MoE, Mixtral, Llama 4,
//! GLM-4.5-MoE) and [`MlaGpuRuntime`] (DeepSeek-V2/V3/V4.1) share ONE zero-spill,
//! WDDM-guarded 3-tier VRAM/RAM/NVMe expert cache supporting both `Packed3D` and
//! `UnfusedPerExpert` GGUF tensor layouts.

use crate::arch::{route_moe_canonical_with_scratch_f32, sigmoid_f32, MoeGatingFunc};
use crate::contract::{
    ExpertStorageBinding, FfnActivationKind, TensorId, ValidatedFfn, ValidatedLayerContract,
    ValidatedModelContract,
};
use crate::http_server::EngineTelemetry;
use crate::parity_tap::{emit_moe_router_tap, ParityTapSink};
use crate::runtime_cpu_typed::{
    apply_ffn_activation_f32, CpuTypedScratch, CpuTypedWeightReader,
};
use crate::runtime_std_gpu::LoadedMatrix2d;
use oflo_cpu::WeightLayout;
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaDevicePtr, CudaStreamHandle, KernelDispatcher,
    OfloActivationDtype, OfloGemmDesc, OfloGemvDesc, OfloQuantFormat, OfloWeightLayout,
};
use oflo_tensor::{ExpertKey, QuantFormat};
use oflo_tier::{MoeCacheConfig, MoeExpertCache};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

const MOE_PREFILL_MMA_MIN_BUCKET: usize = 16;
const MOE_GPU_BUCKET_MAX_EXPERTS: usize = 512;

/// Key uniquely identifying a single MoE expert weight matrix in GDDR7 VRAM.
/// - For `ExpertStorageBinding::Packed3D`: `(tensor_id, expert_idx)`.
/// - For `ExpertStorageBinding::UnfusedPerExpert`: `(expert_tensor_id, 0)`.
pub type MoeSliceKey = (TensorId, usize);

/// GPU-resident 2D weight slice inside [`GpuMoeExpertPool`].
pub struct GpuWeightSlice {
    pub buf: CudaDeviceBuffer,
    pub rows: u32,
    pub cols: u32,
    pub quant: OfloQuantFormat,
    pub layout: OfloWeightLayout,
    pub use_iq_gemv: bool,
    pub hits: u64,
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
#[allow(clippy::too_many_arguments)]
unsafe fn launch_moe_ffn_activation_gpu(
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
            .map_err(|e| format!("gpu_moe_pool swiglu_clamp_f32: {e}")),
        FfnActivationKind::GeGlu => dispatcher
            .geglu_f32(stream, gate_ptr, up_ptr, out_ptr, total_elems)
            .map_err(|e| format!("gpu_moe_pool geglu_f32: {e}")),
        FfnActivationKind::Gelu => dispatcher
            .gelu_tanh_f32(stream, gate_ptr, out_ptr, total_elems)
            .map_err(|e| format!("gpu_moe_pool gelu_tanh_f32: {e}")),
    }
}

#[inline]
fn memcpy_h2d_async_moe(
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
        .map_err(|e| format!("gpu_moe_pool h2d async: {e}"))
}

#[inline]
fn memset_zero_async_moe(
    ctx: &CudaContext,
    dst: CudaDevicePtr,
    byte_len: usize,
    stream: CudaStreamHandle,
) -> Result<(), String> {
    if byte_len == 0 {
        return Ok(());
    }
    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
    ctx.driver()
        .check("cuMemsetD8Async", unsafe {
            (ctx.driver().cu_memset_d8_async)(dst.as_raw(), 0, byte_len, stream.as_raw())
        })
        .map_err(|e| format!("gpu_moe_pool memset zero: {e}"))
}

/// Reusable GPU device buffers for `m >= 16` MoE prefill CSR bucketing (`oflo_moe_prefill_bucket_gpu`)
/// and batched expert-major Tensor Core GEMM (`oflo_gemm_bf16_mma`).
pub struct MoePrefillGpuScratch {
    pub batch_cap: usize,
    pub max_experts: usize,
    pub max_top_k: usize,
    pub d_router_logits: CudaDeviceBuffer,
    pub d_router_bias: CudaDeviceBuffer,
    pub d_topk_eids: CudaDeviceBuffer,
    pub d_topk_weights: CudaDeviceBuffer,
    pub d_expert_offsets: CudaDeviceBuffer,
    pub d_bucket_token_ids: CudaDeviceBuffer,
    pub d_bucket_weights: CudaDeviceBuffer,
    pub d_active_mask: CudaDeviceBuffer,
    pub d_batch_in: CudaDeviceBuffer,
    pub d_batch_gate: CudaDeviceBuffer,
    pub d_batch_up: CudaDeviceBuffer,
    pub d_batch_out: CudaDeviceBuffer,
}

#[inline]
fn to_oflo_layout(l: WeightLayout) -> OfloWeightLayout {
    match l {
        WeightLayout::RawGguf => OfloWeightLayout::RawGguf,
        WeightLayout::Tile128SoA => OfloWeightLayout::Tile128Soa,
    }
}

/// Host-side loader feeding raw/Tile128 expert weight bytes into [`GpuMoeExpertPool`].
pub trait GpuMoeSliceLoader {
    fn load_packed_slice(
        &self,
        id: TensorId,
        slice_idx: usize,
        expected_rows: usize,
    ) -> Result<LoadedMatrix2d, String>;

    fn load_unfused_2d(&self, id: TensorId) -> Result<LoadedMatrix2d, String>;

    fn evict_host_packed_slice(&self, _id: TensorId, _slice_idx: usize) {}
    fn evict_host_unfused_2d(&self, _id: TensorId) {}
}

/// Unified 3-tier (VRAM / RAM / NVMe) Blackwell GDDR7 MoE expert slab pool.
///
/// Pre-reserves every VRAM slot at startup through the caller's `WddmVramBudget` closure so live
/// expert admissions recycle pre-allocated device buffers with **0.0 MiB WDDM spill** and zero
/// runtime `cuMemAlloc` stalls.
pub struct GpuMoeExpertPool {
    pub entries: HashMap<MoeSliceKey, GpuWeightSlice>,
    pub order: VecDeque<MoeSliceKey>,
    pub free_slots: Vec<CudaDeviceBuffer>,
    pub max_entries: usize,
    pub tier_cache: MoeExpertCache,
    pub d_vec_in: Option<CudaDeviceBuffer>,
    pub d_vec_out: Option<CudaDeviceBuffer>,
    /// Reusable on-GPU expert FFN buffers eliminating per-expert `cuStreamSynchronize` + H2D/D2H.
    pub d_ffn_gate: Option<CudaDeviceBuffer>,
    pub d_ffn_up: Option<CudaDeviceBuffer>,
    pub d_ffn_acc: Option<CudaDeviceBuffer>,
    /// Reusable host scratch avoiding per-layer `vec![0.0_f32; d_emb]` heap allocations.
    pub host_down_tmp: Vec<f32>,
    /// Optional GPU prefill bucketing + batched expert GEMM scratch (`m >= 16`).
    pub prefill_scratch: Option<MoePrefillGpuScratch>,
    pub vec_in_cap: usize,
    pub vec_out_cap: usize,
    pub hits: u64,
    pub misses: u64,
    pub bytes_uploaded: u64,
}

enum MoeLayerTarget {
    Packed3D {
        layer_idx: usize,
        gate: TensorId,
        up: TensorId,
        down: TensorId,
        n_experts: usize,
        expert_dim: usize,
    },
    Unfused {
        layer_idx: usize,
        gate: Vec<TensorId>,
        up: Vec<TensorId>,
        down: Vec<TensorId>,
        n_experts: usize,
    },
}

impl GpuMoeExpertPool {
    /// Creates an empty, zero-VRAM MoE pool (used when no MoE layers or no VRAM budget exist).
    pub fn empty() -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            free_slots: Vec::new(),
            max_entries: 0,
            tier_cache: MoeExpertCache::new(MoeCacheConfig {
                device_id: 0,
                num_layers: 1,
                num_experts_per_layer: 1,
                total_vram_slots: 0,
                vram_base_dev_ptr: 0,
                vram_slot_stride_bytes: 1024 * 1024,
                crf_half_life_steps: 64.0,
                min_slots_per_layer: 0,
                entropy_rebalance_interval: 100,
            }),
            d_vec_in: None,
            d_vec_out: None,
            d_ffn_gate: None,
            d_ffn_up: None,
            d_ffn_acc: None,
            host_down_tmp: Vec::new(),
            prefill_scratch: None,
            vec_in_cap: 0,
            vec_out_cap: 0,
            hits: 0,
            misses: 0,
            bytes_uploaded: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn resident_count(&self) -> usize {
        self.entries.len()
    }

    /// Initializes the GDDR7 MoE expert slab pool across `active_layers` (or all layers when `None`).
    ///
    /// Strictly reserves every byte through `try_reserve_vram`, round-robin warm-preloads experts
    /// (capped at `max_warm_sec`), and pre-allocates remaining free slots for zero-alloc live admission.
    pub fn try_init_for_contract<L, R>(
        ctx: Arc<CudaContext>,
        contract: &ValidatedModelContract,
        active_layers: Option<Range<usize>>,
        max_warm_sec: f64,
        loader: &L,
        mut try_reserve_vram: R,
    ) -> Self
    where
        L: GpuMoeSliceLoader,
        R: FnMut(u64) -> bool,
    {
        let d_emb = contract.d_emb;
        let mut targets: Vec<MoeLayerTarget> = Vec::new();
        let mut max_in = d_emb;
        let mut max_out = d_emb;
        let mut max_experts = 1usize;
        let mut max_expert_dim = d_emb;
        let mut max_top_k = 8usize;

        for (il, l) in contract.layers.iter().enumerate() {
            if let Some(ref range) = active_layers {
                if !range.contains(&il) {
                    continue;
                }
            }
            if let ValidatedFfn::Moe {
                router_cfg,
                experts,
                n_experts,
                expert_dim,
                shared,
                ..
            } = &l.ffn
            {
                max_in = max_in.max(*expert_dim);
                max_out = max_out.max(*n_experts).max(*expert_dim);
                max_experts = max_experts.max(*n_experts);
                max_expert_dim = max_expert_dim.max(*expert_dim);
                max_top_k = max_top_k.max(router_cfg.top_k);
                if let Some(sh) = shared {
                    max_in = max_in.max(sh.shared_dim);
                    max_out = max_out.max(sh.shared_dim);
                }
                match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        targets.push(MoeLayerTarget::Packed3D {
                            layer_idx: il,
                            gate: *gate_exps,
                            up: *up_exps,
                            down: *down_exps,
                            n_experts: *n_experts,
                            expert_dim: *expert_dim,
                        });
                    }
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        targets.push(MoeLayerTarget::Unfused {
                            layer_idx: il,
                            gate: gate_exps.clone(),
                            up: up_exps.clone(),
                            down: down_exps.clone(),
                            n_experts: *n_experts,
                        });
                    }
                }
            }
        }

        if targets.is_empty() {
            return Self::empty();
        }

        let scratch_bytes = ((max_in + max_out) * 4) as u64;
        if !try_reserve_vram(scratch_bytes) {
            return Self::empty();
        }
        let Ok(d_vec_in) = CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_in.max(1) * 4) else {
            return Self::empty();
        };
        let Ok(d_vec_out) = CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_out.max(1) * 4) else {
            return Self::empty();
        };

        // Reserve fused on-GPU expert FFN scratch (gate, up, acc) so multi-expert GPU layers
        // accumulate asynchronously with 1 sync/layer instead of 3*top_k syncs/layer!
        let ffn_scratch_bytes = ((2 * max_expert_dim + d_emb) * 4) as u64;
        let (d_ffn_gate, d_ffn_up, d_ffn_acc) = if try_reserve_vram(ffn_scratch_bytes) {
            match (
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_expert_dim.max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), max_expert_dim.max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), d_emb.max(1) * 4),
            ) {
                (Ok(g), Ok(u), Ok(a)) => (Some(g), Some(u), Some(a)),
                _ => (None, None, None),
            }
        } else {
            (None, None, None)
        };

        // Reserve GPU MoE prefill bucketing + batched expert GEMM scratch (`m >= 16`) inside
        // WddmVramBudget (`0.0 MiB` spill), stepping down batch_cap cleanly if VRAM is tight.
        let mut prefill_scratch = None;
        let capped_e = max_experts.clamp(1, MOE_GPU_BUCKET_MAX_EXPERTS);
        let capped_k = max_top_k.clamp(1, 16);
        for &cand_m in &[256usize, 128, 64, 32, 16] {
            let router_bytes = (cand_m * capped_e + capped_e) * 4;
            let bucket_bytes = (cand_m * capped_k * 4 + (capped_e + 1) + capped_e.div_ceil(64) * 2) * 4;
            let act_bytes = cand_m * (2 * d_emb + 2 * max_expert_dim) * 4;
            let need = (router_bytes + bucket_bytes + act_bytes) as u64;
            if !try_reserve_vram(need) {
                continue;
            }
            if let (
                Ok(d_router_logits),
                Ok(d_router_bias),
                Ok(d_topk_eids),
                Ok(d_topk_weights),
                Ok(d_expert_offsets),
                Ok(d_bucket_token_ids),
                Ok(d_bucket_weights),
                Ok(d_active_mask),
                Ok(d_batch_in),
                Ok(d_batch_gate),
                Ok(d_batch_up),
                Ok(d_batch_out),
            ) = (
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * capped_e).max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), capped_e * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * capped_k).max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * capped_k).max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (capped_e + 1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * capped_k).max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * capped_k).max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), capped_e.div_ceil(64).max(1) * 8),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * d_emb).max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * max_expert_dim).max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * max_expert_dim).max(1) * 4),
                CudaDeviceBuffer::alloc(Arc::clone(&ctx), (cand_m * d_emb).max(1) * 4),
            ) {
                prefill_scratch = Some(MoePrefillGpuScratch {
                    batch_cap: cand_m,
                    max_experts: capped_e,
                    max_top_k: capped_k,
                    d_router_logits,
                    d_router_bias,
                    d_topk_eids,
                    d_topk_weights,
                    d_expert_offsets,
                    d_bucket_token_ids,
                    d_bucket_weights,
                    d_active_mask,
                    d_batch_in,
                    d_batch_gate,
                    d_batch_up,
                    d_batch_out,
                });
                break;
            }
        }

        let mut entries: HashMap<MoeSliceKey, GpuWeightSlice> = HashMap::new();
        let mut order: VecDeque<MoeSliceKey> = VecDeque::new();
        let mut free_slots: Vec<CudaDeviceBuffer> = Vec::new();
        let mut preloaded_bytes = 0u64;
        let mut free_bytes = 0u64;
        let mut sample_slice_bytes = 0usize;
        let mut budget_full = false;
        let total_slices: usize = targets
            .iter()
            .map(|t| match t {
                MoeLayerTarget::Packed3D { n_experts, .. }
                | MoeLayerTarget::Unfused { n_experts, .. } => *n_experts * 3,
            })
            .sum();
        let free_vram_now = ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
        let mut fits_in_vram = false;
        let t_warm = Instant::now();

        // Layer-major sequential preload when fit-in-VRAM (contiguous GGUF reads), or
        // time-bounded round-robin warm + free-slot pre-reservation when oversized!
        'warm: for target in &targets {
            let n_exp = match target {
                MoeLayerTarget::Packed3D { n_experts, .. }
                | MoeLayerTarget::Unfused { n_experts, .. } => *n_experts,
            };
            for eid in 0..n_exp {
                if sample_slice_bytes > 0
                    && !fits_in_vram
                    && t_warm.elapsed().as_secs_f64() >= max_warm_sec
                {
                    break 'warm;
                }
                match target {
                    MoeLayerTarget::Packed3D {
                        gate,
                        up,
                        down,
                        expert_dim,
                        ..
                    } => {
                        for &(tid, exp_rows) in &[(*gate, *expert_dim), (*up, *expert_dim), (*down, d_emb)] {
                            let Ok((bytes, rows, cols, quant, layout)) =
                                loader.load_packed_slice(tid, eid, exp_rows)
                            else {
                                continue;
                            };
                            if sample_slice_bytes == 0 {
                                sample_slice_bytes = bytes.len();
                                let est_total = (total_slices as u64)
                                    .saturating_mul(sample_slice_bytes as u64);
                                fits_in_vram = est_total > 0
                                    && est_total <= free_vram_now.saturating_mul(85) / 100;
                            } else {
                                sample_slice_bytes = sample_slice_bytes.max(bytes.len());
                            }
                            if !try_reserve_vram(bytes.len() as u64) {
                                budget_full = true;
                                break 'warm;
                            }
                            let Ok(buf) = CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes.len().max(4)) else {
                                budget_full = true;
                                break 'warm;
                            };
                            if buf.copy_from_host_sync(&bytes).is_err() {
                                budget_full = true;
                                break 'warm;
                            }
                            loader.evict_host_packed_slice(tid, eid);
                            preloaded_bytes += bytes.len() as u64;
                            let oflo_l = to_oflo_layout(layout);
                            entries.insert(
                                (tid, eid),
                                GpuWeightSlice {
                                    buf,
                                    rows: rows as u32,
                                    cols: cols as u32,
                                    quant: OfloQuantFormat::from(quant),
                                    layout: oflo_l,
                                    use_iq_gemv: is_iq_lut_quant(quant)
                                        && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
                                    hits: 1,
                                },
                            );
                            order.push_back((tid, eid));
                            if !fits_in_vram && max_warm_sec <= 0.0 {
                                break 'warm;
                            }
                        }
                    }
                    MoeLayerTarget::Unfused {
                        gate,
                        up,
                        down,
                        ..
                    } => {
                        for tid in [gate[eid], up[eid], down[eid]] {
                            let Ok((bytes, rows, cols, quant, layout)) = loader.load_unfused_2d(tid) else {
                                continue;
                            };
                            if sample_slice_bytes == 0 {
                                sample_slice_bytes = bytes.len();
                                let est_total = (total_slices as u64)
                                    .saturating_mul(sample_slice_bytes as u64);
                                fits_in_vram = est_total > 0
                                    && est_total <= free_vram_now.saturating_mul(85) / 100;
                            } else {
                                sample_slice_bytes = sample_slice_bytes.max(bytes.len());
                            }
                            if !try_reserve_vram(bytes.len() as u64) {
                                budget_full = true;
                                break 'warm;
                            }
                            let Ok(buf) = CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes.len().max(4)) else {
                                budget_full = true;
                                break 'warm;
                            };
                            if buf.copy_from_host_sync(&bytes).is_err() {
                                budget_full = true;
                                break 'warm;
                            }
                            loader.evict_host_unfused_2d(tid);
                            preloaded_bytes += bytes.len() as u64;
                            let oflo_l = to_oflo_layout(layout);
                            entries.insert(
                                (tid, 0),
                                GpuWeightSlice {
                                    buf,
                                    rows: rows as u32,
                                    cols: cols as u32,
                                    quant: OfloQuantFormat::from(quant),
                                    layout: oflo_l,
                                    use_iq_gemv: is_iq_lut_quant(quant)
                                        && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
                                    hits: 1,
                                },
                            );
                            order.push_back((tid, 0));
                            if !fits_in_vram && max_warm_sec <= 0.0 {
                                break 'warm;
                            }
                        }
                    }
                }
            }
        }

        // Pre-reserve remaining free GDDR7 slots up to budget if boot warm-up stopped early.
        if !budget_full && sample_slice_bytes > 0 {
            let max_live_slots = targets.len() * max_experts * 3;
            while entries.len() + free_slots.len() < max_live_slots
                && try_reserve_vram(sample_slice_bytes as u64)
            {
                match CudaDeviceBuffer::alloc(Arc::clone(&ctx), sample_slice_bytes) {
                    Ok(buf) => {
                        free_bytes += sample_slice_bytes as u64;
                        free_slots.push(buf);
                    }
                    Err(_) => break,
                }
            }
        }

        let max_entries = entries.len() + free_slots.len();
        let mut tier_cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: contract.n_layer.max(1) as u16,
            num_experts_per_layer: max_experts.max(1) as u16,
            total_vram_slots: max_entries as u32,
            vram_base_dev_ptr: 0,
            vram_slot_stride_bytes: sample_slice_bytes.max(1024) as u64,
            crf_half_life_steps: 64.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        for target in &targets {
            let (lidx, n_exp) = match target {
                MoeLayerTarget::Packed3D {
                    layer_idx,
                    n_experts,
                    ..
                }
                | MoeLayerTarget::Unfused {
                    layer_idx,
                    n_experts,
                    ..
                } => (*layer_idx, *n_experts),
            };
            for eid in 0..n_exp {
                let key = ExpertKey::new(lidx as u16, eid as u16);
                let is_resident = match target {
                    MoeLayerTarget::Packed3D { gate, .. } => entries.contains_key(&(*gate, eid)),
                    MoeLayerTarget::Unfused { gate, .. } => entries.contains_key(&(gate[eid], 0)),
                };
                if is_resident {
                    tier_cache.register_vram_static_expert(
                        key,
                        0,
                        sample_slice_bytes.min(u32::MAX as usize) as u32,
                    );
                } else {
                    tier_cache.register_pinned_ram_expert(
                        key,
                        0,
                        sample_slice_bytes as u64,
                        0,
                        1.0,
                    );
                }
            }
        }

        if max_entries > 0 {
            eprintln!(
                "[oflo-engine] GpuMoeExpertPool: {} GDDR7 MoE expert slots across {} layers ({:.1} MiB preloaded + {:.1} MiB live pool, 0.0 MiB spill)",
                max_entries,
                targets.len(),
                preloaded_bytes as f64 / (1024.0 * 1024.0),
                free_bytes as f64 / (1024.0 * 1024.0),
            );
        }

        Self {
            entries,
            order,
            free_slots,
            max_entries,
            tier_cache,
            d_vec_in: Some(d_vec_in),
            d_vec_out: Some(d_vec_out),
            d_ffn_gate,
            d_ffn_up,
            d_ffn_acc,
            host_down_tmp: vec![0.0_f32; d_emb],
            prefill_scratch,
            vec_in_cap: max_in,
            vec_out_cap: max_out,
            hits: 0,
            misses: 0,
            bytes_uploaded: preloaded_bytes,
        }
    }

    /// Ensures `key` is resident in GDDR7 VRAM by admitting into a pre-reserved free slot or
    /// recycling the oldest resident slot with sufficient capacity (zero `cuMemAlloc`).
    fn ensure_slice_resident<F>(
        &mut self,
        key: MoeSliceKey,
        load_fn: F,
        telemetry: Option<&EngineTelemetry>,
    ) -> bool
    where
        F: FnOnce() -> Result<LoadedMatrix2d, String>,
    {
        if self.max_entries == 0 {
            return false;
        }
        if self.entries.contains_key(&key) {
            self.hits += 1;
            if let Some(t) = telemetry {
                t.moe_cache_hits_total.fetch_add(1, Ordering::Relaxed);
            }
            return true;
        }
        let Ok((bytes, rows, cols, quant, layout)) = load_fn() else {
            return false;
        };
        let maybe_buf = if let Some(pos) = self
            .free_slots
            .iter()
            .position(|b| b.len() >= bytes.len())
        {
            Some(self.free_slots.swap_remove(pos))
        } else {
            let mut evicted = None;
            let n = self.order.len();
            for _ in 0..n {
                if let Some(old_k) = self.order.pop_front() {
                    if let Some(old_w) = self.entries.remove(&old_k) {
                        if old_w.buf.len() >= bytes.len() {
                            evicted = Some(old_w.buf);
                            break;
                        } else {
                            self.entries.insert(old_k, old_w);
                            self.order.push_back(old_k);
                        }
                    }
                }
            }
            evicted
        };
        let Some(buf) = maybe_buf else {
            return false;
        };
        if buf.copy_from_host_sync(&bytes).is_err() {
            self.free_slots.push(buf);
            return false;
        }
        self.misses += 1;
        self.bytes_uploaded += bytes.len() as u64;
        if let Some(t) = telemetry {
            t.moe_cache_misses_total.fetch_add(1, Ordering::Relaxed);
            t.moe_cache_bytes_uploaded_total
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
        let oflo_l = to_oflo_layout(layout);
        self.entries.insert(
            key,
            GpuWeightSlice {
                buf,
                rows: rows as u32,
                cols: cols as u32,
                quant: OfloQuantFormat::from(quant),
                layout: oflo_l,
                use_iq_gemv: is_iq_lut_quant(quant)
                    && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
                hits: 1,
            },
        );
        self.order.push_back(key);
        true
    }

    /// Elastic VRAM reclamation: frees unused pre-allocated `free_slots` first, then evicts
    /// coldest resident expert buffers down to `min_keep_entries` so GDDR7 VRAM is returned
    /// immediately to Windows when idle or when external/background processes need VRAM.
    pub fn shrink_vram_bytes(&mut self, target_release_bytes: u64, min_keep_entries: usize) -> u64 {
        if target_release_bytes == 0 || (self.free_slots.is_empty() && self.entries.len() <= min_keep_entries) {
            return 0;
        }
        let mut released = 0u64;
        while released < target_release_bytes {
            let Some(buf) = self.free_slots.pop() else {
                break;
            };
            released = released.saturating_add(buf.len() as u64);
            drop(buf);
        }
        while released < target_release_bytes && self.entries.len() > min_keep_entries {
            let Some(old_k) = self.order.pop_front() else {
                break;
            };
            if let Some(old_w) = self.entries.remove(&old_k) {
                released = released.saturating_add(old_w.buf.len() as u64);
                drop(old_w);
            }
        }
        self.max_entries = self.entries.len() + self.free_slots.len();
        released
    }

    #[inline]
    unsafe fn launch_slice_gemv(
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        w: &GpuWeightSlice,
        x_ptr: CudaDevicePtr,
        y_ptr: CudaDevicePtr,
        accumulate: u8,
        scale: f32,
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
            accumulate,
            _pad: 0,
            scale,
            _pad2: 0,
        };
        if w.use_iq_gemv && KernelDispatcher::gemv_iq_supports_cols(w.cols) {
            dispatcher
                .gemv_iq(stream, desc)
                .map_err(|e| format!("gpu_moe_pool gemv_iq: {e}"))
        } else {
            dispatcher
                .gemv(stream, desc)
                .map_err(|e| format!("gpu_moe_pool gemv: {e}"))
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_slice_linear_batch(
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        w: &GpuWeightSlice,
        a_ptr: CudaDevicePtr,
        c_ptr: CudaDevicePtr,
        m: usize,
        force_fp32: bool,
    ) -> Result<(), String> {
        if m == 1 {
            return Self::launch_slice_gemv(dispatcher, stream, w, a_ptr, c_ptr, 0, 1.0);
        }
        if m >= MOE_PREFILL_MMA_MIN_BUCKET && !force_fp32 && !w.use_iq_gemv {
            let desc = OfloGemmDesc {
                weight_ptr: w.buf.dev_ptr().as_raw(),
                a_ptr: a_ptr.as_raw(),
                c_ptr: c_ptr.as_raw(),
                m: m as u32,
                n: w.rows,
                k: w.cols,
                quant_format: w.quant as u16,
                weight_layout: w.layout as u8,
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
        let mut row_off = 0usize;
        while row_off < m {
            let cm = (m - row_off).min(8);
            if w.use_iq_gemv {
                for t in 0..cm {
                    let xp = a_ptr.offset(((row_off + t) * (w.cols as usize) * 4) as u64);
                    let yp = c_ptr.offset(((row_off + t) * (w.rows as usize) * 4) as u64);
                    Self::launch_slice_gemv(dispatcher, stream, w, xp, yp, 0, 1.0)?;
                }
            } else {
                let desc = OfloGemmDesc {
                    weight_ptr: w.buf.dev_ptr().as_raw(),
                    a_ptr: a_ptr.as_raw() + (row_off * (w.cols as usize) * 4) as u64,
                    c_ptr: c_ptr.as_raw() + (row_off * (w.rows as usize) * 4) as u64,
                    m: cm as u32,
                    n: w.rows,
                    k: w.cols,
                    quant_format: w.quant as u16,
                    weight_layout: w.layout as u8,
                    a_dtype: OfloActivationDtype::F32 as u8,
                    c_dtype: OfloActivationDtype::F32 as u8,
                    accumulate: 0,
                    _pad: 0,
                    alpha: 1.0,
                    beta: 0.0,
                };
                dispatcher
                    .gemv_batch(stream, desc)
                    .map_err(|e| format!("gpu_moe_pool gemv_batch: {e}"))?;
            }
            row_off += cm;
        }
        Ok(())
    }

    /// Attempts to run a single MoE expert slice GEMV on Blackwell GDDR7.
    ///
    /// - On hit: executes directly on GDDR7 with zero PCIe H2D.
    /// - On miss with available/evictable VRAM slot: uploads from host via `load_fn` into a
    ///   pre-reserved slot (zero `cuMemAlloc`) and executes on GDDR7.
    /// - Returns `Ok(false)` if this pool has no VRAM capacity or scratch is too small.
    #[allow(clippy::too_many_arguments)]
    pub fn try_gemv_slice<F>(
        &mut self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        key: MoeSliceKey,
        x: &[f32],
        out: &mut [f32],
        load_fn: F,
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<bool, String>
    where
        F: FnOnce() -> Result<LoadedMatrix2d, String>,
    {
        if self.max_entries == 0 || x.len() > self.vec_in_cap || out.len() > self.vec_out_cap {
            return Ok(false);
        }
        let (Some(ref d_in), Some(ref d_out)) = (&self.d_vec_in, &self.d_vec_out) else {
            return Ok(false);
        };

        // Admit into pre-reserved VRAM slot on miss
        if !self.entries.contains_key(&key) {
            let Ok((bytes, rows, cols, quant, layout)) = load_fn() else {
                return Ok(false);
            };
            let maybe_buf = if let Some(pos) = self
                .free_slots
                .iter()
                .position(|b| b.len() >= bytes.len())
            {
                Some(self.free_slots.swap_remove(pos))
            } else {
                // Evict oldest resident slice with sufficient capacity (FIFO/LRU recycling)
                let mut evicted = None;
                let n = self.order.len();
                for _ in 0..n {
                    if let Some(old_k) = self.order.pop_front() {
                        if let Some(old_w) = self.entries.remove(&old_k) {
                            if old_w.buf.len() >= bytes.len() {
                                evicted = Some(old_w.buf);
                                break;
                            } else {
                                self.entries.insert(old_k, old_w);
                                self.order.push_back(old_k);
                            }
                        }
                    }
                }
                evicted
            };
            let Some(buf) = maybe_buf else {
                return Ok(false);
            };
            if buf.copy_from_host_sync(&bytes).is_err() {
                self.free_slots.push(buf);
                return Ok(false);
            }
            self.misses += 1;
            self.bytes_uploaded += bytes.len() as u64;
            if let Some(t) = telemetry {
                t.moe_cache_misses_total.fetch_add(1, Ordering::Relaxed);
                t.moe_cache_bytes_uploaded_total
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
            }
            let oflo_l = to_oflo_layout(layout);
            self.entries.insert(
                key,
                GpuWeightSlice {
                    buf,
                    rows: rows as u32,
                    cols: cols as u32,
                    quant: OfloQuantFormat::from(quant),
                    layout: oflo_l,
                    use_iq_gemv: is_iq_lut_quant(quant)
                        && KernelDispatcher::gemv_iq_supports_cols(cols as u32),
                    hits: 1,
                },
            );
            self.order.push_back(key);
        } else {
            self.hits += 1;
            if let Some(t) = telemetry {
                t.moe_cache_hits_total.fetch_add(1, Ordering::Relaxed);
            }
        }

        let Some(w) = self.entries.get_mut(&key) else {
            return Ok(false);
        };
        if x.len() != w.cols as usize || out.len() != w.rows as usize {
            return Ok(false);
        }
        w.hits += 1;

        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        d_in.copy_from_host_sync(x_bytes)
            .map_err(|e| format!("gpu_moe_pool h2d x: {e}"))?;
        let desc = OfloGemvDesc {
            weight_ptr: w.buf.dev_ptr().as_raw(),
            x_ptr: d_in.dev_ptr().as_raw(),
            y_ptr: d_out.dev_ptr().as_raw(),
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
        unsafe {
            if w.use_iq_gemv {
                dispatcher
                    .gemv_iq(stream, desc)
                    .map_err(|e| format!("gpu_moe_pool gemv_iq: {e}"))?;
            } else {
                dispatcher
                    .gemv(stream, desc)
                    .map_err(|e| format!("gpu_moe_pool gemv: {e}"))?;
            }
        }
        ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
        ctx.driver()
            .check("cuStreamSynchronize", unsafe {
                (ctx.driver().cu_stream_synchronize)(stream.as_raw())
            })
            .map_err(|e| format!("gpu_moe_pool sync: {e}"))?;
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len() * 4) };
        d_out
            .copy_to_host_sync(out_bytes)
            .map_err(|e| format!("gpu_moe_pool d2h out: {e}"))?;
        Ok(true)
    }

    /// Executes a full `ValidatedFfn::Moe` layer (router + top-K routed experts + optional shared
    /// expert) using GDDR7 VRAM slots from this pool with seamless CPU fallback for any slice
    /// that cannot fit in VRAM.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_ffn_hybrid<W, L>(
        &mut self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        layer: &ValidatedLayerContract,
        weights: &W,
        loader: &L,
        scratch: &mut CpuTypedScratch,
        d_emb: usize,
        pos: usize,
        telemetry: Option<&EngineTelemetry>,
        tap: &mut Option<&mut dyn ParityTapSink>,
    ) -> Result<(), String>
    where
        W: CpuTypedWeightReader,
        L: GpuMoeSliceLoader,
    {
        let ValidatedFfn::Moe {
            router_w,
            router_bias,
            router_cfg,
            experts,
            n_experts,
            expert_dim,
            swiglu_clamp_exp,
            shared,
            swiglu_clamp_shexp,
        } = &layer.ffn
        else {
            return Err(format!("layer {} is not MoE", layer.layer_idx));
        };

        scratch.ffn_acc[..d_emb].fill(0.0);
        let n_exp = *n_experts;
        let ed = *expert_dim;
        let act_kind = layer.ffn_activation;

        weights.matvec_2d(
            *router_w,
            &scratch.normed[..d_emb],
            &mut scratch.router_logits[..n_exp],
        )?;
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

        let is_llama4_input_scale = router_cfg.gating_func == MoeGatingFunc::Llama4InputScale;
        if let ExpertStorageBinding::Packed3D {
            gate_exps,
            up_exps,
            down_exps,
        } = experts
        {
            let mut eids = [0usize; 16];
            let n = scratch.routed_selected.len().min(eids.len());
            for (i, &(eid, _)) in scratch.routed_selected.iter().take(n).enumerate() {
                eids[i] = eid;
            }
            weights.prefetch_moe_slices(*gate_exps, *up_exps, *down_exps, &eids[..n]);
        }

        if self.host_down_tmp.len() < d_emb {
            self.host_down_tmp.resize(d_emb, 0.0);
        }

        // Fast zero-intermediate-sync GPU path: when fused FFN scratch buffers exist and input
        // is shared across routed experts (`!is_llama4_input_scale`), upload `normed` ONCE,
        // run every VRAM-resident expert's (gate, up, activation, scaled-accumulate down)
        // asynchronously on `stream` in canonical ascending `expert_id` order, and perform ONE
        // single D2H sync at the end of the layer instead of 3 * top_k syncs!
        let can_fused_gpu = !is_llama4_input_scale
            && self.max_entries > 0
            && d_emb <= self.vec_in_cap
            && ed <= self.vec_out_cap
            && self.d_vec_in.is_some()
            && self.d_ffn_gate.is_some()
            && self.d_ffn_up.is_some()
            && self.d_ffn_acc.is_some();
        let mut gpu_acc_dirty = false;
        let mut gpu_in_uploaded = false;

        for idx in 0..scratch.routed_selected.len() {
            let (eid, w) = scratch.routed_selected[idx];
            let x_in: &[f32] = if is_llama4_input_scale {
                for i in 0..d_emb {
                    scratch.scaled_in[i] = scratch.normed[i] * w;
                }
                &scratch.scaled_in[..d_emb]
            } else {
                &scratch.normed[..d_emb]
            };
            let out_scale = if is_llama4_input_scale { 1.0 } else { w };

            if can_fused_gpu {
                let (g_key, u_key, d_key, all_ready) = match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let gk = (*gate_exps, eid);
                        let uk = (*up_exps, eid);
                        let dk = (*down_exps, eid);
                        let ok = self.ensure_slice_resident(
                            gk,
                            || loader.load_packed_slice(*gate_exps, eid, ed),
                            telemetry,
                        ) && self.ensure_slice_resident(
                            uk,
                            || loader.load_packed_slice(*up_exps, eid, ed),
                            telemetry,
                        ) && self.ensure_slice_resident(
                            dk,
                            || loader.load_packed_slice(*down_exps, eid, d_emb),
                            telemetry,
                        );
                        (gk, uk, dk, ok)
                    }
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let gid = gate_exps[eid];
                        let uid = up_exps[eid];
                        let did = down_exps[eid];
                        let gk = (gid, 0);
                        let uk = (uid, 0);
                        let dk = (did, 0);
                        let ok = self.ensure_slice_resident(
                            gk,
                            || loader.load_unfused_2d(gid),
                            telemetry,
                        ) && self.ensure_slice_resident(
                            uk,
                            || loader.load_unfused_2d(uid),
                            telemetry,
                        ) && self.ensure_slice_resident(
                            dk,
                            || loader.load_unfused_2d(did),
                            telemetry,
                        );
                        (gk, uk, dk, ok)
                    }
                };

                if all_ready {
                    let shapes_ok = matches!(
                        (
                            self.entries.get(&g_key),
                            self.entries.get(&u_key),
                            self.entries.get(&d_key),
                        ),
                        (Some(gw), Some(uw), Some(dw))
                            if gw.cols as usize == d_emb
                                && gw.rows as usize == ed
                                && uw.cols as usize == d_emb
                                && uw.rows as usize == ed
                                && dw.cols as usize == ed
                                && dw.rows as usize == d_emb
                    );
                    if shapes_ok {
                        let d_in_ptr = self.d_vec_in.as_ref().unwrap().dev_ptr();
                        let d_gate_ptr = self.d_ffn_gate.as_ref().unwrap().dev_ptr();
                        let d_up_ptr = self.d_ffn_up.as_ref().unwrap().dev_ptr();
                        let d_acc_ptr = self.d_ffn_acc.as_ref().unwrap().dev_ptr();
                        if !gpu_in_uploaded {
                            let x_bytes = unsafe {
                                std::slice::from_raw_parts(x_in.as_ptr() as *const u8, d_emb * 4)
                            };
                            memcpy_h2d_async_moe(ctx, d_in_ptr, x_bytes, stream)?;
                            memset_zero_async_moe(ctx, d_acc_ptr, d_emb * 4, stream)?;
                            gpu_in_uploaded = true;
                        }
                        if let Some(gw) = self.entries.get_mut(&g_key) {
                            gw.hits += 1;
                            unsafe {
                                Self::launch_slice_gemv(
                                    dispatcher,
                                    stream,
                                    gw,
                                    d_in_ptr,
                                    d_gate_ptr,
                                    0,
                                    1.0,
                                )?;
                            }
                        }
                        if let Some(uw) = self.entries.get_mut(&u_key) {
                            uw.hits += 1;
                            unsafe {
                                Self::launch_slice_gemv(
                                    dispatcher,
                                    stream,
                                    uw,
                                    d_in_ptr,
                                    d_up_ptr,
                                    0,
                                    1.0,
                                )?;
                            }
                        }
                        unsafe {
                            launch_moe_ffn_activation_gpu(
                                dispatcher,
                                stream,
                                act_kind,
                                d_gate_ptr,
                                d_up_ptr,
                                d_gate_ptr,
                                ed as u32,
                                *swiglu_clamp_exp,
                            )?;
                        }
                        if let Some(dw) = self.entries.get_mut(&d_key) {
                            dw.hits += 1;
                            unsafe {
                                Self::launch_slice_gemv(
                                    dispatcher,
                                    stream,
                                    dw,
                                    d_gate_ptr,
                                    d_acc_ptr,
                                    1,
                                    out_scale,
                                )?;
                            }
                        }
                        gpu_acc_dirty = true;
                        continue;
                    }
                }
            }

            let mut down_tmp = std::mem::take(&mut self.host_down_tmp);
            down_tmp.resize(d_emb, 0.0);
            match experts {
                ExpertStorageBinding::Packed3D {
                    gate_exps,
                    up_exps,
                    down_exps,
                } => {
                    if !self.try_gemv_slice(
                        ctx,
                        dispatcher,
                        stream,
                        (*gate_exps, eid),
                        x_in,
                        &mut scratch.ffn_gate[..ed],
                        || loader.load_packed_slice(*gate_exps, eid, ed),
                        telemetry,
                    )? {
                        weights.matvec_3d_slice(
                            *gate_exps,
                            eid,
                            false,
                            x_in,
                            &mut scratch.ffn_gate[..ed],
                        )?;
                    }
                    if !self.try_gemv_slice(
                        ctx,
                        dispatcher,
                        stream,
                        (*up_exps, eid),
                        x_in,
                        &mut scratch.ffn_up[..ed],
                        || loader.load_packed_slice(*up_exps, eid, ed),
                        telemetry,
                    )? {
                        weights.matvec_3d_slice(
                            *up_exps,
                            eid,
                            false,
                            x_in,
                            &mut scratch.ffn_up[..ed],
                        )?;
                    }
                    for i in 0..ed {
                        scratch.ffn_gate[i] = apply_ffn_activation_f32(
                            act_kind,
                            scratch.ffn_gate[i],
                            scratch.ffn_up[i],
                            *swiglu_clamp_exp,
                        );
                    }
                    if self.try_gemv_slice(
                        ctx,
                        dispatcher,
                        stream,
                        (*down_exps, eid),
                        &scratch.ffn_gate[..ed],
                        &mut down_tmp[..d_emb],
                        || loader.load_packed_slice(*down_exps, eid, d_emb),
                        telemetry,
                    )? {
                        for (dst, &v) in scratch.ffn_acc[..d_emb]
                            .iter_mut()
                            .zip(down_tmp[..d_emb].iter())
                        {
                            *dst += out_scale * v;
                        }
                    } else {
                        weights.matvec_3d_slice_scaled_add(
                            *down_exps,
                            eid,
                            &scratch.ffn_gate[..ed],
                            out_scale,
                            &mut scratch.ffn_acc[..d_emb],
                        )?;
                    }
                }
                ExpertStorageBinding::UnfusedPerExpert {
                    gate_exps,
                    up_exps,
                    down_exps,
                } => {
                    let g_id = gate_exps[eid];
                    let u_id = up_exps[eid];
                    let d_id = down_exps[eid];
                    if !self.try_gemv_slice(
                        ctx,
                        dispatcher,
                        stream,
                        (g_id, 0),
                        x_in,
                        &mut scratch.ffn_gate[..ed],
                        || loader.load_unfused_2d(g_id),
                        telemetry,
                    )? {
                        weights.matvec_2d(g_id, x_in, &mut scratch.ffn_gate[..ed])?;
                    }
                    if !self.try_gemv_slice(
                        ctx,
                        dispatcher,
                        stream,
                        (u_id, 0),
                        x_in,
                        &mut scratch.ffn_up[..ed],
                        || loader.load_unfused_2d(u_id),
                        telemetry,
                    )? {
                        weights.matvec_2d(u_id, x_in, &mut scratch.ffn_up[..ed])?;
                    }
                    for i in 0..ed {
                        scratch.ffn_gate[i] = apply_ffn_activation_f32(
                            act_kind,
                            scratch.ffn_gate[i],
                            scratch.ffn_up[i],
                            *swiglu_clamp_exp,
                        );
                    }
                    if self.try_gemv_slice(
                        ctx,
                        dispatcher,
                        stream,
                        (d_id, 0),
                        &scratch.ffn_gate[..ed],
                        &mut down_tmp[..d_emb],
                        || loader.load_unfused_2d(d_id),
                        telemetry,
                    )? {
                        for (dst, &v) in scratch.ffn_acc[..d_emb]
                            .iter_mut()
                            .zip(down_tmp[..d_emb].iter())
                        {
                            *dst += out_scale * v;
                        }
                    } else {
                        weights.matvec_2d_scaled_add(
                            d_id,
                            &scratch.ffn_gate[..ed],
                            out_scale,
                            &mut scratch.ffn_acc[..d_emb],
                        )?;
                    }
                }
            }
            self.host_down_tmp = down_tmp;
        }

        if gpu_acc_dirty {
            ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
            ctx.driver()
                .check("cuStreamSynchronize", unsafe {
                    (ctx.driver().cu_stream_synchronize)(stream.as_raw())
                })
                .map_err(|e| format!("gpu_moe_pool fused sync: {e}"))?;
            let out_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    self.host_down_tmp.as_mut_ptr() as *mut u8,
                    d_emb * 4,
                )
            };
            self.d_ffn_acc
                .as_ref()
                .unwrap()
                .copy_to_host_sync(out_bytes)
                .map_err(|e| format!("gpu_moe_pool fused d2h acc: {e}"))?;
            for (dst, &v) in scratch.ffn_acc[..d_emb]
                .iter_mut()
                .zip(self.host_down_tmp[..d_emb].iter())
            {
                *dst += v;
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
                scratch.ffn_gate[i] = apply_ffn_activation_f32(
                    act_kind,
                    scratch.ffn_gate[i],
                    scratch.ffn_up[i],
                    *swiglu_clamp_shexp,
                );
            }
            weights.matvec_2d_scaled_add(
                sh.down,
                &scratch.ffn_gate[..sdim],
                sh_scale,
                &mut scratch.ffn_acc[..d_emb],
            )?;
        }

        Ok(())
    }

    /// Batched expert-major MoE prefill (`m >= 16`) using GPU-side `oflo_moe_prefill_bucket_gpu`
    /// CSR bucketing (when eligible & available) and Blackwell Tensor Core `oflo_gemm_bf16_mma`
    /// for buckets with `>= 16` tokens, preserving canonical ascending `expert_id` reduction order.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_moe_ffn_prefill_batch<W, L>(
        &mut self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        layer: &ValidatedLayerContract,
        weights: &W,
        loader: &L,
        scratch: &mut CpuTypedScratch,
        normed_batch: &[f32],
        ffn_acc_batch: &mut [f32],
        d_emb: usize,
        m: usize,
        force_fp32: bool,
        telemetry: Option<&EngineTelemetry>,
    ) -> Result<(), String>
    where
        W: CpuTypedWeightReader,
        L: GpuMoeSliceLoader,
    {
        let ValidatedFfn::Moe {
            router_w,
            router_bias,
            router_cfg,
            experts,
            n_experts,
            expert_dim,
            swiglu_clamp_exp,
            shared,
            swiglu_clamp_shexp,
        } = &layer.ffn
        else {
            return Err(format!("layer {} is not MoE", layer.layer_idx));
        };

        let n_exp = *n_experts;
        let ed = *expert_dim;
        let top_k = router_cfg.top_k.min(n_exp);
        let act_kind = layer.ffn_activation;
        ffn_acc_batch[..m * d_emb].fill(0.0);

        // 1. Compute router logits for all `m` tokens.
        let mut all_logits = vec![0.0_f32; m * n_exp];
        for t in 0..m {
            weights.matvec_2d(
                *router_w,
                &normed_batch[t * d_emb..(t + 1) * d_emb],
                &mut all_logits[t * n_exp..(t + 1) * n_exp],
            )?;
        }
        let has_bias = if let Some(rb) = router_bias {
            weights.read_1d_f32(*rb, &mut scratch.router_bias[..n_exp])?;
            true
        } else {
            false
        };

        // 2. Build canonical ascending `expert_id` CSR buckets via `oflo_moe_prefill_bucket_gpu`
        //    when available & compatible, else canonical CPU routing.
        let can_gpu_bucket = m >= MOE_PREFILL_MMA_MIN_BUCKET
            && dispatcher.library().table().moe_prefill_bucket_gpu.is_some()
            && n_exp <= MOE_GPU_BUCKET_MAX_EXPERTS
            && top_k <= 16
            && router_cfg.n_groups <= 1
            && matches!(
                router_cfg.gating_func,
                MoeGatingFunc::Softmax | MoeGatingFunc::Sigmoid
            )
            && self
                .prefill_scratch
                .as_ref()
                .is_some_and(|ps| m <= ps.batch_cap && n_exp <= ps.max_experts && top_k <= ps.max_top_k);

        let mut expert_offsets = vec![0u32; n_exp + 1];
        let mut bucket_token_ids = vec![0u32; m * top_k];
        let mut bucket_weights = vec![0.0_f32; m * top_k];

        if can_gpu_bucket {
            let ps = self.prefill_scratch.as_ref().unwrap();
            let logits_bytes = unsafe {
                std::slice::from_raw_parts(all_logits.as_ptr() as *const u8, all_logits.len() * 4)
            };
            memcpy_h2d_async_moe(ctx, ps.d_router_logits.dev_ptr(), logits_bytes, stream)?;
            let bias_ptr = if has_bias {
                let b_bytes = unsafe {
                    std::slice::from_raw_parts(
                        scratch.router_bias[..n_exp].as_ptr() as *const u8,
                        n_exp * 4,
                    )
                };
                memcpy_h2d_async_moe(ctx, ps.d_router_bias.dev_ptr(), b_bytes, stream)?;
                ps.d_router_bias.dev_ptr()
            } else {
                CudaDevicePtr::null()
            };
            let use_sigmoid = u32::from(router_cfg.gating_func == MoeGatingFunc::Sigmoid);
            let norm_topk = u32::from(router_cfg.norm_topk_prob);
            unsafe {
                dispatcher
                    .moe_prefill_bucket_gpu(
                        stream,
                        ps.d_router_logits.dev_ptr(),
                        bias_ptr,
                        ps.d_topk_eids.dev_ptr(),
                        ps.d_topk_weights.dev_ptr(),
                        ps.d_expert_offsets.dev_ptr(),
                        ps.d_bucket_token_ids.dev_ptr(),
                        ps.d_bucket_weights.dev_ptr(),
                        ps.d_active_mask.dev_ptr(),
                        m as u32,
                        n_exp as u32,
                        top_k as u32,
                        use_sigmoid,
                        norm_topk,
                    )
                    .map_err(|e| format!("gpu_moe_pool moe_prefill_bucket_gpu: {e}"))?;
            }
            ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
            ctx.driver()
                .check("cuStreamSynchronize", unsafe {
                    (ctx.driver().cu_stream_synchronize)(stream.as_raw())
                })
                .map_err(|e| format!("gpu_moe_pool bucket sync: {e}"))?;
            let off_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    expert_offsets.as_mut_ptr() as *mut u8,
                    (n_exp + 1) * 4,
                )
            };
            let tok_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    bucket_token_ids.as_mut_ptr() as *mut u8,
                    (m * top_k) * 4,
                )
            };
            let wt_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    bucket_weights.as_mut_ptr() as *mut u8,
                    (m * top_k) * 4,
                )
            };
            ctx.driver()
                .check("cuMemcpyDtoH_v2", unsafe {
                    (ctx.driver().cu_memcpy_dtoh_v2)(
                        off_bytes.as_mut_ptr() as *mut c_void,
                        ps.d_expert_offsets.dev_ptr().as_raw(),
                        off_bytes.len(),
                    )
                })
                .map_err(|e| format!("gpu_moe_pool d2h offsets: {e}"))?;
            ctx.driver()
                .check("cuMemcpyDtoH_v2", unsafe {
                    (ctx.driver().cu_memcpy_dtoh_v2)(
                        tok_bytes.as_mut_ptr() as *mut c_void,
                        ps.d_bucket_token_ids.dev_ptr().as_raw(),
                        tok_bytes.len(),
                    )
                })
                .map_err(|e| format!("gpu_moe_pool d2h bucket_toks: {e}"))?;
            ctx.driver()
                .check("cuMemcpyDtoH_v2", unsafe {
                    (ctx.driver().cu_memcpy_dtoh_v2)(
                        wt_bytes.as_mut_ptr() as *mut c_void,
                        ps.d_bucket_weights.dev_ptr().as_raw(),
                        wt_bytes.len(),
                    )
                })
                .map_err(|e| format!("gpu_moe_pool d2h bucket_wts: {e}"))?;
            if (router_cfg.routed_scaling_factor - 1.0).abs() > 0.0 {
                for w in &mut bucket_weights {
                    *w *= router_cfg.routed_scaling_factor;
                }
            }
        } else {
            let bias_opt = if has_bias {
                Some(&scratch.router_bias[..n_exp])
            } else {
                None
            };
            let mut per_expert: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_exp];
            for t in 0..m {
                route_moe_canonical_with_scratch_f32(
                    &all_logits[t * n_exp..(t + 1) * n_exp],
                    bias_opt,
                    router_cfg,
                    &mut scratch.router_scratch,
                    &mut scratch.routed_selected,
                );
                for &(eid, w) in &scratch.routed_selected {
                    if eid < n_exp {
                        per_expert[eid].push((t as u32, w));
                    }
                }
            }
            let mut cursor = 0usize;
            for eid in 0..n_exp {
                expert_offsets[eid] = cursor as u32;
                for &(tok, w) in &per_expert[eid] {
                    if cursor < bucket_token_ids.len() {
                        bucket_token_ids[cursor] = tok;
                        bucket_weights[cursor] = w;
                        cursor += 1;
                    }
                }
            }
            expert_offsets[n_exp] = cursor as u32;
        }

        // 3. Execute active experts in canonical ascending `expert_id` order (each expert loaded
        //    ONCE across the entire batch; uses `oflo_gemm_bf16_mma` when bucket_len >= 16!).
        let is_llama4_input_scale = router_cfg.gating_func == MoeGatingFunc::Llama4InputScale;
        let mut gather_in = Vec::new();
        let mut gather_out = Vec::new();
        for eid in 0..n_exp {
            let lo = expert_offsets[eid] as usize;
            let hi = expert_offsets[eid + 1] as usize;
            if lo >= hi {
                continue;
            }
            let bucket_len = hi - lo;
            let can_gpu_expert = self.max_entries > 0
                && self
                    .prefill_scratch
                    .as_ref()
                    .is_some_and(|ps| bucket_len <= ps.batch_cap);

            let (g_key, u_key, d_key, gpu_ready) = if can_gpu_expert {
                match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let gk = (*gate_exps, eid);
                        let uk = (*up_exps, eid);
                        let dk = (*down_exps, eid);
                        let ok = self.ensure_slice_resident(
                            gk,
                            || loader.load_packed_slice(*gate_exps, eid, ed),
                            telemetry,
                        ) && self.ensure_slice_resident(
                            uk,
                            || loader.load_packed_slice(*up_exps, eid, ed),
                            telemetry,
                        ) && self.ensure_slice_resident(
                            dk,
                            || loader.load_packed_slice(*down_exps, eid, d_emb),
                            telemetry,
                        );
                        (gk, uk, dk, ok)
                    }
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        let gid = gate_exps[eid];
                        let uid = up_exps[eid];
                        let did = down_exps[eid];
                        let gk = (gid, 0);
                        let uk = (uid, 0);
                        let dk = (did, 0);
                        let ok = self.ensure_slice_resident(
                            gk,
                            || loader.load_unfused_2d(gid),
                            telemetry,
                        ) && self.ensure_slice_resident(
                            uk,
                            || loader.load_unfused_2d(uid),
                            telemetry,
                        ) && self.ensure_slice_resident(
                            dk,
                            || loader.load_unfused_2d(did),
                            telemetry,
                        );
                        (gk, uk, dk, ok)
                    }
                }
            } else {
                ((TensorId(0), 0), (TensorId(0), 0), (TensorId(0), 0), false)
            };

            if gpu_ready {
                let shapes_ok = matches!(
                    (
                        self.entries.get(&g_key),
                        self.entries.get(&u_key),
                        self.entries.get(&d_key),
                    ),
                    (Some(gw), Some(uw), Some(dw))
                        if gw.cols as usize == d_emb
                            && gw.rows as usize == ed
                            && uw.cols as usize == d_emb
                            && uw.rows as usize == ed
                            && dw.cols as usize == ed
                            && dw.rows as usize == d_emb
                );
                if shapes_ok {
                    gather_in.resize(bucket_len * d_emb, 0.0);
                    gather_out.resize(bucket_len * d_emb, 0.0);
                    for bi in 0..bucket_len {
                        let tok = bucket_token_ids[lo + bi] as usize;
                        let w = bucket_weights[lo + bi];
                        let src = &normed_batch[tok * d_emb..(tok + 1) * d_emb];
                        let dst = &mut gather_in[bi * d_emb..(bi + 1) * d_emb];
                        if is_llama4_input_scale {
                            for i in 0..d_emb {
                                dst[i] = src[i] * w;
                            }
                        } else {
                            dst.copy_from_slice(src);
                        }
                    }

                    let ps = self.prefill_scratch.as_ref().unwrap();
                    let in_bytes = unsafe {
                        std::slice::from_raw_parts(
                            gather_in.as_ptr() as *const u8,
                            bucket_len * d_emb * 4,
                        )
                    };
                    memcpy_h2d_async_moe(ctx, ps.d_batch_in.dev_ptr(), in_bytes, stream)?;
                    let d_in_ptr = ps.d_batch_in.dev_ptr();
                    let d_g_ptr = ps.d_batch_gate.dev_ptr();
                    let d_u_ptr = ps.d_batch_up.dev_ptr();
                    let d_o_ptr = ps.d_batch_out.dev_ptr();

                    if let Some(gw) = self.entries.get_mut(&g_key) {
                        gw.hits += bucket_len as u64;
                        unsafe {
                            Self::launch_slice_linear_batch(
                                dispatcher, stream, gw, d_in_ptr, d_g_ptr, bucket_len, force_fp32,
                            )?;
                        }
                    }
                    if let Some(uw) = self.entries.get_mut(&u_key) {
                        uw.hits += bucket_len as u64;
                        unsafe {
                            Self::launch_slice_linear_batch(
                                dispatcher, stream, uw, d_in_ptr, d_u_ptr, bucket_len, force_fp32,
                            )?;
                        }
                    }
                    unsafe {
                        launch_moe_ffn_activation_gpu(
                            dispatcher,
                            stream,
                            act_kind,
                            d_g_ptr,
                            d_u_ptr,
                            d_g_ptr,
                            (bucket_len * ed) as u32,
                            *swiglu_clamp_exp,
                        )?;
                    }
                    if let Some(dw) = self.entries.get_mut(&d_key) {
                        dw.hits += bucket_len as u64;
                        unsafe {
                            Self::launch_slice_linear_batch(
                                dispatcher, stream, dw, d_g_ptr, d_o_ptr, bucket_len, force_fp32,
                            )?;
                        }
                    }
                    ctx.make_current().map_err(|e| format!("make_current: {e}"))?;
                    ctx.driver()
                        .check("cuStreamSynchronize", unsafe {
                            (ctx.driver().cu_stream_synchronize)(stream.as_raw())
                        })
                        .map_err(|e| format!("gpu_moe_pool prefill expert sync: {e}"))?;
                    ctx.driver()
                        .check("cuMemcpyDtoH_v2", unsafe {
                            (ctx.driver().cu_memcpy_dtoh_v2)(
                                gather_out.as_mut_ptr() as *mut c_void,
                                d_o_ptr.as_raw(),
                                bucket_len * d_emb * 4,
                            )
                        })
                        .map_err(|e| format!("gpu_moe_pool prefill expert d2h: {e}"))?;

                    for bi in 0..bucket_len {
                        let tok = bucket_token_ids[lo + bi] as usize;
                        let out_scale = if is_llama4_input_scale {
                            1.0
                        } else {
                            bucket_weights[lo + bi]
                        };
                        let src = &gather_out[bi * d_emb..(bi + 1) * d_emb];
                        let dst = &mut ffn_acc_batch[tok * d_emb..(tok + 1) * d_emb];
                        for i in 0..d_emb {
                            dst[i] += out_scale * src[i];
                        }
                    }
                    continue;
                }
            }

            // CPU fallback for experts not resident in VRAM (still expert-major so each expert's
            // weights stay hot in L2/L3 cache across all tokens in the bucket!).
            for bi in 0..bucket_len {
                let tok = bucket_token_ids[lo + bi] as usize;
                let w = bucket_weights[lo + bi];
                let src = &normed_batch[tok * d_emb..(tok + 1) * d_emb];
                let x_in: &[f32] = if is_llama4_input_scale {
                    for (dst, &v) in scratch.scaled_in[..d_emb].iter_mut().zip(src.iter()) {
                        *dst = v * w;
                    }
                    &scratch.scaled_in[..d_emb]
                } else {
                    src
                };
                let out_scale = if is_llama4_input_scale { 1.0 } else { w };
                let dst = &mut ffn_acc_batch[tok * d_emb..(tok + 1) * d_emb];
                match experts {
                    ExpertStorageBinding::Packed3D {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        weights.matvec_3d_slice(*gate_exps, eid, false, x_in, &mut scratch.ffn_gate[..ed])?;
                        weights.matvec_3d_slice(*up_exps, eid, false, x_in, &mut scratch.ffn_up[..ed])?;
                        for i in 0..ed {
                            scratch.ffn_gate[i] = apply_ffn_activation_f32(
                                act_kind,
                                scratch.ffn_gate[i],
                                scratch.ffn_up[i],
                                *swiglu_clamp_exp,
                            );
                        }
                        weights.matvec_3d_slice_scaled_add(*down_exps, eid, &scratch.ffn_gate[..ed], out_scale, dst)?;
                    }
                    ExpertStorageBinding::UnfusedPerExpert {
                        gate_exps,
                        up_exps,
                        down_exps,
                    } => {
                        weights.matvec_2d(gate_exps[eid], x_in, &mut scratch.ffn_gate[..ed])?;
                        weights.matvec_2d(up_exps[eid], x_in, &mut scratch.ffn_up[..ed])?;
                        for i in 0..ed {
                            scratch.ffn_gate[i] = apply_ffn_activation_f32(
                                act_kind,
                                scratch.ffn_gate[i],
                                scratch.ffn_up[i],
                                *swiglu_clamp_exp,
                            );
                        }
                        weights.matvec_2d_scaled_add(down_exps[eid], &scratch.ffn_gate[..ed], out_scale, dst)?;
                    }
                }
            }
        }

        // 4. Optional shared expert across all `m` tokens.
        if let Some(sh) = shared {
            let sdim = sh.shared_dim;
            if let Some(gi) = sh.gate_inp_sigmoid {
                weights.read_1d_f32(gi, &mut scratch.shexp_gate_inp[..d_emb])?;
            }
            for t in 0..m {
                let x = &normed_batch[t * d_emb..(t + 1) * d_emb];
                let dst = &mut ffn_acc_batch[t * d_emb..(t + 1) * d_emb];
                let sh_scale = if sh.gate_inp_sigmoid.is_some() {
                    let dot: f64 = (0..d_emb)
                        .map(|i| (scratch.shexp_gate_inp[i] as f64) * (x[i] as f64))
                        .sum();
                    sigmoid_f32(dot as f32)
                } else {
                    1.0
                };
                weights.matvec_2d(sh.gate, x, &mut scratch.ffn_gate[..sdim])?;
                weights.matvec_2d(sh.up, x, &mut scratch.ffn_up[..sdim])?;
                for i in 0..sdim {
                    scratch.ffn_gate[i] = apply_ffn_activation_f32(
                        act_kind,
                        scratch.ffn_gate[i],
                        scratch.ffn_up[i],
                        *swiglu_clamp_shexp,
                    );
                }
                weights.matvec_2d_scaled_add(sh.down, &scratch.ffn_gate[..sdim], sh_scale, dst)?;
            }
        }

        Ok(())
    }
}
