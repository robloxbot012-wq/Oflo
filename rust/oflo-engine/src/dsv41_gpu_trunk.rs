//! GPU-resident device-buffer sublayer execution engine for DeepSeek-V4.1 (`deepseek41`) and
//! compatible multi-stream / LoRA-Q / grouped-`wo_a` / MoE architectures validated by
//! [`ValidatedModelContract`].
//!
//! # Purpose (Bottleneck 1: Host Synchronization Elimination)
//! Executing one GEMV at a time via a transparent `CpuTypedWeightReader` wrapper forces a
//! full `H2D -> 1 GEMV -> cuStreamSynchronize -> D2H` round trip on every single matrix
//! multiply (~600–1,200 host stalls per decode token on 60+ layer MoE models).
//!
//! [`Dsv41GpuDeviceBuffers`] pre-allocates all intermediate activation buffers and 1D RMSNorm
//! weights once inside GDDR7 VRAM through a caller-supplied `try_reserve_vram` closure
//! (`0.0 MiB` WDDM spill), sized dynamically from [`ValidatedModelContract`] with zero
//! hardcoded model dimensions or architecture names. Each sublayer chain queues all H2D
//! copies, GEMVs, RMSNorms, and clamped SwiGLU kernels back-to-back on a single
//! [`CudaStreamHandle`] and performs at most **1** `cuStreamSynchronize` per sublayer.

use crate::arch::{logit_scale_softcap_f32, swiglu_clamp_f32};
use crate::contract::{
    DenseFfnBinding, MlaQueryBinding, NormSpec, TensorId, ValidatedFfn, ValidatedMixer,
    ValidatedModelContract,
};
use crate::gpu_moe_pool::GpuWeightSlice;
use crate::runtime_cpu_typed::CpuTypedWeightReader;
use crate::runtime_std_gpu::GpuPreloadSource;
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaDevicePtr, CudaStreamHandle, KernelDispatcher,
    OfloActivationDtype, OfloGemvDesc, OfloQuantFormat, OfloWeightLayout, PinnedHostBuffer,
};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Rounds `bytes` up to a 16-byte boundary (min 16 bytes) for `float4` SIMD kernel alignment.
#[inline]
const fn align16(bytes: usize) -> usize {
    let min_bytes = if bytes == 0 { 16 } else { bytes };
    (min_bytes + 15) & !15
}

/// Lightweight, non-owning `Copy` descriptor for a GDDR7-resident 2D weight matrix.
///
/// Decouples [`Dsv41GpuDeviceBuffers`] from runtime-private weight wrapper structs
/// (`GpuMla2dWeight`, [`GpuWeightSlice`], etc.) while preserving exact `OfloGemvDesc` metadata.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dsv41GpuMatrixRef {
    pub(crate) ptr: CudaDevicePtr,
    pub(crate) rows: u32,
    pub(crate) cols: u32,
    pub(crate) quant: OfloQuantFormat,
    pub(crate) layout: OfloWeightLayout,
    pub(crate) use_iq_gemv: bool,
}

impl Dsv41GpuMatrixRef {
    /// Creates a new non-owning GPU 2D matrix view.
    #[inline]
    pub(crate) const fn new(
        ptr: CudaDevicePtr,
        rows: u32,
        cols: u32,
        quant: OfloQuantFormat,
        layout: OfloWeightLayout,
        use_iq_gemv: bool,
    ) -> Self {
        Self {
            ptr,
            rows,
            cols,
            quant,
            layout,
            use_iq_gemv,
        }
    }
}

impl From<&GpuWeightSlice> for Dsv41GpuMatrixRef {
    #[inline]
    fn from(slice: &GpuWeightSlice) -> Self {
        Self {
            ptr: slice.buf.dev_ptr(),
            rows: slice.rows,
            cols: slice.cols,
            quant: slice.quant,
            layout: slice.layout,
            use_iq_gemv: slice.use_iq_gemv,
        }
    }
}

/// One GDDR7-resident routed MoE expert triple `(gate, up, down)` paired with its normalized
/// scalar router weight for batched zero-intermediate-sync GPU execution.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) struct Dsv41GpuMoeExpert {
    pub(crate) gate: Dsv41GpuMatrixRef,
    pub(crate) up: Dsv41GpuMatrixRef,
    pub(crate) down: Dsv41GpuMatrixRef,
    pub(crate) router_weight: f32,
}

/// Dynamically derived buffer capacities (in FP32 elements) extracted from
/// [`ValidatedModelContract`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BufferCapacities {
    d_emb: usize,
    q_lora: usize,
    q_full: usize,
    kv_dim: usize,
    attn_ctx: usize,
    wo_a_out: usize,
    ffn_elems: usize,
    hc_flat: usize,
    hc_mixes: usize,
    router_logits: usize,
    vocab_size: usize,
    idx_q: usize,
    idx_w: usize,
}

impl BufferCapacities {
    fn from_contract(contract: &ValidatedModelContract) -> Self {
        let d_emb = contract.d_emb.max(1);
        let hc_mult = contract.dsv41_hc_mult.unwrap_or(1).max(1);
        let hc_flat = d_emb.saturating_mul(hc_mult).max(1);
        let mut hc_mixes = hc_mult
            .saturating_mul(2)
            .saturating_add(hc_mult.saturating_mul(hc_mult))
            .max(1);

        let mut q_lora = 1usize;
        let mut q_full = d_emb;
        let mut kv_dim = 1usize;
        let mut attn_ctx = d_emb;
        let mut wo_a_out = 1usize;
        let mut max_single_ffn = 1usize;
        let mut max_expert_dim = 1usize;
        let mut max_top_k = 1usize;
        let mut max_experts = 1usize;
        let mut idx_q = 1usize;
        let mut idx_w = 1usize;

        for layer in &contract.layers {
            match &layer.mixer {
                ValidatedMixer::DeepSeek41(d) => {
                    q_lora = q_lora.max(d.q_lora_rank);
                    let q_dim = d.n_head.saturating_mul(d.head_dim);
                    q_full = q_full.max(q_dim);
                    kv_dim = kv_dim.max(d.head_dim);
                    attn_ctx = attn_ctx.max(q_dim);
                    wo_a_out = wo_a_out.max(d.o_group_count.saturating_mul(d.o_lora_rank));
                    idx_q = idx_q.max(d.indexer_n_head.saturating_mul(d.indexer_head_size));
                    idx_w = idx_w.max(d.indexer_n_head);
                    for hc_id in [d.hc_attn_fn, d.hc_ffn_fn] {
                        if let Some(&rows) = contract.tensor(hc_id).dims.get(1) {
                            hc_mixes = hc_mixes.max(rows as usize);
                        }
                    }
                }
                ValidatedMixer::Mla(m) => {
                    if let MlaQueryBinding::LoRa { q_lora_rank, .. } = m.q_proj {
                        q_lora = q_lora.max(q_lora_rank);
                    }
                    let q_dim = m
                        .n_head
                        .saturating_mul(m.qk_nope_head_dim.saturating_add(m.rope_dim));
                    q_full = q_full.max(q_dim);
                    kv_dim = kv_dim.max(m.kv_lora_rank.saturating_add(m.rope_dim));
                    attn_ctx = attn_ctx.max(m.n_head.saturating_mul(m.v_head_dim));
                }
                ValidatedMixer::Gqa(g) => {
                    q_full = q_full.max(g.n_head.saturating_mul(g.key_head_dim));
                    kv_dim = kv_dim.max(g.n_kv_head.saturating_mul(g.key_head_dim));
                    attn_ctx = attn_ctx.max(g.n_head.saturating_mul(g.value_head_dim));
                }
                ValidatedMixer::DeltaNet(dn) => {
                    let ssm_qkv = dn
                        .group_count
                        .saturating_mul(2)
                        .saturating_add(dn.time_step_rank)
                        .saturating_mul(dn.state_size);
                    q_full = q_full.max(ssm_qkv);
                }
            }

            match &layer.ffn {
                ValidatedFfn::Dense { binding, .. } => {
                    let fd = match *binding {
                        DenseFfnBinding::Split { ffn_dim, .. }
                        | DenseFfnBinding::FusedGateUp { ffn_dim, .. } => ffn_dim,
                    };
                    max_single_ffn = max_single_ffn.max(fd);
                }
                ValidatedFfn::Moe {
                    n_experts,
                    expert_dim,
                    router_cfg,
                    shared,
                    ..
                } => {
                    max_experts = max_experts.max(*n_experts);
                    max_expert_dim = max_expert_dim.max(*expert_dim);
                    max_top_k = max_top_k.max(router_cfg.top_k.max(1));
                    max_single_ffn = max_single_ffn.max(*expert_dim);
                    if let Some(sh) = shared {
                        max_single_ffn = max_single_ffn.max(sh.shared_dim);
                    }
                }
            }
        }

        // Size `d_ffn_gate` and `d_ffn_up` to hold either one shared/dense FFN activation OR
        // all `max_top_k` routed experts simultaneously so batched MoE executes with 1 sync.
        let ffn_elems = max_single_ffn
            .max(max_expert_dim.saturating_mul(max_top_k))
            .max(1);

        Self {
            d_emb,
            q_lora: q_lora.max(1),
            q_full: q_full.max(1),
            kv_dim: kv_dim.max(1),
            attn_ctx: attn_ctx.max(1),
            wo_a_out: wo_a_out.max(1),
            ffn_elems,
            hc_flat,
            hc_mixes,
            router_logits: max_experts.max(1),
            vocab_size: contract.vocab_size.max(1),
            idx_q: idx_q.max(1),
            idx_w: idx_w.max(1),
        }
    }

    fn total_vram_bytes(&self) -> u64 {
        let sizes = [
            align16(self.d_emb * 4),         // d_hidden
            align16(self.d_emb * 4),         // d_normed
            align16(self.q_lora * 4),        // d_q_latent
            align16(self.q_lora * 4),        // d_q_latent_norm
            align16(self.q_full * 4),        // d_q_full
            align16(self.kv_dim * 4),        // d_kv
            align16(self.kv_dim * 4),        // d_comp_kv
            align16(self.kv_dim * 4),        // d_comp_score
            align16(self.idx_q * 4),         // d_idx_q
            align16(self.idx_w * 4),         // d_idx_w
            align16(self.attn_ctx * 4),      // d_attn_ctx
            align16(self.wo_a_out * 4),      // d_wo_a_out
            align16(self.d_emb * 4),         // d_proj_out
            align16(self.ffn_elems * 4),     // d_ffn_gate
            align16(self.ffn_elems * 4),     // d_ffn_up
            align16(self.d_emb * 4),         // d_ffn_acc
            align16(self.hc_flat * 4),       // d_hc_flat
            align16(self.hc_mixes * 4),      // d_hc_mixes
            align16(self.router_logits * 4), // d_router_logits
            align16(self.vocab_size * 4),    // d_logits
        ];
        sizes
            .iter()
            .fold(0u64, |acc, &b| acc.saturating_add(b as u64))
    }

    fn pinned_h2d_bytes(&self) -> usize {
        let hc_plus_hidden = align16(self.hc_flat * 4) + align16(self.d_emb * 4) * 2;
        hc_plus_hidden.max(align16(self.attn_ctx * 4))
    }

    fn pinned_d2h_bytes(&self) -> usize {
        let fused_qkv = align16(self.hc_mixes * 4)
            + align16(self.d_emb * 4)
            + align16(self.q_full * 4)
            + align16(self.kv_dim * 4) * 3
            + align16(self.q_lora * 4)
            + align16(self.idx_q * 4)
            + align16(self.idx_w * 4)
            + align16(self.router_logits * 4);
        fused_qkv.max(align16(self.vocab_size * 4))
    }
}

/// Pre-allocated GDDR7 VRAM activation buffers and 1D RMSNorm weight cache for zero-spill,
/// zero-intermediate-sync GPU sublayer chaining on DeepSeek-V4.1 and compatible models.
#[allow(dead_code)]
pub(crate) struct Dsv41GpuDeviceBuffers {
    ctx: Arc<CudaContext>,
    pub(crate) d_hidden: CudaDeviceBuffer,
    pub(crate) d_normed: CudaDeviceBuffer,
    pub(crate) d_q_latent: CudaDeviceBuffer,
    pub(crate) d_q_latent_norm: CudaDeviceBuffer,
    pub(crate) d_q_full: CudaDeviceBuffer,
    pub(crate) d_kv: CudaDeviceBuffer,
    pub(crate) d_comp_kv: CudaDeviceBuffer,
    pub(crate) d_comp_score: CudaDeviceBuffer,
    pub(crate) d_idx_q: CudaDeviceBuffer,
    pub(crate) d_idx_w: CudaDeviceBuffer,
    pub(crate) d_attn_ctx: CudaDeviceBuffer,
    pub(crate) d_wo_a_out: CudaDeviceBuffer,
    pub(crate) d_proj_out: CudaDeviceBuffer,
    pub(crate) d_ffn_gate: CudaDeviceBuffer,
    pub(crate) d_ffn_up: CudaDeviceBuffer,
    pub(crate) d_ffn_acc: CudaDeviceBuffer,
    pub(crate) d_hc_flat: CudaDeviceBuffer,
    pub(crate) d_hc_mixes: CudaDeviceBuffer,
    pub(crate) d_router_logits: CudaDeviceBuffer,
    pub(crate) d_logits: CudaDeviceBuffer,
    pinned_h2d: RefCell<Option<PinnedHostBuffer>>,
    pinned_d2h: RefCell<Option<PinnedHostBuffer>>,
    h2d_cursor: Cell<usize>,
    pub(crate) norm_weights_1d: HashMap<TensorId, CudaDeviceBuffer>,
    caps: BufferCapacities,
    scratch_vram_bytes: u64,
    norm_cache_vram_bytes: u64,
}

#[allow(dead_code)]
impl Dsv41GpuDeviceBuffers {
    /// Allocates all reusable GDDR7 device buffers sized dynamically from `contract`, guarding
    /// the entire allocation up front through `try_reserve_vram` (`0.0 MiB` WDDM spill).
    pub(crate) fn try_new<R>(
        ctx: Arc<CudaContext>,
        contract: &ValidatedModelContract,
        mut try_reserve_vram: R,
    ) -> Result<Self, String>
    where
        R: FnMut(u64) -> bool,
    {
        let caps = BufferCapacities::from_contract(contract);
        let scratch_vram_bytes = caps.total_vram_bytes();
        if !try_reserve_vram(scratch_vram_bytes) {
            return Err(format!(
                "Dsv41GpuDeviceBuffers: VRAM budget declined {} bytes ({:.2} MiB) for scratch buffers",
                scratch_vram_bytes,
                scratch_vram_bytes as f64 / (1024.0 * 1024.0)
            ));
        }

        let alloc = |elems: usize, label: &str| -> Result<CudaDeviceBuffer, String> {
            let bytes = align16(elems.saturating_mul(4));
            CudaDeviceBuffer::alloc(Arc::clone(&ctx), bytes)
                .map_err(|e| format!("Dsv41GpuDeviceBuffers alloc {label} ({bytes} B): {e}"))
        };

        let pinned_h2d =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), caps.pinned_h2d_bytes())
                .ok();
        let pinned_d2h =
            PinnedHostBuffer::alloc_cached_devicemap(Arc::clone(&ctx), caps.pinned_d2h_bytes())
                .ok();

        Ok(Self {
            d_hidden: alloc(caps.d_emb, "d_hidden")?,
            d_normed: alloc(caps.d_emb, "d_normed")?,
            d_q_latent: alloc(caps.q_lora, "d_q_latent")?,
            d_q_latent_norm: alloc(caps.q_lora, "d_q_latent_norm")?,
            d_q_full: alloc(caps.q_full, "d_q_full")?,
            d_kv: alloc(caps.kv_dim, "d_kv")?,
            d_comp_kv: alloc(caps.kv_dim, "d_comp_kv")?,
            d_comp_score: alloc(caps.kv_dim, "d_comp_score")?,
            d_idx_q: alloc(caps.idx_q, "d_idx_q")?,
            d_idx_w: alloc(caps.idx_w, "d_idx_w")?,
            d_attn_ctx: alloc(caps.attn_ctx, "d_attn_ctx")?,
            d_wo_a_out: alloc(caps.wo_a_out, "d_wo_a_out")?,
            d_proj_out: alloc(caps.d_emb, "d_proj_out")?,
            d_ffn_gate: alloc(caps.ffn_elems, "d_ffn_gate")?,
            d_ffn_up: alloc(caps.ffn_elems, "d_ffn_up")?,
            d_ffn_acc: alloc(caps.d_emb, "d_ffn_acc")?,
            d_hc_flat: alloc(caps.hc_flat, "d_hc_flat")?,
            d_hc_mixes: alloc(caps.hc_mixes, "d_hc_mixes")?,
            d_router_logits: alloc(caps.router_logits, "d_router_logits")?,
            d_logits: alloc(caps.vocab_size, "d_logits")?,
            pinned_h2d: RefCell::new(pinned_h2d),
            pinned_d2h: RefCell::new(pinned_d2h),
            h2d_cursor: Cell::new(0),
            norm_weights_1d: HashMap::new(),
            caps,
            scratch_vram_bytes,
            norm_cache_vram_bytes: 0,
            ctx,
        })
    }

    /// Preloads all 1D RMSNorm weight vectors (`attn_norm`, `ffn_norm`, `attn_q_a_norm`,
    /// `attn_kv_norm`, `output_norm`, etc.) for `active_layers` (or all layers if `None`) from
    /// a [`GpuPreloadSource`], checking `try_reserve_vram` before each allocation.
    ///
    /// Returns the number of newly uploaded 1D norm tensors.
    pub(crate) fn preload_1d_norm_weights<S, R>(
        &mut self,
        contract: &ValidatedModelContract,
        active_layers: Option<Range<usize>>,
        source: &S,
        mut try_reserve_vram: R,
    ) -> Result<usize, String>
    where
        S: GpuPreloadSource,
        R: FnMut(u64) -> bool,
    {
        let targets = collect_1d_norm_targets(contract, active_layers);
        let mut uploaded = 0usize;
        for (id, expected_len) in targets {
            if self.norm_weights_1d.contains_key(&id) {
                continue;
            }
            let Ok(vec_f32) = source.load_1d_f32(id) else {
                continue;
            };
            if vec_f32.len() < expected_len {
                continue;
            }
            let slice = &vec_f32[..expected_len];
            let byte_len = align16(slice.len().saturating_mul(4));
            if !try_reserve_vram(byte_len as u64) {
                break;
            }
            let buf = alloc_and_upload_f32_sync(Arc::clone(&self.ctx), slice, byte_len)?;
            self.norm_cache_vram_bytes = self.norm_cache_vram_bytes.saturating_add(byte_len as u64);
            self.norm_weights_1d.insert(id, buf);
            uploaded += 1;
        }
        Ok(uploaded)
    }

    /// Preloads all 1D RMSNorm weight vectors from a [`CpuTypedWeightReader`], checking
    /// `try_reserve_vram` before each allocation (`0.0 MiB` WDDM spill).
    pub(crate) fn preload_1d_norm_weights_from_reader<W, R>(
        &mut self,
        contract: &ValidatedModelContract,
        active_layers: Option<Range<usize>>,
        weights: &W,
        mut try_reserve_vram: R,
    ) -> Result<usize, String>
    where
        W: CpuTypedWeightReader,
        R: FnMut(u64) -> bool,
    {
        let targets = collect_1d_norm_targets(contract, active_layers);
        let max_len = targets.iter().map(|&(_, len)| len).max().unwrap_or(0);
        let mut host_tmp = vec![0.0_f32; max_len];
        let mut uploaded = 0usize;
        for (id, expected_len) in targets {
            if self.norm_weights_1d.contains_key(&id) {
                continue;
            }
            let slice = &mut host_tmp[..expected_len];
            if weights.read_1d_f32(id, slice).is_err() {
                continue;
            }
            let byte_len = align16(expected_len.saturating_mul(4));
            if !try_reserve_vram(byte_len as u64) {
                break;
            }
            let buf = alloc_and_upload_f32_sync(Arc::clone(&self.ctx), slice, byte_len)?;
            self.norm_cache_vram_bytes = self.norm_cache_vram_bytes.saturating_add(byte_len as u64);
            self.norm_weights_1d.insert(id, buf);
            uploaded += 1;
        }
        Ok(uploaded)
    }

    /// Inserts a pre-allocated 1D norm weight buffer into the cache.
    #[inline]
    pub(crate) fn insert_norm_weight_1d(&mut self, id: TensorId, buf: CudaDeviceBuffer) {
        let new_len = buf.len() as u64;
        if let Some(prev) = self.norm_weights_1d.insert(id, buf) {
            self.norm_cache_vram_bytes =
                self.norm_cache_vram_bytes.saturating_sub(prev.len() as u64);
        }
        self.norm_cache_vram_bytes = self.norm_cache_vram_bytes.saturating_add(new_len);
    }

    /// Returns a cached 1D norm weight device buffer, if preloaded.
    #[inline]
    pub(crate) fn get_norm_weight_1d(&self, id: TensorId) -> Option<&CudaDeviceBuffer> {
        self.norm_weights_1d.get(&id)
    }

    /// Returns `true` if `id` is resident in the 1D norm weight cache.
    #[inline]
    pub(crate) fn has_norm_weight_1d(&self, id: TensorId) -> bool {
        self.norm_weights_1d.contains_key(&id)
    }

    /// Total GDDR7 VRAM bytes reserved for scratch activation buffers.
    #[inline]
    pub(crate) fn scratch_vram_bytes(&self) -> u64 {
        self.scratch_vram_bytes
    }

    /// Total GDDR7 VRAM bytes reserved for cached 1D RMSNorm weights.
    #[inline]
    pub(crate) fn norm_cache_vram_bytes(&self) -> u64 {
        self.norm_cache_vram_bytes
    }

    /// Combined GDDR7 VRAM bytes held by this workspace (`scratch + norm cache`).
    #[inline]
    pub(crate) fn total_vram_bytes(&self) -> u64 {
        self.scratch_vram_bytes
            .saturating_add(self.norm_cache_vram_bytes)
    }

    /// Raw device pointer to the resident `d_normed` activation buffer (`[d_emb]` FP32).
    #[inline]
    pub(crate) fn d_normed_ptr(&self) -> CudaDevicePtr {
        self.d_normed.dev_ptr()
    }

    /// Chained zero-intermediate-sync Q+KV projection sublayer:
    ///
    /// 1. Uploads `normed` ONCE into `d_normed` (or reuses already-resident `d_normed` if `None`).
    /// 2. Launches `wq_a(d_normed -> d_q_latent)` -> `rmsnorm(d_q_latent, q_a_norm -> d_q_latent_norm)`
    ///    -> `wq_b(d_q_latent_norm -> d_q_full)` back-to-back on `stream`.
    /// 3. Launches `wkv(d_normed -> d_kv)` -> `rmsnorm(d_kv, kv_norm -> d_kv)` on `stream`.
    /// 4. Downloads `q_buf_out`, `k_buf_out`, and `q_latent_norm_out` with **1** `cuStreamSynchronize`
    ///    (collapsing 4–5 host syncs per layer down to 1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_qkv_proj_chain_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        normed: Option<&[f32]>,
        wq_a: Dsv41GpuMatrixRef,
        q_a_norm_id: TensorId,
        wq_b: Dsv41GpuMatrixRef,
        wkv: Dsv41GpuMatrixRef,
        kv_norm_id: TensorId,
        rms_eps: f32,
        q_buf_out: &mut [f32],
        k_buf_out: &mut [f32],
        q_latent_norm_out: &mut [f32],
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let (q_a_norm_ptr, kv_norm_ptr) = self.validate_qkv_inputs(
            normed,
            wq_a,
            q_a_norm_id,
            wq_b,
            wkv,
            kv_norm_id,
            q_buf_out,
            k_buf_out,
            q_latent_norm_out,
        )?;

        if let Some(n) = normed {
            self.upload_f32_async(ctx, self.d_normed.dev_ptr(), self.caps.d_emb, n, stream)?;
        }

        self.enqueue_qkv_kernels(
            dispatcher,
            stream,
            wq_a,
            q_a_norm_ptr,
            wq_b,
            wkv,
            kv_norm_ptr,
            rms_eps,
        )?;

        // Queue all 3 D2H copies on `stream` and synchronize ONCE.
        let mut downloads = [
            (self.d_q_full.dev_ptr(), self.caps.q_full, q_buf_out),
            (self.d_kv.dev_ptr(), self.caps.kv_dim, k_buf_out),
            (
                self.d_q_latent_norm.dev_ptr(),
                self.caps.q_lora,
                q_latent_norm_out,
            ),
        ];
        self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)
    }

    /// Fused pre-attention RMSNorm + Q+KV projection chain in **1** host sync:
    ///
    /// Uploads raw `hidden` ONCE -> `rmsnorm(attn_norm -> d_normed)` -> `wq_a -> q_a_norm -> wq_b`
    /// and `wkv -> kv_norm`, optionally also downloading `normed_out` (for downstream KV compressor /
    /// Lightning Indexer projections) alongside `q_buf_out`, `k_buf_out`, and `q_latent_norm_out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_attn_norm_and_qkv_proj_chain_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        hidden: &[f32],
        attn_norm_id: TensorId,
        attn_norm_spec: NormSpec,
        wq_a: Dsv41GpuMatrixRef,
        q_a_norm_id: TensorId,
        wq_b: Dsv41GpuMatrixRef,
        wkv: Dsv41GpuMatrixRef,
        kv_norm_id: TensorId,
        rms_eps: f32,
        normed_out: Option<&mut [f32]>,
        q_buf_out: &mut [f32],
        k_buf_out: &mut [f32],
        q_latent_norm_out: &mut [f32],
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        self.run_hc_and_attn_qkv_chain_gpu(
            ctx,
            dispatcher,
            stream,
            None,
            hidden,
            attn_norm_id,
            attn_norm_spec,
            wq_a,
            q_a_norm_id,
            wq_b,
            wkv,
            kv_norm_id,
            rms_eps,
            None,
            None,
            None,
            None,
            normed_out,
            q_buf_out,
            k_buf_out,
            Some(q_latent_norm_out),
            host_syncs,
        )
    }

    /// Mega-fused DeepSeek-V4.1 attention-side GPU batch in **1** single `cuStreamSynchronize`:
    ///
    /// Executes all data-independent & chained projections back-to-back on `stream`:
    /// 1. Optional `hc_attn_fn(unweighted_rmsnorm(hc_streams))` -> `hc_mixes_out`
    /// 2. `attn_norm(hidden) -> d_normed`
    /// 3. `wq_a -> rmsnorm(q_a_norm) -> d_q_latent_norm -> wq_b -> d_q_full`
    /// 4. `wkv -> rmsnorm(kv_norm) -> d_kv`
    /// 5. Optional `comp_wkv(d_normed -> d_comp_kv)` + `comp_wgate(d_normed -> d_comp_score)`
    /// 6. Optional `indexer_attn_q_b(d_q_latent_norm -> d_idx_q)` + `indexer_proj(d_normed -> d_idx_w)`
    ///
    /// Collapses up to 11 GPU kernels (previously 4 separate WDDM syncs + 4 H2D uploads) into
    /// ONE pinned-DMA round trip while preserving exact FP32 execution order and 0-ULP parity.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn run_hc_and_attn_qkv_chain_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        hc_opt: Option<(&[f32], Dsv41GpuMatrixRef, &mut [f32])>,
        hidden: &[f32],
        attn_norm_id: TensorId,
        attn_norm_spec: NormSpec,
        wq_a: Dsv41GpuMatrixRef,
        q_a_norm_id: TensorId,
        wq_b: Dsv41GpuMatrixRef,
        wkv: Dsv41GpuMatrixRef,
        kv_norm_id: TensorId,
        rms_eps: f32,
        comp_wkv_opt: Option<(Dsv41GpuMatrixRef, &mut [f32])>,
        comp_wgate_opt: Option<(Dsv41GpuMatrixRef, &mut [f32])>,
        idx_q_opt: Option<(Dsv41GpuMatrixRef, &mut [f32])>,
        idx_w_opt: Option<(Dsv41GpuMatrixRef, &mut [f32])>,
        normed_out: Option<&mut [f32]>,
        q_buf_out: &mut [f32],
        k_buf_out: &mut [f32],
        q_latent_norm_out: Option<&mut [f32]>,
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let d_in = hidden.len();
        let ql = wq_a.rows as usize;
        if d_in == 0 || d_in > self.caps.d_emb || d_in != wq_a.cols as usize {
            return Err(format!(
                "run_hc_and_attn_qkv_chain_gpu: hidden.len()={d_in} invalid (wq_a.cols={}, cap={})",
                wq_a.cols, self.caps.d_emb
            ));
        }
        if let Some((hc_streams, hc_fn, ref hc_out)) = hc_opt {
            let hc_dim = hc_streams.len();
            let n_mix = hc_fn.rows as usize;
            if hc_dim == 0 || hc_dim > self.caps.hc_flat || hc_fn.cols as usize != hc_dim {
                return Err(format!(
                    "run_hc_and_attn_qkv_chain_gpu: hc_streams.len()={hc_dim} != hc_fn.cols={}",
                    hc_fn.cols
                ));
            }
            if n_mix == 0 || n_mix > self.caps.hc_mixes || hc_out.len() != n_mix {
                return Err(format!(
                    "run_hc_and_attn_qkv_chain_gpu: hc_out.len()={} != hc_fn.rows={n_mix}",
                    hc_out.len()
                ));
            }
        }
        if let Some((cw, ref out)) = comp_wkv_opt {
            if cw.cols as usize != d_in || out.len() != cw.rows as usize || out.len() > self.caps.kv_dim {
                return Err("run_hc_and_attn_qkv_chain_gpu: invalid comp_wkv shape".to_string());
            }
        }
        if let Some((cg, ref out)) = comp_wgate_opt {
            if cg.cols as usize != d_in || out.len() != cg.rows as usize || out.len() > self.caps.kv_dim {
                return Err("run_hc_and_attn_qkv_chain_gpu: invalid comp_wgate shape".to_string());
            }
        }
        if let Some((iq, ref out)) = idx_q_opt {
            if iq.cols as usize != ql || out.len() != iq.rows as usize || out.len() > self.caps.idx_q {
                return Err("run_hc_and_attn_qkv_chain_gpu: invalid idx_q shape".to_string());
            }
        }
        if let Some((iw, ref out)) = idx_w_opt {
            if iw.cols as usize != d_in || out.len() != iw.rows as usize || out.len() > self.caps.idx_w {
                return Err("run_hc_and_attn_qkv_chain_gpu: invalid idx_w shape".to_string());
            }
        }
        if let Some(ref n_out) = normed_out {
            if n_out.len() != d_in {
                return Err(format!(
                    "run_hc_and_attn_qkv_chain_gpu: normed_out.len()={} != d_in={d_in}",
                    n_out.len()
                ));
            }
        }
        if let Some(ref ql_out) = q_latent_norm_out {
            if ql_out.len() != ql {
                return Err(format!(
                    "run_hc_and_attn_qkv_chain_gpu: q_latent_norm_out.len()={} != ql={ql}",
                    ql_out.len()
                ));
            }
        }

        let attn_norm_w = self.require_norm_weight_1d(attn_norm_id, d_in, "attn_norm")?;
        let q_a_norm_w = self.require_norm_weight_1d(q_a_norm_id, ql, "q_a_norm")?;
        let hd = wkv.rows as usize;
        if wkv.cols as usize != d_in
            || wq_b.cols as usize != ql
            || q_buf_out.len() != wq_b.rows as usize
            || k_buf_out.len() != hd
        {
            return Err("run_hc_and_attn_qkv_chain_gpu: QKV shape mismatch".to_string());
        }
        let kv_norm_w = self.require_norm_weight_1d(kv_norm_id, hd, "kv_norm")?;

        let hc_out_opt = if let Some((hc_streams, hc_fn, hc_out)) = hc_opt {
            self.upload_f32_async(
                ctx,
                self.d_hc_flat.dev_ptr(),
                self.caps.hc_flat,
                hc_streams,
                stream,
            )?;
            launch_rmsnorm_1d(
                dispatcher,
                stream,
                self.d_hc_flat.dev_ptr(),
                CudaDevicePtr::null(),
                self.d_hc_flat.dev_ptr(),
                hc_fn.cols,
                rms_eps,
                0.0,
            )?;
            launch_gemv(
                dispatcher,
                stream,
                hc_fn,
                self.d_hc_flat.dev_ptr(),
                self.d_hc_mixes.dev_ptr(),
                false,
                1.0,
            )?;
            Some(hc_out)
        } else {
            None
        };

        self.upload_f32_async(
            ctx,
            self.d_hidden.dev_ptr(),
            self.caps.d_emb,
            hidden,
            stream,
        )?;
        launch_rmsnorm_1d(
            dispatcher,
            stream,
            self.d_hidden.dev_ptr(),
            attn_norm_w.dev_ptr(),
            self.d_normed.dev_ptr(),
            wq_a.cols,
            attn_norm_spec.eps,
            attn_norm_spec.weight_offset,
        )?;
        self.enqueue_qkv_kernels(
            dispatcher,
            stream,
            wq_a,
            q_a_norm_w.dev_ptr(),
            wq_b,
            wkv,
            kv_norm_w.dev_ptr(),
            rms_eps,
        )?;

        let comp_kv_out_opt = if let Some((cw, out)) = comp_wkv_opt {
            launch_gemv(
                dispatcher,
                stream,
                cw,
                self.d_normed.dev_ptr(),
                self.d_comp_kv.dev_ptr(),
                false,
                1.0,
            )?;
            Some(out)
        } else {
            None
        };
        let comp_score_out_opt = if let Some((cg, out)) = comp_wgate_opt {
            launch_gemv(
                dispatcher,
                stream,
                cg,
                self.d_normed.dev_ptr(),
                self.d_comp_score.dev_ptr(),
                false,
                1.0,
            )?;
            Some(out)
        } else {
            None
        };
        let idx_q_out_opt = if let Some((iq, out)) = idx_q_opt {
            launch_gemv(
                dispatcher,
                stream,
                iq,
                self.d_q_latent_norm.dev_ptr(),
                self.d_idx_q.dev_ptr(),
                false,
                1.0,
            )?;
            Some(out)
        } else {
            None
        };
        let idx_w_out_opt = if let Some((iw, out)) = idx_w_opt {
            launch_gemv(
                dispatcher,
                stream,
                iw,
                self.d_normed.dev_ptr(),
                self.d_idx_w.dev_ptr(),
                false,
                1.0,
            )?;
            Some(out)
        } else {
            None
        };

        let mut downloads: Vec<(CudaDevicePtr, usize, &mut [f32])> = Vec::with_capacity(9);
        if let Some(hc_out) = hc_out_opt {
            downloads.push((self.d_hc_mixes.dev_ptr(), self.caps.hc_mixes, hc_out));
        }
        if let Some(n_out) = normed_out {
            downloads.push((self.d_normed.dev_ptr(), self.caps.d_emb, n_out));
        }
        downloads.push((self.d_q_full.dev_ptr(), self.caps.q_full, q_buf_out));
        downloads.push((self.d_kv.dev_ptr(), self.caps.kv_dim, k_buf_out));
        if let Some(ql_out) = q_latent_norm_out {
            downloads.push((
                self.d_q_latent_norm.dev_ptr(),
                self.caps.q_lora,
                ql_out,
            ));
        }
        if let Some(out) = comp_kv_out_opt {
            downloads.push((self.d_comp_kv.dev_ptr(), self.caps.kv_dim, out));
        }
        if let Some(out) = comp_score_out_opt {
            downloads.push((self.d_comp_score.dev_ptr(), self.caps.kv_dim, out));
        }
        if let Some(out) = idx_q_out_opt {
            downloads.push((self.d_idx_q.dev_ptr(), self.caps.idx_q, out));
        }
        if let Some(out) = idx_w_out_opt {
            downloads.push((self.d_idx_w.dev_ptr(), self.caps.idx_w, out));
        }
        self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_qkv_inputs(
        &self,
        normed: Option<&[f32]>,
        wq_a: Dsv41GpuMatrixRef,
        q_a_norm_id: TensorId,
        wq_b: Dsv41GpuMatrixRef,
        wkv: Dsv41GpuMatrixRef,
        kv_norm_id: TensorId,
        q_buf_out: &[f32],
        k_buf_out: &[f32],
        q_latent_norm_out: &[f32],
    ) -> Result<(CudaDevicePtr, CudaDevicePtr), String> {
        let d_in = wq_a.cols as usize;
        let ql = wq_a.rows as usize;
        let q_full = wq_b.rows as usize;
        let hd = wkv.rows as usize;

        if d_in == 0 || d_in > self.caps.d_emb {
            return Err(format!(
                "run_qkv_proj_chain_gpu: d_in={d_in} exceeds d_emb_cap={}",
                self.caps.d_emb
            ));
        }
        if wkv.cols as usize != d_in {
            return Err(format!(
                "run_qkv_proj_chain_gpu: wkv.cols={} != wq_a.cols={d_in}",
                wkv.cols
            ));
        }
        if let Some(n) = normed {
            if n.len() != d_in {
                return Err(format!(
                    "run_qkv_proj_chain_gpu: normed.len()={} != d_in={d_in}",
                    n.len()
                ));
            }
        }
        if ql == 0 || ql > self.caps.q_lora || wq_b.cols as usize != ql {
            return Err(format!(
                "run_qkv_proj_chain_gpu: invalid q_lora={ql} (wq_b.cols={}, cap={})",
                wq_b.cols, self.caps.q_lora
            ));
        }
        if q_latent_norm_out.len() != ql {
            return Err(format!(
                "run_qkv_proj_chain_gpu: q_latent_norm_out.len()={} != ql={ql}",
                q_latent_norm_out.len()
            ));
        }
        if q_full == 0 || q_full > self.caps.q_full || q_buf_out.len() != q_full {
            return Err(format!(
                "run_qkv_proj_chain_gpu: q_buf_out.len()={} != wq_b.rows={q_full} (cap={})",
                q_buf_out.len(),
                self.caps.q_full
            ));
        }
        if hd == 0 || hd > self.caps.kv_dim || k_buf_out.len() != hd {
            return Err(format!(
                "run_qkv_proj_chain_gpu: k_buf_out.len()={} != wkv.rows={hd} (cap={})",
                k_buf_out.len(),
                self.caps.kv_dim
            ));
        }

        let q_a_norm_w = self.require_norm_weight_1d(q_a_norm_id, ql, "q_a_norm")?;
        let kv_norm_w = self.require_norm_weight_1d(kv_norm_id, hd, "kv_norm")?;
        Ok((q_a_norm_w.dev_ptr(), kv_norm_w.dev_ptr()))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_qkv_kernels(
        &self,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        wq_a: Dsv41GpuMatrixRef,
        q_a_norm_ptr: CudaDevicePtr,
        wq_b: Dsv41GpuMatrixRef,
        wkv: Dsv41GpuMatrixRef,
        kv_norm_ptr: CudaDevicePtr,
        rms_eps: f32,
    ) -> Result<(), String> {
        // Branch 1: wq_a -> rmsnorm(q_a_norm) -> wq_b
        launch_gemv(
            dispatcher,
            stream,
            wq_a,
            self.d_normed.dev_ptr(),
            self.d_q_latent.dev_ptr(),
            false,
            1.0,
        )?;
        launch_rmsnorm_1d(
            dispatcher,
            stream,
            self.d_q_latent.dev_ptr(),
            q_a_norm_ptr,
            self.d_q_latent_norm.dev_ptr(),
            wq_a.rows,
            rms_eps,
            0.0,
        )?;
        launch_gemv(
            dispatcher,
            stream,
            wq_b,
            self.d_q_latent_norm.dev_ptr(),
            self.d_q_full.dev_ptr(),
            false,
            1.0,
        )?;

        // Branch 2: wkv -> rmsnorm(kv_norm) (in-place safe in `oflo_rmsnorm_f32`)
        launch_gemv(
            dispatcher,
            stream,
            wkv,
            self.d_normed.dev_ptr(),
            self.d_kv.dev_ptr(),
            false,
            1.0,
        )?;
        launch_rmsnorm_1d(
            dispatcher,
            stream,
            self.d_kv.dev_ptr(),
            kv_norm_ptr,
            self.d_kv.dev_ptr(),
            wkv.rows,
            rms_eps,
            0.0,
        )
    }

    /// Chained zero-intermediate-sync grouped `wo_a` -> `wo_b` attention output projection:
    ///
    /// 1. Uploads `attn_ctx` ONCE into `d_attn_ctx`.
    /// 2. Launches all `wo_a_slices.len()` grouped `wo_a` GEMVs reading contiguous chunks of
    ///    `d_attn_ctx` and writing contiguous chunks of `d_wo_a_out`.
    /// 3. Immediately launches `wo_b(d_wo_a_out -> d_proj_out)` on the same stream.
    /// 4. Downloads `proj_out` with **1** `cuStreamSynchronize` (cutting `og + 1` syncs/layer
    ///    down to 1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_grouped_wo_chain_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        attn_ctx: &[f32],
        wo_a_slices: &[Dsv41GpuMatrixRef],
        wo_b: Dsv41GpuMatrixRef,
        proj_out: &mut [f32],
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        if wo_a_slices.is_empty() {
            return Err("run_grouped_wo_chain_gpu: wo_a_slices is empty".to_string());
        }
        let og = wo_a_slices.len();
        let g_in = wo_a_slices[0].cols as usize;
        let ol = wo_a_slices[0].rows as usize;
        if g_in == 0 || ol == 0 {
            return Err(format!(
                "run_grouped_wo_chain_gpu: degenerate wo_a slice shape ({ol}x{g_in})"
            ));
        }
        for (g, slice) in wo_a_slices.iter().enumerate() {
            if slice.cols as usize != g_in || slice.rows as usize != ol {
                return Err(format!(
                    "run_grouped_wo_chain_gpu: wo_a slice[{g}] shape ({}x{}) != ({ol}x{g_in})",
                    slice.rows, slice.cols
                ));
            }
        }
        let total_ctx = og.saturating_mul(g_in);
        let total_wo_a = og.saturating_mul(ol);
        let d_out = wo_b.rows as usize;

        if attn_ctx.len() != total_ctx || total_ctx > self.caps.attn_ctx {
            return Err(format!(
                "run_grouped_wo_chain_gpu: attn_ctx.len()={} != og*g_in={total_ctx} (cap={})",
                attn_ctx.len(),
                self.caps.attn_ctx
            ));
        }
        if wo_b.cols as usize != total_wo_a || total_wo_a > self.caps.wo_a_out {
            return Err(format!(
                "run_grouped_wo_chain_gpu: wo_b.cols={} != og*ol={total_wo_a} (cap={})",
                wo_b.cols, self.caps.wo_a_out
            ));
        }
        if d_out == 0 || d_out > self.caps.d_emb || proj_out.len() != d_out {
            return Err(format!(
                "run_grouped_wo_chain_gpu: proj_out.len()={} != wo_b.rows={d_out} (cap={})",
                proj_out.len(),
                self.caps.d_emb
            ));
        }

        self.upload_f32_async(
            ctx,
            self.d_attn_ctx.dev_ptr(),
            self.caps.attn_ctx,
            attn_ctx,
            stream,
        )?;

        for (g, &wo_a_g) in wo_a_slices.iter().enumerate() {
            let x_ptr = self
                .d_attn_ctx
                .dev_ptr()
                .offset((g.saturating_mul(g_in).saturating_mul(4)) as u64);
            let y_ptr = self
                .d_wo_a_out
                .dev_ptr()
                .offset((g.saturating_mul(ol).saturating_mul(4)) as u64);
            launch_gemv(dispatcher, stream, wo_a_g, x_ptr, y_ptr, false, 1.0)?;
        }

        launch_gemv(
            dispatcher,
            stream,
            wo_b,
            self.d_wo_a_out.dev_ptr(),
            self.d_proj_out.dev_ptr(),
            false,
            1.0,
        )?;

        let mut downloads = [(self.d_proj_out.dev_ptr(), self.caps.d_emb, proj_out)];
        self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)
    }

    /// Chained zero-intermediate-sync shared expert (or split dense FFN) sublayer:
    ///
    /// 1. Uploads `normed` ONCE into `d_normed` (or reuses already-resident `d_normed` if `None`).
    /// 2. Launches `gate` and `up` GEMVs back-to-back on `stream`.
    /// 3. Applies clamped SwiGLU (`oflo_swiglu_clamp_f32` on GPU, or single-sync CPU fallback if
    ///    the kernel is unavailable).
    /// 4. Launches `down` into `d_ffn_acc` with `accumulate = accumulate_in_device` and `scale`.
    /// 5. If `download_out` is `Some(dst)`, downloads `d_ffn_acc` with **1** `cuStreamSynchronize`;
    ///    if `None`, leaves the result hot in `d_ffn_acc` with **0** syncs so callers can
    ///    immediately chain [`Self::run_cached_moe_experts_batched_gpu`] on the same stream.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_shared_expert_chain_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        normed: Option<&[f32]>,
        gate: Dsv41GpuMatrixRef,
        up: Dsv41GpuMatrixRef,
        down: Dsv41GpuMatrixRef,
        swiglu_clamp: f32,
        scale: f32,
        accumulate_in_device: bool,
        download_out: Option<&mut [f32]>,
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let d_in = gate.cols as usize;
        let sdim = gate.rows as usize;
        let d_out = down.rows as usize;

        if d_in == 0 || d_in > self.caps.d_emb || up.cols as usize != d_in {
            return Err(format!(
                "run_shared_expert_chain_gpu: invalid input dim gate.cols={d_in}, up.cols={}, cap={}",
                up.cols, self.caps.d_emb
            ));
        }
        if sdim == 0
            || sdim > self.caps.ffn_elems
            || up.rows as usize != sdim
            || down.cols as usize != sdim
        {
            return Err(format!(
                "run_shared_expert_chain_gpu: invalid hidden dim gate.rows={sdim}, up.rows={}, down.cols={}, cap={}",
                up.rows, down.cols, self.caps.ffn_elems
            ));
        }
        if d_out == 0 || d_out > self.caps.d_emb {
            return Err(format!(
                "run_shared_expert_chain_gpu: down.rows={d_out} exceeds d_emb_cap={}",
                self.caps.d_emb
            ));
        }
        if let Some(n) = normed {
            if n.len() != d_in {
                return Err(format!(
                    "run_shared_expert_chain_gpu: normed.len()={} != d_in={d_in}",
                    n.len()
                ));
            }
        }
        if let Some(ref out) = download_out {
            if out.len() != d_out {
                return Err(format!(
                    "run_shared_expert_chain_gpu: download_out.len()={} != down.rows={d_out}",
                    out.len()
                ));
            }
        }

        if let Some(n) = normed {
            self.upload_f32_async(ctx, self.d_normed.dev_ptr(), self.caps.d_emb, n, stream)?;
        }

        launch_gemv(
            dispatcher,
            stream,
            gate,
            self.d_normed.dev_ptr(),
            self.d_ffn_gate.dev_ptr(),
            false,
            1.0,
        )?;
        launch_gemv(
            dispatcher,
            stream,
            up,
            self.d_normed.dev_ptr(),
            self.d_ffn_up.dev_ptr(),
            false,
            1.0,
        )?;

        launch_swiglu_clamp_or_fallback(
            ctx,
            dispatcher,
            stream,
            self.d_ffn_gate.dev_ptr(),
            self.d_ffn_up.dev_ptr(),
            self.d_ffn_gate.dev_ptr(),
            gate.rows,
            swiglu_clamp,
            host_syncs,
        )?;

        launch_gemv(
            dispatcher,
            stream,
            down,
            self.d_ffn_gate.dev_ptr(),
            self.d_ffn_acc.dev_ptr(),
            accumulate_in_device,
            scale,
        )?;

        if let Some(out) = download_out {
            let mut downloads = [(self.d_ffn_acc.dev_ptr(), self.caps.d_emb, out)];
            self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)?;
        }
        Ok(())
    }

    /// Batched zero-intermediate-sync execution of all GDDR7-resident routed MoE experts:
    ///
    /// 1. Uploads `normed` ONCE into `d_normed` (or reuses already-resident `d_normed` if `None`).
    /// 2. Launches ALL `experts` `gate` and `up` GEMVs back-to-back into contiguous slots of
    ///    `d_ffn_gate` and `d_ffn_up` (keeping `d_normed` hot in L2 cache).
    /// 3. Applies **1** batched clamped SwiGLU launch across all `batch * expert_dim` elements
    ///    (or single-sync CPU fallback if `oflo_swiglu_clamp_f32` is absent).
    /// 4. Launches ALL `down` GEMVs sequentially on `stream`, accumulating into `d_ffn_acc` with
    ///    `scale = expert.router_weight` (preserving exact deterministic FP32 accumulation order).
    /// 5. Downloads ONE combined `ffn_acc_out` vector with **1** `cuStreamSynchronize`
    ///    (collapsing up to `3 * top_k` syncs/layer down to 1–2 syncs/layer).
    ///
    /// Note: applies `router_weight` as post-`down` output scaling (standard Softmax / Sigmoid /
    /// SqrtSoftplus routing, not Llama-4 input scaling). Automatically chunks if
    /// `experts.len() * expert_dim > ffn_buf_cap`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_cached_moe_experts_batched_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        normed: Option<&[f32]>,
        experts: &[Dsv41GpuMoeExpert],
        swiglu_clamp: f32,
        accumulate_into_d_ffn_acc: bool,
        ffn_acc_out: &mut [f32],
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let d_emb = ffn_acc_out.len();
        if d_emb == 0 || d_emb > self.caps.d_emb {
            return Err(format!(
                "run_cached_moe_experts_batched_gpu: ffn_acc_out.len()={d_emb} exceeds d_emb_cap={}",
                self.caps.d_emb
            ));
        }
        if experts.is_empty() {
            if accumulate_into_d_ffn_acc {
                let mut downloads = [(self.d_ffn_acc.dev_ptr(), self.caps.d_emb, ffn_acc_out)];
                return self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs);
            }
            ffn_acc_out.fill(0.0);
            return Ok(());
        }

        if let Some(n) = normed {
            if n.len() != d_emb {
                return Err(format!(
                    "run_cached_moe_experts_batched_gpu: normed.len()={} != d_emb={d_emb}",
                    n.len()
                ));
            }
        }

        let ed = experts[0].gate.rows as usize;
        if ed == 0 || ed > self.caps.ffn_elems {
            return Err(format!(
                "run_cached_moe_experts_batched_gpu: expert_dim={ed} exceeds ffn_buf_cap={}",
                self.caps.ffn_elems
            ));
        }
        for (idx, exp) in experts.iter().enumerate() {
            if exp.gate.cols as usize != d_emb
                || exp.gate.rows as usize != ed
                || exp.up.cols as usize != d_emb
                || exp.up.rows as usize != ed
                || exp.down.cols as usize != ed
                || exp.down.rows as usize != d_emb
            {
                return Err(format!(
                    "run_cached_moe_experts_batched_gpu: expert[{idx}] shape mismatch \
                     (gate={}x{}, up={}x{}, down={}x{}, expected d_emb={d_emb}, ed={ed})",
                    exp.gate.rows,
                    exp.gate.cols,
                    exp.up.rows,
                    exp.up.cols,
                    exp.down.rows,
                    exp.down.cols
                ));
            }
        }

        if let Some(n) = normed {
            h2d_f32_async(ctx, self.d_normed.dev_ptr(), self.caps.d_emb, n, stream)?;
        }

        let max_slots = batch_slot_count(self.caps.ffn_elems, ed);
        let mut has_accumulated = accumulate_into_d_ffn_acc;

        for chunk in experts.chunks(max_slots) {
            // Phase 1: Launch all gate + up GEMVs back-to-back on `stream`.
            for (slot, exp) in chunk.iter().enumerate() {
                let byte_off = (slot.saturating_mul(ed).saturating_mul(4)) as u64;
                let gate_out = self.d_ffn_gate.dev_ptr().offset(byte_off);
                let up_out = self.d_ffn_up.dev_ptr().offset(byte_off);
                launch_gemv(
                    dispatcher,
                    stream,
                    exp.gate,
                    self.d_normed.dev_ptr(),
                    gate_out,
                    false,
                    1.0,
                )?;
                launch_gemv(
                    dispatcher,
                    stream,
                    exp.up,
                    self.d_normed.dev_ptr(),
                    up_out,
                    false,
                    1.0,
                )?;
            }

            // Phase 2: One batched clamped SwiGLU across all `chunk.len() * ed` elements.
            let total_elems = chunk.len().saturating_mul(ed);
            let total_elems_u32 = u32::try_from(total_elems).map_err(|_| {
                format!(
                    "run_cached_moe_experts_batched_gpu: total_elems={total_elems} overflows u32"
                )
            })?;
            launch_swiglu_clamp_or_fallback(
                ctx,
                dispatcher,
                stream,
                self.d_ffn_gate.dev_ptr(),
                self.d_ffn_up.dev_ptr(),
                self.d_ffn_gate.dev_ptr(),
                total_elems_u32,
                swiglu_clamp,
                host_syncs,
            )?;

            // Phase 3: Launch all down GEMVs accumulating sequentially into `d_ffn_acc`.
            for (slot, exp) in chunk.iter().enumerate() {
                let byte_off = (slot.saturating_mul(ed).saturating_mul(4)) as u64;
                let mid_in = self.d_ffn_gate.dev_ptr().offset(byte_off);
                launch_gemv(
                    dispatcher,
                    stream,
                    exp.down,
                    mid_in,
                    self.d_ffn_acc.dev_ptr(),
                    has_accumulated,
                    exp.router_weight,
                )?;
                has_accumulated = true;
            }
        }

        let mut downloads = [(self.d_ffn_acc.dev_ptr(), self.caps.d_emb, ffn_acc_out)];
        self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)
    }

    /// Chained zero-intermediate-sync final RMSNorm + LM head (+ optional logit scale / softcap):
    ///
    /// 1. Uploads final collapsed `hidden` ONCE into `d_hidden`.
    /// 2. Launches `rmsnorm(d_hidden, output_norm -> d_normed)` on `stream`.
    /// 3. Launches `lm_head(d_normed -> d_logits)` on `stream`.
    /// 4. Applies `oflo_logit_scale_softcap_f32` in-place on GPU when needed and available (or
    ///    on CPU immediately after download).
    /// 5. Downloads `logits_out` with **1** `cuStreamSynchronize`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_final_norm_and_lm_head_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        hidden: &[f32],
        output_norm_id: TensorId,
        output_norm_spec: NormSpec,
        lm_head: Dsv41GpuMatrixRef,
        logit_scale: f32,
        final_logit_softcap: f32,
        logits_out: &mut [f32],
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let d_emb = hidden.len();
        let vocab = lm_head.rows as usize;
        if d_emb == 0 || d_emb > self.caps.d_emb || lm_head.cols as usize != d_emb {
            return Err(format!(
                "run_final_norm_and_lm_head_gpu: hidden.len()={d_emb} != lm_head.cols={} (cap={})",
                lm_head.cols, self.caps.d_emb
            ));
        }
        if vocab == 0 || vocab > self.caps.vocab_size || logits_out.len() != vocab {
            return Err(format!(
                "run_final_norm_and_lm_head_gpu: logits_out.len()={} != lm_head.rows={vocab} (cap={})",
                logits_out.len(),
                self.caps.vocab_size
            ));
        }

        let out_norm_w = self.require_norm_weight_1d(output_norm_id, d_emb, "output_norm")?;
        let eff_scale = if logit_scale != 0.0 { logit_scale } else { 1.0 };
        let needs_softcap = final_logit_softcap > 0.0;
        let gpu_has_softcap = dispatcher
            .library()
            .table()
            .logit_scale_softcap_f32
            .is_some();

        // Fold pure linear `logit_scale` into GEMV when there is no softcap; otherwise run
        // `oflo_logit_scale_softcap_f32` on GPU (or CPU fallback after download).
        let gemv_scale = if !needs_softcap { eff_scale } else { 1.0 };

        self.upload_f32_async(
            ctx,
            self.d_hidden.dev_ptr(),
            self.caps.d_emb,
            hidden,
            stream,
        )?;
        launch_rmsnorm_1d(
            dispatcher,
            stream,
            self.d_hidden.dev_ptr(),
            out_norm_w.dev_ptr(),
            self.d_normed.dev_ptr(),
            lm_head.cols,
            output_norm_spec.eps,
            output_norm_spec.weight_offset,
        )?;
        launch_gemv(
            dispatcher,
            stream,
            lm_head,
            self.d_normed.dev_ptr(),
            self.d_logits.dev_ptr(),
            false,
            gemv_scale,
        )?;

        let apply_softcap_cpu = if needs_softcap {
            if gpu_has_softcap {
                // SAFETY: `d_logits` has capacity >= `vocab` floats and stays alive through `sync_stream`.
                unsafe {
                    dispatcher.logit_scale_softcap_f32(
                        stream,
                        self.d_logits.dev_ptr(),
                        self.d_logits.dev_ptr(),
                        lm_head.rows,
                        eff_scale,
                        final_logit_softcap,
                    )
                }
                .map_err(|e| format!("run_final_norm_and_lm_head_gpu logit_scale_softcap: {e}"))?;
                false
            } else {
                true
            }
        } else {
            false
        };

        let mut downloads = [(
            self.d_logits.dev_ptr(),
            self.caps.vocab_size,
            &mut *logits_out,
        )];
        self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)?;

        if apply_softcap_cpu {
            logit_scale_softcap_f32(logits_out, logit_scale, final_logit_softcap);
        }
        Ok(())
    }

    /// Chained GPU unweighted RMSNorm + mHC mixing projection (`hc_attn_fn` / `hc_ffn_fn`):
    ///
    /// Uploads `hc_streams` ONCE -> unweighted `rmsnorm(d_hc_flat, weight=null -> d_hc_flat)` ->
    /// `hc_fn(d_hc_flat -> d_hc_mixes)` -> downloads `hc_mixes_out` in **1** host sync (avoiding
    /// CPU unweighted RMSNorm over `hc_mult * d_emb` floats and legacy stream-0 H2D stalls).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_hc_mix_proj_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        hc_streams: &[f32],
        hc_fn: Dsv41GpuMatrixRef,
        rms_eps: f32,
        hc_mixes_out: &mut [f32],
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let hc_dim = hc_streams.len();
        let n_mix = hc_fn.rows as usize;
        if hc_dim == 0 || hc_dim > self.caps.hc_flat || hc_fn.cols as usize != hc_dim {
            return Err(format!(
                "run_hc_mix_proj_gpu: hc_streams.len()={hc_dim} != hc_fn.cols={} (cap={})",
                hc_fn.cols, self.caps.hc_flat
            ));
        }
        if n_mix == 0 || n_mix > self.caps.hc_mixes || hc_mixes_out.len() != n_mix {
            return Err(format!(
                "run_hc_mix_proj_gpu: hc_mixes_out.len()={} != hc_fn.rows={n_mix} (cap={})",
                hc_mixes_out.len(),
                self.caps.hc_mixes
            ));
        }

        self.upload_f32_async(
            ctx,
            self.d_hc_flat.dev_ptr(),
            self.caps.hc_flat,
            hc_streams,
            stream,
        )?;
        // `weight = null` computes exact unweighted RMSNorm (`rms_norm_unweighted_f32`).
        launch_rmsnorm_1d(
            dispatcher,
            stream,
            self.d_hc_flat.dev_ptr(),
            CudaDevicePtr::null(),
            self.d_hc_flat.dev_ptr(),
            hc_fn.cols,
            rms_eps,
            0.0,
        )?;
        launch_gemv(
            dispatcher,
            stream,
            hc_fn,
            self.d_hc_flat.dev_ptr(),
            self.d_hc_mixes.dev_ptr(),
            false,
            1.0,
        )?;
        let mut downloads = [(self.d_hc_mixes.dev_ptr(), self.caps.hc_mixes, hc_mixes_out)];
        self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)
    }

    /// Chained GPU pre-FFN RMSNorm + MoE router projection in **1** host sync:
    ///
    /// Uploads collapsed `hidden` ONCE -> `rmsnorm(d_hidden, ffn_norm -> d_normed)` ->
    /// `router_w(d_normed -> d_router_logits)` -> downloads `router_logits_out` (and optionally
    /// `normed_out` for any CPU-fallback cold experts), leaving `d_normed` hot in GDDR7 VRAM so
    /// subsequent [`Self::run_shared_expert_chain_gpu`] and
    /// [`Self::run_cached_moe_experts_batched_gpu`] calls can pass `normed = None` with zero H2D!
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_ffn_norm_and_router_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        hidden: &[f32],
        ffn_norm_id: TensorId,
        ffn_norm_spec: NormSpec,
        router_w: Dsv41GpuMatrixRef,
        router_logits_out: &mut [f32],
        normed_out: Option<&mut [f32]>,
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        self.run_hc_and_ffn_router_gpu(
            ctx,
            dispatcher,
            stream,
            None,
            hidden,
            ffn_norm_id,
            ffn_norm_spec,
            router_w,
            ffn_norm_spec.eps,
            router_logits_out,
            normed_out,
            host_syncs,
        )
    }

    /// Mega-fused FFN-side mHC mix (`hc_ffn_fn`) + `ffn_norm` + MoE `router_w` in **1** single
    /// `cuStreamSynchronize` (eliminates 40 WDDM syncs/token on DeepSeek-V4.1 while leaving
    /// `d_normed` hot in GDDR7 VRAM for downstream GPU shared + routed MoE experts!).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn run_hc_and_ffn_router_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        hc_opt: Option<(&[f32], Dsv41GpuMatrixRef, &mut [f32])>,
        hidden: &[f32],
        ffn_norm_id: TensorId,
        ffn_norm_spec: NormSpec,
        router_w: Dsv41GpuMatrixRef,
        hc_rms_eps: f32,
        router_logits_out: &mut [f32],
        normed_out: Option<&mut [f32]>,
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let d_emb = hidden.len();
        let n_exp = router_w.rows as usize;
        if d_emb == 0 || d_emb > self.caps.d_emb || router_w.cols as usize != d_emb {
            return Err(format!(
                "run_hc_and_ffn_router_gpu: hidden.len()={d_emb} != router_w.cols={} (cap={})",
                router_w.cols, self.caps.d_emb
            ));
        }
        if n_exp == 0 || n_exp > self.caps.router_logits || router_logits_out.len() != n_exp {
            return Err(format!(
                "run_hc_and_ffn_router_gpu: router_logits_out.len()={} != router_w.rows={n_exp} (cap={})",
                router_logits_out.len(),
                self.caps.router_logits
            ));
        }
        if let Some((hc_streams, hc_fn, ref hc_out)) = hc_opt {
            let hc_dim = hc_streams.len();
            let n_mix = hc_fn.rows as usize;
            if hc_dim == 0 || hc_dim > self.caps.hc_flat || hc_fn.cols as usize != hc_dim {
                return Err("run_hc_and_ffn_router_gpu: invalid hc_streams shape".to_string());
            }
            if n_mix == 0 || n_mix > self.caps.hc_mixes || hc_out.len() != n_mix {
                return Err("run_hc_and_ffn_router_gpu: invalid hc_out shape".to_string());
            }
        }
        if let Some(ref n_out) = normed_out {
            if n_out.len() != d_emb {
                return Err(format!(
                    "run_hc_and_ffn_router_gpu: normed_out.len()={} != d_emb={d_emb}",
                    n_out.len()
                ));
            }
        }

        let ffn_norm_w = self.require_norm_weight_1d(ffn_norm_id, d_emb, "ffn_norm")?;

        let hc_out_opt = if let Some((hc_streams, hc_fn, hc_out)) = hc_opt {
            self.upload_f32_async(
                ctx,
                self.d_hc_flat.dev_ptr(),
                self.caps.hc_flat,
                hc_streams,
                stream,
            )?;
            launch_rmsnorm_1d(
                dispatcher,
                stream,
                self.d_hc_flat.dev_ptr(),
                CudaDevicePtr::null(),
                self.d_hc_flat.dev_ptr(),
                hc_fn.cols,
                hc_rms_eps,
                0.0,
            )?;
            launch_gemv(
                dispatcher,
                stream,
                hc_fn,
                self.d_hc_flat.dev_ptr(),
                self.d_hc_mixes.dev_ptr(),
                false,
                1.0,
            )?;
            Some(hc_out)
        } else {
            None
        };

        self.upload_f32_async(
            ctx,
            self.d_hidden.dev_ptr(),
            self.caps.d_emb,
            hidden,
            stream,
        )?;
        launch_rmsnorm_1d(
            dispatcher,
            stream,
            self.d_hidden.dev_ptr(),
            ffn_norm_w.dev_ptr(),
            self.d_normed.dev_ptr(),
            router_w.cols,
            ffn_norm_spec.eps,
            ffn_norm_spec.weight_offset,
        )?;
        launch_gemv(
            dispatcher,
            stream,
            router_w,
            self.d_normed.dev_ptr(),
            self.d_router_logits.dev_ptr(),
            false,
            1.0,
        )?;

        let mut downloads: Vec<(CudaDevicePtr, usize, &mut [f32])> = Vec::with_capacity(3);
        if let Some(hc_out) = hc_out_opt {
            downloads.push((self.d_hc_mixes.dev_ptr(), self.caps.hc_mixes, hc_out));
        }
        downloads.push((
            self.d_router_logits.dev_ptr(),
            self.caps.router_logits,
            router_logits_out,
        ));
        if let Some(n_out) = normed_out {
            downloads.push((self.d_normed.dev_ptr(), self.caps.d_emb, n_out));
        }
        self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)
    }

    /// Standalone GPU MoE router projection leaving `d_normed` resident in GDDR7 VRAM for
    /// immediate downstream expert execution (`normed = None`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_router_proj_gpu(
        &self,
        ctx: &CudaContext,
        dispatcher: &KernelDispatcher,
        stream: CudaStreamHandle,
        normed: Option<&[f32]>,
        router_w: Dsv41GpuMatrixRef,
        router_logits_out: &mut [f32],
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let d_emb = router_w.cols as usize;
        let n_exp = router_w.rows as usize;
        if d_emb == 0 || d_emb > self.caps.d_emb {
            return Err(format!(
                "run_router_proj_gpu: router_w.cols={d_emb} exceeds d_emb_cap={}",
                self.caps.d_emb
            ));
        }
        if let Some(n) = normed {
            if n.len() != d_emb {
                return Err(format!(
                    "run_router_proj_gpu: normed.len()={} != d_emb={d_emb}",
                    n.len()
                ));
            }
        }
        if n_exp == 0 || n_exp > self.caps.router_logits || router_logits_out.len() != n_exp {
            return Err(format!(
                "run_router_proj_gpu: router_logits_out.len()={} != router_w.rows={n_exp} (cap={})",
                router_logits_out.len(),
                self.caps.router_logits
            ));
        }

        if let Some(n) = normed {
            self.upload_f32_async(ctx, self.d_normed.dev_ptr(), self.caps.d_emb, n, stream)?;
        }
        launch_gemv(
            dispatcher,
            stream,
            router_w,
            self.d_normed.dev_ptr(),
            self.d_router_logits.dev_ptr(),
            false,
            1.0,
        )?;
        let mut downloads = [(
            self.d_router_logits.dev_ptr(),
            self.caps.router_logits,
            router_logits_out,
        )];
        self.download_and_sync_pinned(ctx, stream, &mut downloads, host_syncs)
    }

    /// True zero-bounce pinned-host async H2D upload (bump-allocated within `pinned_h2d` until
    /// the next [`Self::download_and_sync_pinned`] resets the cursor; falls back to pageable if
    /// pinned host memory is unavailable or insufficient).
    fn upload_f32_async(
        &self,
        ctx: &CudaContext,
        dst: CudaDevicePtr,
        dst_cap_elems: usize,
        src: &[f32],
        stream: CudaStreamHandle,
    ) -> Result<(), String> {
        if src.len() > dst_cap_elems {
            return Err(format!(
                "dsv41_gpu_trunk upload_f32_async: src len {} > dst cap {}",
                src.len(),
                dst_cap_elems
            ));
        }
        if src.is_empty() {
            return Ok(());
        }
        let byte_len = src.len().saturating_mul(4);
        let aligned = align16(byte_len);
        if let Ok(pinned_guard) = self.pinned_h2d.try_borrow() {
            if let Some(ref pinned) = *pinned_guard {
                let off = self.h2d_cursor.get();
                if off.saturating_add(aligned) <= pinned.len() {
                    self.h2d_cursor.set(off + aligned);
                    // SAFETY: `[off .. off + byte_len]` lies inside `pinned` and is never
                    // overwritten until `h2d_cursor` resets after `cuStreamSynchronize`.
                    let stage_ptr = unsafe { pinned.host_ptr().add(off) };
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, stage_ptr, byte_len);
                    }
                    ctx.make_current()
                        .map_err(|e| format!("make_current: {e}"))?;
                    return ctx
                        .driver()
                        .check("cuMemcpyHtoDAsync_v2", unsafe {
                            (ctx.driver().cu_memcpy_htod_async_v2)(
                                dst.as_raw(),
                                stage_ptr as *const c_void,
                                byte_len,
                                stream.as_raw(),
                            )
                        })
                        .map_err(|e| format!("dsv41_gpu_trunk pinned h2d async: {e}"));
                }
            }
        }
        h2d_f32_async(ctx, dst, dst_cap_elems, src, stream)
    }

    /// Queues all D2H copies into cached pinned host staging, executes ONE `cuStreamSynchronize`,
    /// resets the H2D bump cursor, and copies results into caller slices.
    fn download_and_sync_pinned(
        &self,
        ctx: &CudaContext,
        stream: CudaStreamHandle,
        downloads: &mut [(CudaDevicePtr, usize, &mut [f32])],
        host_syncs: Option<&AtomicU64>,
    ) -> Result<(), String> {
        let mut total_bytes = 0usize;
        for (_, cap, dst) in downloads.iter() {
            if dst.len() > *cap {
                return Err(format!(
                    "dsv41_gpu_trunk download_and_sync_pinned: dst len {} > cap {cap}",
                    dst.len()
                ));
            }
            if !dst.is_empty() {
                total_bytes = total_bytes.saturating_add(align16(dst.len().saturating_mul(4)));
            }
        }

        if total_bytes > 0 {
            if let Ok(pinned_guard) = self.pinned_d2h.try_borrow() {
                if let Some(ref pinned) = *pinned_guard {
                    if total_bytes <= pinned.len() {
                        ctx.make_current()
                            .map_err(|e| format!("make_current: {e}"))?;
                        let mut off = 0usize;
                        let mut first_err: Option<String> = None;
                        let mut any_queued = false;
                        for (src, _, dst) in downloads.iter() {
                            if dst.is_empty() {
                                continue;
                            }
                            let byte_len = dst.len().saturating_mul(4);
                            // SAFETY: Disjoint aligned slice inside `pinned` valid through `sync_stream`.
                            let stage_ptr = unsafe { pinned.host_ptr().add(off) };
                            match ctx.driver().check("cuMemcpyDtoHAsync_v2", unsafe {
                                (ctx.driver().cu_memcpy_dtoh_async_v2)(
                                    stage_ptr as *mut c_void,
                                    src.as_raw(),
                                    byte_len,
                                    stream.as_raw(),
                                )
                            }) {
                                Ok(()) => any_queued = true,
                                Err(e) => {
                                    first_err = Some(format!("dsv41_gpu_trunk pinned d2h async: {e}"));
                                    break;
                                }
                            }
                            off += align16(byte_len);
                        }
                        if any_queued || first_err.is_none() {
                            let sync_res = sync_stream(ctx, stream, host_syncs);
                            self.h2d_cursor.set(0);
                            if let Some(e) = first_err {
                                return Err(e);
                            }
                            sync_res?;
                            let mut copy_off = 0usize;
                            for (_, _, dst) in downloads.iter_mut() {
                                if dst.is_empty() {
                                    continue;
                                }
                                let byte_len = dst.len().saturating_mul(4);
                                // SAFETY: `stream` has synchronized; `stage_ptr` holds `byte_len` valid `f32` bytes.
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        pinned.host_ptr().add(copy_off),
                                        dst.as_mut_ptr() as *mut u8,
                                        byte_len,
                                    );
                                }
                                copy_off += align16(byte_len);
                            }
                            return Ok(());
                        }
                        self.h2d_cursor.set(0);
                        return Err(first_err
                            .unwrap_or_else(|| "dsv41_gpu_trunk pinned d2h failed".to_string()));
                    }
                }
            }
        }

        let res = download_and_sync(ctx, stream, downloads, host_syncs);
        self.h2d_cursor.set(0);
        res
    }

    #[inline]
    fn require_norm_weight_1d(
        &self,
        id: TensorId,
        expected_elems: usize,
        role: &str,
    ) -> Result<&CudaDeviceBuffer, String> {
        let buf = self.norm_weights_1d.get(&id).ok_or_else(|| {
            format!(
                "Dsv41GpuDeviceBuffers: 1D norm weight '{role}' (TensorId({})) not cached",
                id.0
            )
        })?;
        let need_bytes = expected_elems.saturating_mul(4);
        if buf.len() < need_bytes {
            return Err(format!(
                "Dsv41GpuDeviceBuffers: 1D norm weight '{role}' (TensorId({})) len={} B < need={} B",
                id.0,
                buf.len(),
                need_bytes
            ));
        }
        Ok(buf)
    }
}

/// Computes how many routed experts of width `expert_dim` fit simultaneously in `ffn_buf_cap`.
#[inline]
#[allow(dead_code)]
const fn batch_slot_count(ffn_buf_cap: usize, expert_dim: usize) -> usize {
    if expert_dim == 0 || ffn_buf_cap < expert_dim {
        1
    } else {
        ffn_buf_cap / expert_dim
    }
}

/// Collects unique `(TensorId, expected_f32_len)` pairs for all 1D RMSNorm tensors in
/// `active_layers` (or all layers when `None`) plus `contract.output_norm`.
fn collect_1d_norm_targets(
    contract: &ValidatedModelContract,
    active_layers: Option<Range<usize>>,
) -> Vec<(TensorId, usize)> {
    let range = active_layers.unwrap_or(0..contract.n_layer);
    let mut seen = HashSet::new();
    let mut targets = Vec::new();
    let mut push = |id: TensorId, len: usize| {
        if len > 0 && seen.insert(id) {
            targets.push((id, len));
        }
    };

    push(contract.output_norm, contract.d_emb);
    for il in range {
        if il >= contract.layers.len() {
            break;
        }
        let layer = &contract.layers[il];
        push(layer.attn_norm, contract.d_emb);
        push(layer.ffn_norm, contract.d_emb);
        match &layer.mixer {
            ValidatedMixer::DeepSeek41(d) => {
                push(d.attn_q_a_norm, d.q_lora_rank);
                push(d.attn_kv_norm, d.head_dim);
                if let Some(id) = d.comp_norm {
                    push(id, d.head_dim);
                }
                if let Some(id) = d.indexer_k_norm {
                    push(id, d.indexer_head_size);
                }
            }
            ValidatedMixer::Mla(m) => {
                push(m.kv_a_norm, m.kv_lora_rank);
                if let MlaQueryBinding::LoRa {
                    q_a_norm,
                    q_lora_rank,
                    ..
                } = m.q_proj
                {
                    push(q_a_norm, q_lora_rank);
                }
            }
            ValidatedMixer::Gqa(_) | ValidatedMixer::DeltaNet(_) => {}
        }
    }
    targets
}

/// Allocates a 16-byte-aligned device buffer of `alloc_bytes` and copies `slice` into its prefix.
fn alloc_and_upload_f32_sync(
    ctx: Arc<CudaContext>,
    slice: &[f32],
    alloc_bytes: usize,
) -> Result<CudaDeviceBuffer, String> {
    let buf = CudaDeviceBuffer::alloc(ctx, alloc_bytes)
        .map_err(|e| format!("dsv41_gpu_trunk alloc 1d norm ({alloc_bytes} B): {e}"))?;
    // SAFETY: `f32` has no padding bytes and `slice.len() * 4 <= alloc_bytes`.
    let bytes = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len() * 4) };
    buf.copy_from_host_sync(bytes)
        .map_err(|e| format!("dsv41_gpu_trunk upload 1d norm: {e}"))?;
    Ok(buf)
}

#[inline]
fn h2d_f32_async(
    ctx: &CudaContext,
    dst: CudaDevicePtr,
    dst_cap_elems: usize,
    src: &[f32],
    stream: CudaStreamHandle,
) -> Result<(), String> {
    if src.len() > dst_cap_elems {
        return Err(format!(
            "dsv41_gpu_trunk h2d_f32_async: src len {} > dst cap {}",
            src.len(),
            dst_cap_elems
        ));
    }
    if src.is_empty() {
        return Ok(());
    }
    let byte_len = src.len().saturating_mul(4);
    ctx.make_current()
        .map_err(|e| format!("make_current: {e}"))?;
    // SAFETY: `dst` has capacity >= `byte_len`, `src` is valid for `byte_len` bytes, and
    // `cuMemcpyHtoDAsync_v2` completes host-side staging before returning for pageable memory.
    ctx.driver()
        .check("cuMemcpyHtoDAsync_v2", unsafe {
            (ctx.driver().cu_memcpy_htod_async_v2)(
                dst.as_raw(),
                src.as_ptr() as *const c_void,
                byte_len,
                stream.as_raw(),
            )
        })
        .map_err(|e| format!("dsv41_gpu_trunk h2d async: {e}"))
}

#[inline]
fn d2h_f32_async(
    ctx: &CudaContext,
    src: CudaDevicePtr,
    src_cap_elems: usize,
    dst: &mut [f32],
    stream: CudaStreamHandle,
) -> Result<(), String> {
    if dst.len() > src_cap_elems {
        return Err(format!(
            "dsv41_gpu_trunk d2h_f32_async: dst len {} > src cap {}",
            dst.len(),
            src_cap_elems
        ));
    }
    if dst.is_empty() {
        return Ok(());
    }
    let byte_len = dst.len().saturating_mul(4);
    ctx.make_current()
        .map_err(|e| format!("make_current: {e}"))?;
    // SAFETY: `src` has capacity >= `byte_len`, `dst` is uniquely borrowed for `byte_len` bytes,
    // and every caller synchronizes `stream` before returning or reading `dst`.
    ctx.driver()
        .check("cuMemcpyDtoHAsync_v2", unsafe {
            (ctx.driver().cu_memcpy_dtoh_async_v2)(
                dst.as_mut_ptr() as *mut c_void,
                src.as_raw(),
                byte_len,
                stream.as_raw(),
            )
        })
        .map_err(|e| format!("dsv41_gpu_trunk d2h async: {e}"))
}

/// Queues async D2H copies for `downloads` on `stream` and synchronizes ONCE.
///
/// Guarantees `stream` is synchronized before returning even if a later D2H call errors,
/// preventing any in-flight DMA write into caller memory on error paths.
fn download_and_sync(
    ctx: &CudaContext,
    stream: CudaStreamHandle,
    downloads: &mut [(CudaDevicePtr, usize, &mut [f32])],
    host_syncs: Option<&AtomicU64>,
) -> Result<(), String> {
    for (_, cap, dst) in downloads.iter() {
        if dst.len() > *cap {
            return Err(format!(
                "dsv41_gpu_trunk download_and_sync: dst len {} > cap {cap}",
                dst.len()
            ));
        }
    }
    let mut first_err: Option<String> = None;
    let mut any_queued = false;
    for (src, cap, dst) in downloads.iter_mut() {
        if dst.is_empty() {
            continue;
        }
        match d2h_f32_async(ctx, *src, *cap, dst, stream) {
            Ok(()) => any_queued = true,
            Err(e) => {
                first_err = Some(e);
                break;
            }
        }
    }
    if any_queued || first_err.is_none() {
        let sync_res = sync_stream(ctx, stream, host_syncs);
        if let Some(e) = first_err {
            return Err(e);
        }
        return sync_res;
    }
    Err(first_err.unwrap_or_else(|| "dsv41_gpu_trunk download failed".to_string()))
}

#[inline]
fn sync_stream(
    ctx: &CudaContext,
    stream: CudaStreamHandle,
    host_syncs: Option<&AtomicU64>,
) -> Result<(), String> {
    ctx.make_current()
        .map_err(|e| format!("make_current: {e}"))?;
    // SAFETY: `stream` is a valid CUDA stream handle bound to `ctx`.
    ctx.driver()
        .check("cuStreamSynchronize", unsafe {
            (ctx.driver().cu_stream_synchronize)(stream.as_raw())
        })
        .map_err(|e| format!("dsv41_gpu_trunk stream sync: {e}"))?;
    if let Some(counter) = host_syncs {
        counter.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}

#[inline]
fn launch_gemv(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    w: Dsv41GpuMatrixRef,
    x_ptr: CudaDevicePtr,
    y_ptr: CudaDevicePtr,
    accumulate: bool,
    scale: f32,
) -> Result<(), String> {
    let desc = OfloGemvDesc {
        weight_ptr: w.ptr.as_raw(),
        x_ptr: x_ptr.as_raw(),
        y_ptr: y_ptr.as_raw(),
        rows: w.rows,
        cols: w.cols,
        quant_format: w.quant as u16,
        weight_layout: w.layout as u8,
        x_dtype: OfloActivationDtype::F32 as u8,
        y_dtype: OfloActivationDtype::F32 as u8,
        accumulate: u8::from(accumulate),
        _pad: 0,
        scale,
        _pad2: 0,
    };
    // SAFETY: All device pointers and dimensions are validated by the caller before launch, and
    // `gemv_iq` is strictly guarded by `w.use_iq_gemv && KernelDispatcher::gemv_iq_supports_cols`.
    let res = unsafe {
        if w.use_iq_gemv && KernelDispatcher::gemv_iq_supports_cols(w.cols) {
            dispatcher.gemv_iq(stream, desc)
        } else {
            dispatcher.gemv(stream, desc)
        }
    };
    res.map_err(|e| format!("dsv41_gpu_trunk gemv ({}x{}): {e}", w.rows, w.cols))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn launch_rmsnorm_1d(
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    x_ptr: CudaDevicePtr,
    weight_ptr: CudaDevicePtr,
    out_ptr: CudaDevicePtr,
    dim: u32,
    eps: f32,
    weight_offset: f32,
) -> Result<(), String> {
    // SAFETY: `x_ptr`, `out_ptr`, and nullable `weight_ptr` are valid device allocations of at
    // least `dim` FP32 elements; `oflo_rmsnorm_f32` is race-free even when `x_ptr == out_ptr`.
    unsafe {
        dispatcher.rmsnorm_f32(
            stream,
            x_ptr,
            CudaDevicePtr::null(),
            weight_ptr,
            out_ptr,
            CudaDevicePtr::null(),
            1,
            dim,
            eps,
            weight_offset,
        )
    }
    .map_err(|e| format!("dsv41_gpu_trunk rmsnorm_f32 (dim={dim}): {e}"))
}

#[allow(clippy::too_many_arguments, dead_code)]
fn launch_swiglu_clamp_or_fallback(
    ctx: &CudaContext,
    dispatcher: &KernelDispatcher,
    stream: CudaStreamHandle,
    gate_ptr: CudaDevicePtr,
    up_ptr: CudaDevicePtr,
    out_ptr: CudaDevicePtr,
    total_elems: u32,
    clamp_limit: f32,
    host_syncs: Option<&AtomicU64>,
) -> Result<(), String> {
    let table = dispatcher.library().table();
    if table.swiglu_clamp_f32.is_some() {
        // SAFETY: `gate_ptr`, `up_ptr`, and `out_ptr` each hold >= `total_elems` FP32 elements;
        // `oflo_swiglu_clamp_f32` is in-place safe (`out_ptr == gate_ptr`).
        return unsafe {
            dispatcher.swiglu_clamp_f32(stream, gate_ptr, up_ptr, out_ptr, total_elems, clamp_limit)
        }
        .map_err(|e| format!("dsv41_gpu_trunk swiglu_clamp_f32 (n={total_elems}): {e}"));
    }
    if clamp_limit <= 0.0 && table.swiglu_f32.is_some() {
        // SAFETY: Same bounds invariant as above; unclamped SwiGLU matches `clamp_limit <= 0.0`.
        return unsafe { dispatcher.swiglu_f32(stream, gate_ptr, up_ptr, out_ptr, total_elems) }
            .map_err(|e| format!("dsv41_gpu_trunk swiglu_f32 (n={total_elems}): {e}"));
    }

    // Single-sync host fallback if neither GPU SwiGLU kernel is present in the fatbin.
    let n = total_elems as usize;
    let mut host_gate = vec![0.0_f32; n];
    let mut host_up = vec![0.0_f32; n];
    {
        let mut downloads = [
            (gate_ptr, n, host_gate.as_mut_slice()),
            (up_ptr, n, host_up.as_mut_slice()),
        ];
        download_and_sync(ctx, stream, &mut downloads, host_syncs)?;
    }
    for (g, &u) in host_gate.iter_mut().zip(host_up.iter()) {
        *g = swiglu_clamp_f32(*g, u, clamp_limit);
    }
    h2d_f32_async(ctx, out_ptr, n, &host_gate, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align16_and_batch_slots() {
        assert_eq!(align16(0), 16);
        assert_eq!(align16(4), 16);
        assert_eq!(align16(16), 16);
        assert_eq!(align16(20), 32);
        assert_eq!(batch_slot_count(16384, 2048), 8);
        assert_eq!(batch_slot_count(2048, 2048), 1);
        assert_eq!(batch_slot_count(1024, 2048), 1);
        assert_eq!(batch_slot_count(8192, 0), 1);
    }

    #[test]
    fn test_matrix_ref_construction() {
        let m = Dsv41GpuMatrixRef::new(
            CudaDevicePtr(0x1000),
            512,
            2048,
            OfloQuantFormat::IQ4XS,
            OfloWeightLayout::Tile128Soa,
            true,
        );
        assert_eq!(m.ptr.as_raw(), 0x1000);
        assert_eq!(m.rows, 512);
        assert_eq!(m.cols, 2048);
        assert!(m.use_iq_gemv);
        assert!(KernelDispatcher::gemv_iq_supports_cols(m.cols));
    }
}
