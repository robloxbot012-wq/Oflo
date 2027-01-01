//! Shared Blackwell GDDR7 VRAM MoE Expert Slab Pool (`GpuMoeExpertPool`).
//!
//! Extracted and generalized from `runtime_mla_gpu.rs` so BOTH [`StandardGpuRuntime`]
//! (Class 2 Regular MoE & Class 4 Oversized MoE: OLMoE, Qwen1.5/3-MoE, Mixtral, Llama 4,
//! GLM-4.5-MoE) and [`MlaGpuRuntime`] (DeepSeek-V2/V3/V4.1) share ONE zero-spill,
//! WDDM-guarded 3-tier VRAM/RAM/NVMe expert cache supporting both `Packed3D` and
//! `UnfusedPerExpert` GGUF tensor layouts.

use crate::arch::{route_moe_canonical_with_scratch_f32, sigmoid_f32, MoeGatingFunc};
use crate::contract::{
    ExpertStorageBinding, TensorId, ValidatedFfn, ValidatedLayerContract, ValidatedModelContract,
};
use crate::http_server::EngineTelemetry;
use crate::parity_tap::{emit_moe_router_tap, ParityTapSink};
use crate::runtime_cpu_typed::{
    apply_ffn_activation_f32, CpuTypedScratch, CpuTypedWeightReader,
};
use crate::runtime_std_gpu::LoadedMatrix2d;
use oflo_cpu::WeightLayout;
use oflo_cuda::{
    CudaContext, CudaDeviceBuffer, CudaStreamHandle, KernelDispatcher, OfloActivationDtype,
    OfloGemvDesc, OfloQuantFormat, OfloWeightLayout,
};
use oflo_tensor::{ExpertKey, QuantFormat};
use oflo_tier::{MoeCacheConfig, MoeExpertCache};
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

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
    )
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

        for (il, l) in contract.layers.iter().enumerate() {
            if let Some(ref range) = active_layers {
                if !range.contains(&il) {
                    continue;
                }
            }
            if let ValidatedFfn::Moe {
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

        let mut entries: HashMap<MoeSliceKey, GpuWeightSlice> = HashMap::new();
        let mut order: VecDeque<MoeSliceKey> = VecDeque::new();
        let mut free_slots: Vec<CudaDeviceBuffer> = Vec::new();
        let mut preloaded_bytes = 0u64;
        let mut free_bytes = 0u64;
        let mut sample_slice_bytes = 0usize;
        let mut budget_full = false;
        let t_warm = Instant::now();

        'warm: for eid in 0..max_experts {
            for target in &targets {
                if t_warm.elapsed().as_secs_f64() >= max_warm_sec {
                    break 'warm;
                }
                match target {
                    MoeLayerTarget::Packed3D {
                        gate,
                        up,
                        down,
                        n_experts,
                        expert_dim,
                        ..
                    } => {
                        if eid >= *n_experts {
                            continue;
                        }
                        for &(tid, exp_rows) in &[(*gate, *expert_dim), (*up, *expert_dim), (*down, d_emb)] {
                            let Ok((bytes, rows, cols, quant, layout)) =
                                loader.load_packed_slice(tid, eid, exp_rows)
                            else {
                                continue;
                            };
                            sample_slice_bytes = sample_slice_bytes.max(bytes.len());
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
                                        && oflo_l == OfloWeightLayout::Tile128Soa,
                                    hits: 1,
                                },
                            );
                            order.push_back((tid, eid));
                        }
                    }
                    MoeLayerTarget::Unfused {
                        gate,
                        up,
                        down,
                        n_experts,
                        ..
                    } => {
                        if eid >= *n_experts {
                            continue;
                        }
                        for tid in [gate[eid], up[eid], down[eid]] {
                            let Ok((bytes, rows, cols, quant, layout)) = loader.load_unfused_2d(tid) else {
                                continue;
                            };
                            sample_slice_bytes = sample_slice_bytes.max(bytes.len());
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
                                        && oflo_l == OfloWeightLayout::Tile128Soa,
                                    hits: 1,
                                },
                            );
                            order.push_back((tid, 0));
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
            vec_in_cap: max_in,
            vec_out_cap: max_out,
            hits: 0,
            misses: 0,
            bytes_uploaded: preloaded_bytes,
        }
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
                    use_iq_gemv: is_iq_lut_quant(quant) && oflo_l == OfloWeightLayout::Tile128Soa,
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

        let mut down_tmp = vec![0.0_f32; d_emb];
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
}
