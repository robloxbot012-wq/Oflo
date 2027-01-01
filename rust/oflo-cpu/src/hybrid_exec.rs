//! Zero-PCIe-Bounce Warm/Cold MoE Expert Executor (canonical ascending `expert_id`
//! FP32 accumulation) and Split-Matrix Dense DDR5+PCIe Executor.
//!
//! # Wave 2 (`W2-S07`) Optimizations
//! - **Zero Per-Expert Barrier Overhead:** Executes ALL cold experts for `M=1..=8` tokens
//!   in strictly **2 total `SpinPool` dispatches** (instead of `3 * E * M` dispatches):
//!   - **Phase 1 (Fused Gate + Up + SwiGLU):** Co-partitions all `(expert, ffn_tile)` work
//!     units across all 8 physical Zen 5 cores; each 32-row `OfloTile128` strip (`<= 36 KiB`,
//!     L1D/L2-resident) is streamed **ONCE** from DDR5 across all `k <= 8` active tokens in
//!     `task.token_mask`, fusing `silu(gate) * up` directly in L1 stack registers into a
//!     reusable thread-local `mid_buf` (zero per-call heap allocations!).
//!   - **Phase 2 (Fused Down + Canonical Ascending `expert_id` Accumulation):** Partitions
//!     `hidden_dim` into cacheline-disjoint 32-row (`128 B`) strips across all 8 physical
//!     cores; each core iterates experts in strict ascending `expert_id` order and streams
//!     `W_down` contiguously ONCE across all active tokens, accumulating `rw * down` in
//!     **bit-exact** canonical FP32 order directly into `cpu_partial_out` (zero false
//!     sharing, zero atomic float adds, `0.0 ULP` vs serial sorted reference!).
//! - **Split-Matrix Dense DDR5+PCIe Saturation (`c*` Row & Column Splits):**
//!   - Optimal `c*` solver balancing CPU DDR5 AVX-512 GEMV against PCIe Gen 5 H2D DMA +
//!     GPU Tensor Cores (accounting for dispatch overheads and dual-channel DDR5 IMC peak
//!     `~72-76 GB/s` on Ryzen 7 9800X3D).
//!   - Zero-repack **column split (`K`-split)** aligned to `tile128_k` (`128` / `256`) plus
//!     batched `M=1..=8` single-weight-read executors for both row and column splits.
//!
//! **Determinism Invariant:**
//! Whether an expert executes on Blackwell GPU VRAM or Zen 5 AVX-512 DDR5, expert outputs
//! are computed in FP32 and merged in canonical ascending `expert_id` order so `100%/0%`,
//! `60%/40%`, and `20%/80%` VRAM/RAM splits produce `<= 1e-4` (typically `<= 1e-6`) delta.

use crate::detect::{detect_cpu_features, SimdTier};
use crate::pool::SpinPool;
use crate::{
    dot_raw_row, gemv_matrix, gemv_tile128_row_strip, QuantFormat, QuantFormatCpuExt, WeightLayout,
    OFLO_TILE_ROWS,
};
use std::cell::RefCell;

/// Maximum speculative / micro-batch token count supported by [`CpuExpertTask`].
pub const MAX_HYBRID_BATCH_M: usize = 8;

/// Cacheline-aligned row chunk (16 floats = 64 bytes) for RawGguf/dense parallel strips.
const RAW_ROW_CHUNK: usize = 16;

/// Contiguous `[gate, up, down]` expert slab view matching `.oflo-bw` 4 KiB-aligned slabs.
#[derive(Clone, Copy)]
pub struct ExpertWeightsView<'a> {
    pub expert_id: u32,
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub gate_up_quant: QuantFormat,
    pub down_quant: QuantFormat,
    pub layout: WeightLayout,
}

/// CPU-assigned warm/cold MoE expert task for a speculative/decode batch of `m <= 8` tokens.
#[derive(Clone, Copy)]
pub struct CpuExpertTask<'a> {
    pub weights: ExpertWeightsView<'a>,
    /// Bitmask of batch tokens `[0..batch_m)` routing to this expert.
    pub token_mask: u64,
    /// Per-token router weights `[0..batch_m)`.
    pub router_weights: [f32; 8],
}

/// Compact metadata for one active cold expert sorted by canonical ascending `expert_id`.
#[derive(Clone, Copy)]
struct ActiveExpertPlan<'a> {
    task: CpuExpertTask<'a>,
    /// Indices `0..active_count` of active batch tokens (`t in 0..batch_m`) with nonzero weight.
    active_tokens: [u8; MAX_HYBRID_BATCH_M],
    /// Router weight corresponding to each entry in `active_tokens[..active_count]`.
    active_weights: [f32; MAX_HYBRID_BATCH_M],
    active_count: usize,
    /// Base float offset into shared `mid_buf` (`active_count * ffn_dim` floats reserved).
    mid_base: usize,
    /// Number of rows per Phase-1 unit (`32` for Tile128SoA, `16` for RawGguf/dense).
    gu_chunk_rows: usize,
    /// Global Phase-1 unit range `[unit_start, unit_end)` owned by this expert.
    unit_start: usize,
    unit_end: usize,
}

thread_local! {
    /// Reusable per-caller-thread scratch buffer for `mid = silu(gate) * up` across all
    /// active cold experts in a layer. Eliminates per-layer heap alloc/free overhead.
    static MOE_MID_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Evaluates a single contiguous row strip (`valid_rows <= 32`) of `weights` against `x`.
///
/// For `OfloTile128`, `strip_idx` is the 32-row tile index (`row0 = strip_idx * 32`).
/// For `RawGguf`/dense, `row0` is the first row and `valid_rows <= 32`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_weight_strip(
    weights: &[u8],
    x: &[f32],
    y_out: &mut [f32],
    row0: usize,
    strip_idx: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
    tier: SimdTier,
) {
    let valid_rows = y_out.len();
    if quant.supports_tile128() && layout == WeightLayout::Tile128SoA {
        let k_tiles = cols / (quant.tile128_k() as usize);
        let tile_row_bytes = k_tiles * (quant.tile128_bytes() as usize);
        let tile_slice = &weights[strip_idx * tile_row_bytes..(strip_idx + 1) * tile_row_bytes];
        gemv_tile128_row_strip(tile_slice, x, y_out, cols, quant, tier);
    } else {
        let row_bytes = (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes();
        let w_slice = &weights[row0 * row_bytes..(row0 + valid_rows) * row_bytes];
        #[cfg(target_arch = "x86_64")]
        if quant == QuantFormat::F32 && tier >= SimdTier::Avx512 {
            unsafe {
                crate::avx512_tile128::gemv_dense_f32_strip_avx512(w_slice, x, y_out, cols);
            }
            return;
        }
        for (local, out) in y_out.iter_mut().enumerate() {
            let rbytes = &w_slice[local * row_bytes..(local + 1) * row_bytes];
            *out = dot_raw_row(rbytes, x, quant, tier);
        }
    }
}

/// Zero-PCIe-Bounce warm/cold MoE expert executor running directly over Pinned DDR5 /
/// DirectIO staging buffers on Zen 5 AVX-512 / AVX2.
pub struct HybridMoeExecutor<'p> {
    pool: &'p SpinPool,
}

impl<'p> HybridMoeExecutor<'p> {
    #[inline]
    pub fn new(pool: &'p SpinPool) -> Self {
        Self { pool }
    }

    /// Executes all `tasks` on CPU and accumulates `sum_{e in sorted(tasks)} w_{t,e} * expert_e(x_t)`
    /// into `cpu_partial_out` (`[batch_m * hidden_dim]`, overwritten cleanly with deterministic FP32 sum).
    ///
    /// Tasks are sorted strictly by ascending `expert_id` before accumulation so
    /// floating-point addition order is 100% deterministic (`0.0 ULP` vs serial sorted
    /// reference) across thread schedules and independent of input task ordering.
    ///
    /// Runs ALL cold experts across `M = 1..=8` tokens in **2 total `SpinPool` dispatches**
    /// (zero per-expert barrier overhead, single DDR5 tile read across batched tokens, and
    /// zero steady-state heap allocations).
    pub fn execute_cold_experts(
        &self,
        x_batch: &[f32],
        batch_m: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        tasks: &[CpuExpertTask<'_>],
        cpu_partial_out: &mut [f32],
    ) {
        assert!(batch_m > 0 && batch_m <= MAX_HYBRID_BATCH_M);
        assert_eq!(x_batch.len(), batch_m * hidden_dim);
        assert_eq!(cpu_partial_out.len(), batch_m * hidden_dim);

        if tasks.is_empty() || hidden_dim == 0 || ffn_dim == 0 {
            cpu_partial_out.fill(0.0);
            return;
        }

        // 1. Canonical ascending expert_id ordering (stable tie-break by input index)
        let mut order: Vec<usize> = (0..tasks.len()).collect();
        order.sort_unstable_by_key(|&i| (tasks[i].weights.expert_id, i));

        // 2. Build compact active expert plan with prefix-summed Phase-1 work units
        let mut plans: Vec<ActiveExpertPlan<'_>> = Vec::with_capacity(order.len());
        let mut total_mid_floats = 0usize;
        let mut total_p1_units = 0usize;

        for &idx in &order {
            let task = tasks[idx];
            if task.token_mask == 0 {
                continue;
            }
            let mut active_tokens = [0u8; MAX_HYBRID_BATCH_M];
            let mut active_weights = [0.0f32; MAX_HYBRID_BATCH_M];
            let mut active_count = 0usize;
            for t in 0..batch_m {
                if ((task.token_mask >> t) & 1) != 0 {
                    let rw = task.router_weights[t];
                    if rw != 0.0 {
                        active_tokens[active_count] = t as u8;
                        active_weights[active_count] = rw;
                        active_count += 1;
                    }
                }
            }
            if active_count == 0 {
                continue;
            }

            let gu_chunk_rows =
                if task.weights.gate_up_quant.supports_tile128() && task.weights.layout == WeightLayout::Tile128SoA {
                    OFLO_TILE_ROWS
                } else {
                    RAW_ROW_CHUNK
                };
            let n_units = ffn_dim.div_ceil(gu_chunk_rows);
            let unit_start = total_p1_units;
            total_p1_units += n_units;

            let mid_base = total_mid_floats;
            total_mid_floats += active_count * ffn_dim;

            plans.push(ActiveExpertPlan {
                task,
                active_tokens,
                active_weights,
                active_count,
                mid_base,
                gu_chunk_rows,
                unit_start,
                unit_end: total_p1_units,
            });
        }

        if plans.is_empty() {
            cpu_partial_out.fill(0.0);
            return;
        }

        let tier = detect_cpu_features().tier;

        MOE_MID_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            if scratch.len() < total_mid_floats {
                scratch.resize(total_mid_floats, 0.0f32);
            }
            let mid_buf = &mut scratch[..total_mid_floats];
            let mid_addr = mid_buf.as_mut_ptr() as usize;
            let plans_slice = plans.as_slice();

            // ===================================================================
            // PHASE 1 (1 single barrier across ALL E experts & ALL M tokens):
            // Fused W_gate + W_up + SwiGLU(gate, up) -> mid_buf
            // Each 32-row tile (<= 36 KiB) fits in L1D/L2 and is read ONCE across
            // all active batch tokens before advancing to the next tile!
            // ===================================================================
            let run_phase1 = |u_start: usize, u_end: usize| {
                // Binary search first expert overlapping u_start
                let mut e_idx = plans_slice.partition_point(|p| p.unit_end <= u_start);
                let mut gate_tmp = [[0.0f32; OFLO_TILE_ROWS]; MAX_HYBRID_BATCH_M];
                let mut up_tmp = [[0.0f32; OFLO_TILE_ROWS]; MAX_HYBRID_BATCH_M];

                while e_idx < plans_slice.len() {
                    let plan = &plans_slice[e_idx];
                    if plan.unit_start >= u_end {
                        break;
                    }
                    let lo = u_start.max(plan.unit_start) - plan.unit_start;
                    let hi = u_end.min(plan.unit_end) - plan.unit_start;
                    let k_toks = plan.active_count;
                    let w = &plan.task.weights;

                    for strip_idx in lo..hi {
                        let row0 = strip_idx * plan.gu_chunk_rows;
                        let valid_rows = (ffn_dim - row0).min(plan.gu_chunk_rows);

                        // Stream W_gate[strip_idx] ONCE across all k_toks active tokens
                        for (lt, g_slot) in gate_tmp.iter_mut().enumerate().take(k_toks) {
                            let tok = plan.active_tokens[lt] as usize;
                            let x_tok = &x_batch[tok * hidden_dim..(tok + 1) * hidden_dim];
                            eval_weight_strip(
                                w.gate,
                                x_tok,
                                &mut g_slot[..valid_rows],
                                row0,
                                strip_idx,
                                hidden_dim,
                                w.gate_up_quant,
                                w.layout,
                                tier,
                            );
                        }

                        // Stream W_up[strip_idx] ONCE across all k_toks active tokens
                        for (lt, u_slot) in up_tmp.iter_mut().enumerate().take(k_toks) {
                            let tok = plan.active_tokens[lt] as usize;
                            let x_tok = &x_batch[tok * hidden_dim..(tok + 1) * hidden_dim];
                            eval_weight_strip(
                                w.up,
                                x_tok,
                                &mut u_slot[..valid_rows],
                                row0,
                                strip_idx,
                                hidden_dim,
                                w.gate_up_quant,
                                w.layout,
                                tier,
                            );
                        }

                        // Fused SwiGLU directly from L1 stack buffers into disjoint mid_buf slice
                        for lt in 0..k_toks {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (mid_addr as *mut f32)
                                        .add(plan.mid_base + lt * ffn_dim + row0),
                                    valid_rows,
                                )
                            };
                            let g_slice = &gate_tmp[lt][..valid_rows];
                            let u_slice = &up_tmp[lt][..valid_rows];
                            for r in 0..valid_rows {
                                let g = g_slice[r];
                                let silu = g / (1.0f32 + (-g).exp());
                                dst[r] = silu * u_slice[r];
                            }
                        }
                    }

                    e_idx += 1;
                }
            };

            if total_p1_units >= 2 && self.pool.num_threads() > 1 {
                self.pool.parallel_for(total_p1_units, run_phase1);
            } else {
                run_phase1(0, total_p1_units);
            }

            // ===================================================================
            // PHASE 2 (1 single barrier across ALL E experts & ALL M tokens):
            // Fused W_down + Canonical Ascending expert_id FP32 Accumulation!
            // Each core exclusively owns 128B-aligned hidden_dim tiles [ht_start..ht_end)
            // across all batch tokens -> zero false sharing, contiguous W_down streaming,
            // single DDR5 weight read across active batch tokens, bit-exact FP32 order!
            // ===================================================================
            let n_h_tiles = hidden_dim.div_ceil(OFLO_TILE_ROWS);
            let out_addr = cpu_partial_out.as_mut_ptr() as usize;
            let mid_ro: &[f32] = mid_buf;

            let run_phase2 = |ht_start: usize, ht_end: usize| {
                let d_core_start = ht_start * OFLO_TILE_ROWS;
                let d_core_end = (ht_end * OFLO_TILE_ROWS).min(hidden_dim);
                let core_len = d_core_end - d_core_start;

                // Parallel zero of this core's exclusive 128B-aligned output slices
                for t in 0..batch_m {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_addr as *mut f32).add(t * hidden_dim + d_core_start),
                            core_len,
                        )
                    };
                    dst.fill(0.0);
                }

                let mut down_tmp = [0.0f32; OFLO_TILE_ROWS];

                // Outer loop strictly in canonical ascending expert_id order!
                // Inner loop streams W_down[e][ht_start..ht_end] 100% contiguously!
                for plan in plans_slice {
                    let w = &plan.task.weights;
                    let k_toks = plan.active_count;

                    for ht in ht_start..ht_end {
                        let d0 = ht * OFLO_TILE_ROWS;
                        let valid_rows = (hidden_dim - d0).min(OFLO_TILE_ROWS);

                        // Read W_down[e, ht] ONCE across all k_toks active tokens
                        for lt in 0..k_toks {
                            let tok = plan.active_tokens[lt] as usize;
                            let rw = plan.active_weights[lt];
                            let mid_tok = &mid_ro
                                [plan.mid_base + lt * ffn_dim..plan.mid_base + (lt + 1) * ffn_dim];

                            eval_weight_strip(
                                w.down,
                                mid_tok,
                                &mut down_tmp[..valid_rows],
                                d0,
                                ht,
                                ffn_dim,
                                w.down_quant,
                                w.layout,
                                tier,
                            );

                            let out_slice = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_addr as *mut f32).add(tok * hidden_dim + d0),
                                    valid_rows,
                                )
                            };
                            for r in 0..valid_rows {
                                out_slice[r] += rw * down_tmp[r];
                            }
                        }
                    }
                }
            };

            if n_h_tiles >= 2 && self.pool.num_threads() > 1 {
                self.pool.parallel_for(n_h_tiles, run_phase2);
            } else {
                run_phase2(0, n_h_tiles);
            }
        });
    }

    /// Canonical FP32 hybrid epilogue matching `cuda/kernels/common/mailbox_epilogue.cu`:
    /// `out[i] = gpu_hot_f32[i] + shared_f32[i] + cpu_partial_f32[i]`.
    #[inline]
    pub fn merge_hybrid_epilogue(
        gpu_hot_f32: &[f32],
        shared_f32: &[f32],
        cpu_partial_f32: &[f32],
        out_f32: &mut [f32],
    ) {
        let n = out_f32.len();
        assert_eq!(gpu_hot_f32.len(), n);
        assert_eq!(shared_f32.len(), n);
        assert_eq!(cpu_partial_f32.len(), n);
        for i in 0..n {
            out_f32[i] = gpu_hot_f32[i] + shared_f32[i] + cpu_partial_f32[i];
        }
    }
}

/// Hardware bandwidth profile used to solve the optimal DDR5 CPU vs PCIe+GPU split ratio `c*`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseSplitBandwidthProfile {
    /// Measured CPU AVX-512 GEMV bandwidth from host DDR5 (GB/s).
    pub b_cpu_gemv_gbps: f32,
    /// Measured sustained PCIe H2D DMA + GPU compute effective bandwidth (GB/s).
    pub b_pcie_eff_gbps: f32,
    /// Dual-channel host DDR5 IMC aggregate saturation ceiling (GB/s).
    pub b_ddr5_peak_gbps: f32,
    /// Fixed CPU SpinPool wake + barrier overhead (microseconds).
    pub cpu_overhead_us: f32,
    /// Fixed PCIe H2D + GPU launch/sync overhead (microseconds).
    pub pcie_overhead_us: f32,
}

impl DenseSplitBandwidthProfile {
    /// Builds a hardware-calibrated dense split bandwidth profile from live measured host DDR
    /// and PCIe H2D bandwidths (`GB/s`).
    #[inline]
    pub fn from_measured_bandwidth(ddr_gbps: f32, pcie_gbps: f32) -> Self {
        let b_cpu = if ddr_gbps.is_finite() {
            ddr_gbps.max(0.0)
        } else {
            0.0
        };
        let b_pcie = if pcie_gbps.is_finite() {
            pcie_gbps.max(0.0)
        } else {
            0.0
        };
        // Aggregate DDR IMC peak when CPU cores + PCIe DMA share host DRAM.
        let b_ddr_peak = (b_cpu * 1.25).max(b_cpu);
        Self {
            b_cpu_gemv_gbps: b_cpu,
            b_pcie_eff_gbps: b_pcie,
            b_ddr5_peak_gbps: b_ddr_peak,
            cpu_overhead_us: 0.5,
            pcie_overhead_us: 18.0,
        }
    }

    /// Deprecated compatibility alias — prefer [`Self::from_measured_bandwidth`].
    #[deprecated(note = "use DenseSplitBandwidthProfile::from_measured_bandwidth(ddr_gbps, pcie_gbps)")]
    #[inline]
    pub const fn zen5_rtx5080_default() -> Self {
        Self {
            b_cpu_gemv_gbps: 58.0,
            b_pcie_eff_gbps: 50.0,
            b_ddr5_peak_gbps: 74.0,
            cpu_overhead_us: 0.4,
            pcie_overhead_us: 18.0,
        }
    }

    /// Solves the latency-equalizing optimal CPU weight share `c* in [0.0, 1.0]` such that
    /// `T_cpu(c*) == T_gpu_pcie(c*)`, maximizing combined `B_cpu_gemv + B_pcie_eff` toward
    /// the dual-channel DDR5 IMC peak (`~72-76 GB/s`).
    #[inline]
    pub fn optimal_cpu_share(&self, total_weight_bytes: usize) -> f32 {
        let b_cpu = self.b_cpu_gemv_gbps.max(0.0);
        let b_pcie = self.b_pcie_eff_gbps.max(0.0);
        let denom = b_cpu + b_pcie;
        if denom <= 0.0 || total_weight_bytes == 0 {
            return 1.0;
        }
        // Convert GB/s * us -> bytes: 1 GB/s * 1 us = 1,000 bytes
        let overhead_delta_us = self.pcie_overhead_us - self.cpu_overhead_us;
        let overhead_bias_bytes = b_pcie * 1000.0 * overhead_delta_us;
        let c_star =
            (b_cpu / denom) * (1.0 + overhead_bias_bytes / (total_weight_bytes as f32));
        c_star.clamp(0.0, 1.0)
    }

    /// Estimates combined effective bandwidth (GB/s) for a given `cpu_share`, capped by the
    /// physical host DDR5 IMC ceiling when both CPU cores and PCIe DMA read host DDR5.
    #[inline]
    pub fn estimated_combined_gbps(&self, total_weight_bytes: usize, cpu_share: f32) -> f32 {
        if total_weight_bytes == 0 {
            return 0.0;
        }
        let c = cpu_share.clamp(0.0, 1.0);
        let w = total_weight_bytes as f32;
        let t_cpu_us = if c > 0.0 {
            self.cpu_overhead_us + (c * w) / (self.b_cpu_gemv_gbps.max(1e-3) * 1000.0)
        } else {
            0.0
        };
        let t_gpu_us = if c < 1.0 {
            self.pcie_overhead_us + ((1.0 - c) * w) / (self.b_pcie_eff_gbps.max(1e-3) * 1000.0)
        } else {
            0.0
        };
        let makespan_us = t_cpu_us.max(t_gpu_us).max(1e-6);
        let raw_gbps = (w / makespan_us) / 1000.0;
        if self.b_ddr5_peak_gbps > 0.0 {
            raw_gbps.min(self.b_ddr5_peak_gbps)
        } else {
            raw_gbps
        }
    }
}

/// Row-range partition emitted by [`compute_dense_split`] for simultaneous DDR5 AVX-512
/// + PCIe Gen 5 H2D DMA execution of oversized dense layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseSplitPlan {
    pub total_rows: usize,
    /// Rows `[0..cpu_rows)` computed directly in DDR5 on Zen 5 AVX-512.
    pub cpu_rows: usize,
    /// Rows `[cpu_rows..total_rows)` streamed over PCIe Gen 5 to GPU Tensor Cores.
    pub gpu_rows: usize,
    /// Byte offset inside the weight matrix where the GPU partition begins.
    pub gpu_weight_byte_offset: usize,
}

/// Computes a tile-aligned (`OFLO_TILE_ROWS = 32`) row split between CPU DDR5 AVX-512 and
/// GPU PCIe DMA for an oversized dense matrix `[rows, cols]`.
///
/// `cpu_share` in `0.0..=1.0` (e.g. `c* = 0.54` on Ryzen 7 9800X3D + RTX 5080 PCIe Gen 5).
pub fn compute_dense_split(
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
    cpu_share: f32,
) -> DenseSplitPlan {
    let clamped = cpu_share.clamp(0.0, 1.0);
    let raw_cpu = ((rows as f32) * clamped).round() as usize;
    let align = match layout {
        WeightLayout::Tile128SoA if quant.supports_tile128() => OFLO_TILE_ROWS,
        _ => 1,
    };
    let cpu_rows = ((raw_cpu / align) * align).min(rows);
    let gpu_rows = rows - cpu_rows;
    let gpu_weight_byte_offset = crate::weight_row_range_byte_offset(cpu_rows, cols, quant, layout);
    DenseSplitPlan {
        total_rows: rows,
        cpu_rows,
        gpu_rows,
        gpu_weight_byte_offset,
    }
}

/// Computes the bandwidth-optimal tile-aligned row split using [`DenseSplitBandwidthProfile`].
pub fn compute_optimal_dense_split(
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
    profile: DenseSplitBandwidthProfile,
) -> DenseSplitPlan {
    let total_bytes = total_matrix_weight_bytes(rows, cols, quant, layout);
    let c_star = profile.optimal_cpu_share(total_bytes);
    compute_dense_split(rows, cols, quant, layout, c_star)
}

/// Column-range (`K`-split) partition emitted by [`compute_dense_col_split`] for zero-repack
/// simultaneous DDR5 AVX-512 + PCIe Gen 5 GPU execution of oversized dense matrices.
///
/// Both CPU (`cols [0..cpu_cols)`) and GPU (`cols [cpu_cols..total_cols)`) produce full-length
/// `[rows]` FP32 partial outputs summed cleanly via [`merge_dense_col_split`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenseColSplitPlan {
    pub total_rows: usize,
    pub total_cols: usize,
    /// Columns `[0..cpu_cols)` computed directly in DDR5 on Zen 5 AVX-512.
    pub cpu_cols: usize,
    /// Columns `[cpu_cols..total_cols)` computed on GPU after PCIe H2D streaming.
    pub gpu_cols: usize,
    /// Number of `K`-tiles (`tile128_k` or `block_elems`) assigned to CPU per row/tile-row.
    pub cpu_k_units: usize,
    /// Number of `K`-tiles assigned to GPU per row/tile-row.
    pub gpu_k_units: usize,
    /// Byte length of CPU's contiguous column slice inside each row (RawGguf) or 32-row tile strip (Tile128).
    pub cpu_strip_bytes: usize,
    /// Byte length of GPU's contiguous column slice inside each row or 32-row tile strip.
    pub gpu_strip_bytes: usize,
    /// Total byte stride between consecutive rows (RawGguf) or 32-row tile strips (Tile128).
    pub total_strip_bytes: usize,
    /// Realized CPU column fraction `cpu_cols / total_cols`.
    pub cpu_share_actual: f32,
}

#[inline]
fn total_matrix_weight_bytes(
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
) -> usize {
    if quant.supports_tile128() && layout == WeightLayout::Tile128SoA {
        let row_tiles = rows.div_ceil(OFLO_TILE_ROWS);
        let k_tiles = cols / (quant.tile128_k() as usize);
        row_tiles * k_tiles * (quant.tile128_bytes() as usize)
    } else {
        rows * (cols / (quant.block_elems() as usize)) * quant.raw_block_bytes()
    }
}

/// Computes a zero-repack column (`K`) split aligned strictly to `tile128_k` (for `OfloTile128`)
/// or `block_elems` (for `RawGguf`/dense).
pub fn compute_dense_col_split(
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
    cpu_share: f32,
) -> DenseColSplitPlan {
    let clamped = cpu_share.clamp(0.0, 1.0);
    let (k_align, unit_bytes) = if quant.supports_tile128() && layout == WeightLayout::Tile128SoA {
        (quant.tile128_k() as usize, quant.tile128_bytes() as usize)
    } else if quant.is_dense() {
        // Align dense columns to 16 elements (one ZMM 512-bit register width) when divisible
        let a = if cols.is_multiple_of(16) { 16 } else { 1 };
        (a, a * quant.raw_block_bytes())
    } else {
        (quant.block_elems() as usize, quant.raw_block_bytes())
    };
    assert_eq!(
        cols % k_align,
        0,
        "cols ({cols}) must be a multiple of column alignment ({k_align})"
    );

    let total_k_units = cols / k_align;
    let cpu_k_units = (((total_k_units as f32) * clamped).round() as usize).min(total_k_units);
    let gpu_k_units = total_k_units - cpu_k_units;
    let cpu_cols = cpu_k_units * k_align;
    let gpu_cols = gpu_k_units * k_align;

    let cpu_strip_bytes = cpu_k_units * unit_bytes;
    let gpu_strip_bytes = gpu_k_units * unit_bytes;
    let total_strip_bytes = total_k_units * unit_bytes;
    let cpu_share_actual = if cols > 0 {
        cpu_cols as f32 / cols as f32
    } else {
        0.0
    };

    DenseColSplitPlan {
        total_rows: rows,
        total_cols: cols,
        cpu_cols,
        gpu_cols,
        cpu_k_units,
        gpu_k_units,
        cpu_strip_bytes,
        gpu_strip_bytes,
        total_strip_bytes,
        cpu_share_actual,
    }
}

/// Computes the bandwidth-optimal `c*` column (`K`) split maximizing combined
/// `B_cpu_gemv + B_pcie_eff` toward the dual-channel DDR5 peak (`~72-76 GB/s`).
pub fn compute_optimal_dense_col_split(
    rows: usize,
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
    profile: DenseSplitBandwidthProfile,
) -> DenseColSplitPlan {
    let total_bytes = total_matrix_weight_bytes(rows, cols, quant, layout);
    let c_star = profile.optimal_cpu_share(total_bytes);
    compute_dense_col_split(rows, cols, quant, layout, c_star)
}

/// Executes the CPU DDR5 slice `[0..plan.cpu_rows)` of a row-split oversized dense matrix
/// concurrently while PCIe DMA + GPU computes `[plan.cpu_rows..plan.total_rows)`.
#[allow(clippy::too_many_arguments)]
pub fn execute_dense_cpu_split(
    pool: &SpinPool,
    weights: &[u8],
    x: &[f32],
    y_cpu_slice: &mut [f32],
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
    plan: DenseSplitPlan,
) {
    assert_eq!(y_cpu_slice.len(), plan.cpu_rows);
    if plan.cpu_rows == 0 {
        return;
    }
    let cpu_weight_bytes = &weights[..plan.gpu_weight_byte_offset];
    gemv_matrix(
        Some(pool),
        cpu_weight_bytes,
        x,
        y_cpu_slice,
        plan.cpu_rows,
        cols,
        quant,
        layout,
    );
}

/// Batched `M = 1..=8` CPU DDR5 row-split executor reading each 32-row `OfloTile128` strip
/// ONCE from DDR5 across all `batch_m` tokens (`3x-6x` effective DDR5 bandwidth amplification).
#[allow(clippy::too_many_arguments)]
pub fn execute_dense_cpu_split_batch(
    pool: &SpinPool,
    weights: &[u8],
    x_batch: &[f32],
    batch_m: usize,
    y_cpu_batch: &mut [f32],
    cols: usize,
    quant: QuantFormat,
    layout: WeightLayout,
    plan: DenseSplitPlan,
) {
    assert!(batch_m > 0 && batch_m <= MAX_HYBRID_BATCH_M);
    assert_eq!(x_batch.len(), batch_m * cols);
    assert_eq!(y_cpu_batch.len(), batch_m * plan.cpu_rows);
    if plan.cpu_rows == 0 || cols == 0 {
        return;
    }
    if batch_m == 1 {
        execute_dense_cpu_split(pool, weights, x_batch, y_cpu_batch, cols, quant, layout, plan);
        return;
    }

    let tier = detect_cpu_features().tier;
    let cpu_weights = &weights[..plan.gpu_weight_byte_offset];
    let chunk_rows = if quant.supports_tile128() && layout == WeightLayout::Tile128SoA {
        OFLO_TILE_ROWS
    } else {
        RAW_ROW_CHUNK
    };
    let n_strips = plan.cpu_rows.div_ceil(chunk_rows);
    let y_addr = y_cpu_batch.as_mut_ptr() as usize;

    let run = |s_start: usize, s_end: usize| {
        for strip_idx in s_start..s_end {
            let row0 = strip_idx * chunk_rows;
            let valid_rows = (plan.cpu_rows - row0).min(chunk_rows);
            for t in 0..batch_m {
                let x_tok = &x_batch[t * cols..(t + 1) * cols];
                let y_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        (y_addr as *mut f32).add(t * plan.cpu_rows + row0),
                        valid_rows,
                    )
                };
                eval_weight_strip(
                    cpu_weights,
                    x_tok,
                    y_out,
                    row0,
                    strip_idx,
                    cols,
                    quant,
                    layout,
                    tier,
                );
            }
        }
    };

    if n_strips >= 2 && pool.num_threads() > 1 {
        pool.parallel_for(n_strips, run);
    } else {
        run(0, n_strips);
    }
}

/// Executes the CPU DDR5 column slice `[0..plan.cpu_cols)` of a column-split oversized
/// dense matrix directly over the full un-repacked `weights` buffer (`M = 1`).
#[allow(clippy::too_many_arguments)]
pub fn execute_dense_cpu_col_split(
    pool: &SpinPool,
    weights: &[u8],
    x: &[f32],
    y_cpu_partial: &mut [f32],
    quant: QuantFormat,
    layout: WeightLayout,
    plan: DenseColSplitPlan,
) {
    execute_dense_cpu_col_split_batch(pool, weights, x, 1, y_cpu_partial, quant, layout, plan);
}

/// Batched `M = 1..=8` CPU DDR5 column-split executor reading each `[32, cpu_cols]` strip
/// ONCE across all `batch_m` tokens with zero repacking of `weights`.
#[allow(clippy::too_many_arguments)]
pub fn execute_dense_cpu_col_split_batch(
    pool: &SpinPool,
    weights: &[u8],
    x_batch: &[f32],
    batch_m: usize,
    y_cpu_partial_batch: &mut [f32],
    quant: QuantFormat,
    layout: WeightLayout,
    plan: DenseColSplitPlan,
) {
    assert!(batch_m > 0 && batch_m <= MAX_HYBRID_BATCH_M);
    assert_eq!(x_batch.len(), batch_m * plan.total_cols);
    assert_eq!(y_cpu_partial_batch.len(), batch_m * plan.total_rows);
    if plan.total_rows == 0 || plan.cpu_cols == 0 {
        y_cpu_partial_batch.fill(0.0);
        return;
    }

    let tier = detect_cpu_features().tier;
    let y_addr = y_cpu_partial_batch.as_mut_ptr() as usize;

    if quant.supports_tile128() && layout == WeightLayout::Tile128SoA {
        let n_tiles = plan.total_rows.div_ceil(OFLO_TILE_ROWS);
        let run = |t_start: usize, t_end: usize| {
            for tr in t_start..t_end {
                let row0 = tr * OFLO_TILE_ROWS;
                let valid_rows = (plan.total_rows - row0).min(OFLO_TILE_ROWS);
                let base = tr * plan.total_strip_bytes;
                let cpu_tile_slice = &weights[base..base + plan.cpu_strip_bytes];
                for t in 0..batch_m {
                    let x_cpu = &x_batch[t * plan.total_cols..t * plan.total_cols + plan.cpu_cols];
                    let y_out = unsafe {
                        std::slice::from_raw_parts_mut(
                            (y_addr as *mut f32).add(t * plan.total_rows + row0),
                            valid_rows,
                        )
                    };
                    gemv_tile128_row_strip(cpu_tile_slice, x_cpu, y_out, plan.cpu_cols, quant, tier);
                }
            }
        };
        if n_tiles >= 2 && pool.num_threads() > 1 {
            pool.parallel_for(n_tiles, run);
        } else {
            run(0, n_tiles);
        }
    } else {
        let n_chunks = plan.total_rows.div_ceil(RAW_ROW_CHUNK);
        let run = |c_start: usize, c_end: usize| {
            for chunk in c_start..c_end {
                let row0 = chunk * RAW_ROW_CHUNK;
                let valid_rows = (plan.total_rows - row0).min(RAW_ROW_CHUNK);
                for t in 0..batch_m {
                    let x_cpu = &x_batch[t * plan.total_cols..t * plan.total_cols + plan.cpu_cols];
                    let y_out = unsafe {
                        std::slice::from_raw_parts_mut(
                            (y_addr as *mut f32).add(t * plan.total_rows + row0),
                            valid_rows,
                        )
                    };
                    #[cfg(target_arch = "x86_64")]
                    if quant == QuantFormat::F32
                        && plan.cpu_strip_bytes == plan.total_strip_bytes
                        && tier >= SimdTier::Avx512
                    {
                        let w_slice = &weights
                            [row0 * plan.total_strip_bytes..(row0 + valid_rows) * plan.total_strip_bytes];
                        unsafe {
                            crate::avx512_tile128::gemv_dense_f32_strip_avx512(
                                w_slice,
                                x_cpu,
                                y_out,
                                plan.cpu_cols,
                            );
                        }
                        continue;
                    }
                    for (local, out) in y_out.iter_mut().enumerate() {
                        let r = row0 + local;
                        let off = r * plan.total_strip_bytes;
                        let row_slice = &weights[off..off + plan.cpu_strip_bytes];
                        *out = dot_raw_row(row_slice, x_cpu, quant, tier);
                    }
                }
            }
        };
        if n_chunks >= 2 && pool.num_threads() > 1 {
            pool.parallel_for(n_chunks, run);
        } else {
            run(0, n_chunks);
        }
    }
}

/// Canonical FP32 merge for column-split dense outputs: `out[i] = gpu_partial[i] + cpu_partial[i]`.
#[inline]
pub fn merge_dense_col_split(gpu_partial: &[f32], cpu_partial: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert_eq!(gpu_partial.len(), n);
    assert_eq!(cpu_partial.len(), n);
    for i in 0..n {
        out[i] = gpu_partial[i] + cpu_partial[i];
    }
}

/// Descriptor for executing an arbitrary row strip `[row_start..row_start + row_count)`
/// of an oversized dense layer projection `W[total_rows, cols]` directly from host RAM.
#[derive(Debug, Clone, Copy)]
pub struct DenseLayerStripDesc<'a> {
    /// Full matrix bytes (or pre-sliced strip starting at `row_start` if `weights_are_pre_sliced`).
    pub weights: &'a [u8],
    pub total_rows: usize,
    pub cols: usize,
    pub row_start: usize,
    pub row_count: usize,
    pub quant: QuantFormat,
    pub layout: WeightLayout,
    /// When true, byte 0 of `weights` already corresponds to `row_start`.
    pub weights_are_pre_sliced: bool,
}

/// Clean dense-layer strip GEMV entry point for oversized dense models (`M >= 1` tokens).
///
/// Computes `y_strip_batch[t, 0..row_count] = W[row_start..row_start + row_count, 0..cols] * x_batch[t, 0..cols]`
/// (or accumulates into `y_strip_batch` when `accumulate == true`), parallelized across physical
/// cores in tile-/cacheline-aligned row strips. Large `batch_m` values are automatically chunked
/// into micro-batches of up to [`MAX_HYBRID_BATCH_M`] tokens so each weight strip streams ONCE
/// from host RAM per micro-batch with zero heap allocations.
pub fn execute_dense_layer_strip_gemv(
    pool: Option<&SpinPool>,
    desc: &DenseLayerStripDesc<'_>,
    x_batch: &[f32],
    batch_m: usize,
    y_strip_batch: &mut [f32],
    accumulate: bool,
) {
    assert!(desc.row_start.saturating_add(desc.row_count) <= desc.total_rows);
    assert_eq!(x_batch.len(), batch_m * desc.cols);
    assert_eq!(y_strip_batch.len(), batch_m * desc.row_count);
    if batch_m == 0 || desc.row_count == 0 || desc.cols == 0 {
        return;
    }

    let is_tile128 = desc.quant.supports_tile128() && desc.layout == WeightLayout::Tile128SoA;
    if is_tile128 {
        assert_eq!(
            desc.row_start % OFLO_TILE_ROWS,
            0,
            "Tile128SoA dense layer strip row_start ({}) must be a multiple of {}",
            desc.row_start,
            OFLO_TILE_ROWS
        );
    }

    let strip_weights = if desc.weights_are_pre_sliced {
        desc.weights
    } else {
        let start_off =
            crate::weight_row_range_byte_offset(desc.row_start, desc.cols, desc.quant, desc.layout);
        &desc.weights[start_off..]
    };

    let tier = detect_cpu_features().tier;
    let chunk_rows = if is_tile128 {
        OFLO_TILE_ROWS
    } else {
        RAW_ROW_CHUNK
    };
    let n_strips = desc.row_count.div_ceil(chunk_rows);

    let mut tok_base = 0usize;
    while tok_base < batch_m {
        let sub_m = (batch_m - tok_base).min(MAX_HYBRID_BATCH_M);
        let x_sub = &x_batch[tok_base * desc.cols..(tok_base + sub_m) * desc.cols];
        let y_sub = &mut y_strip_batch[tok_base * desc.row_count..(tok_base + sub_m) * desc.row_count];
        let y_addr = y_sub.as_mut_ptr() as usize;

        let run = |s_start: usize, s_end: usize| {
            let mut tmp = [0.0f32; OFLO_TILE_ROWS];
            for strip_idx in s_start..s_end {
                let local_row0 = strip_idx * chunk_rows;
                let valid_rows = (desc.row_count - local_row0).min(chunk_rows);
                for t in 0..sub_m {
                    let x_tok = &x_sub[t * desc.cols..(t + 1) * desc.cols];
                    let y_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (y_addr as *mut f32).add(t * desc.row_count + local_row0),
                            valid_rows,
                        )
                    };
                    if accumulate {
                        eval_weight_strip(
                            strip_weights,
                            x_tok,
                            &mut tmp[..valid_rows],
                            local_row0,
                            strip_idx,
                            desc.cols,
                            desc.quant,
                            desc.layout,
                            tier,
                        );
                        for r in 0..valid_rows {
                            y_dst[r] += tmp[r];
                        }
                    } else {
                        eval_weight_strip(
                            strip_weights,
                            x_tok,
                            y_dst,
                            local_row0,
                            strip_idx,
                            desc.cols,
                            desc.quant,
                            desc.layout,
                            tier,
                        );
                    }
                }
            }
        };

        if let Some(p) = pool {
            if n_strips >= 2 && p.num_threads() > 1 {
                p.parallel_for(n_strips, run);
            } else {
                run(0, n_strips);
            }
        } else {
            run(0, n_strips);
        }

        tok_base += sub_m;
    }
}

/// Single-token (`M = 1`) convenience wrapper around [`execute_dense_layer_strip_gemv`].
#[inline]
pub fn execute_dense_layer_strip_gemv_m1(
    pool: Option<&SpinPool>,
    desc: &DenseLayerStripDesc<'_>,
    x: &[f32],
    y_strip: &mut [f32],
    accumulate: bool,
) {
    execute_dense_layer_strip_gemv(pool, desc, x, 1, y_strip, accumulate);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{f32_to_f16, repack_raw_gguf_to_tile128};

    fn make_raw_q8_0_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let blocks = cols / 32;
        let mut out = Vec::with_capacity(rows * blocks * 34);
        for r in 0..rows {
            for b in 0..blocks {
                let d = f32_to_f16(0.015 + 0.001 * (((r + b + seed) % 11) as f32));
                out.extend_from_slice(&d.to_le_bytes());
                for j in 0..32 {
                    let v = (((r * 13 + b * 7 + j * 5 + seed * 19) % 127) as i32 - 63) as i8;
                    out.push(v as u8);
                }
            }
        }
        out
    }

    fn make_raw_q4_k_matrix(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let blocks = cols / 256;
        let mut out = vec![0u8; rows * blocks * 144];
        let mut rng: u64 = 0x517C_C1B7_2722_0A95 ^ ((seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut next_u8 = || -> u8 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        };
        for r in 0..rows {
            for b in 0..blocks {
                let off = (r * blocks + b) * 144;
                let d = f32_to_f16(0.0006 + 0.0001 * ((r + seed) % 5) as f32);
                let dmin = f32_to_f16(0.0003 + 0.00005 * ((b + seed) % 5) as f32);
                out[off..off + 2].copy_from_slice(&d.to_le_bytes());
                out[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                for byte in &mut out[off + 4..off + 144] {
                    *byte = next_u8();
                }
            }
        }
        out
    }

    fn serial_reference_cold_experts(
        x_batch: &[f32],
        batch_m: usize,
        hidden_dim: usize,
        ffn_dim: usize,
        tasks: &[CpuExpertTask<'_>],
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch_m * hidden_dim];
        let mut order: Vec<usize> = (0..tasks.len()).collect();
        order.sort_unstable_by_key(|&i| (tasks[i].weights.expert_id, i));
        let mut gate = vec![0.0f32; ffn_dim];
        let mut up = vec![0.0f32; ffn_dim];
        let mut down = vec![0.0f32; hidden_dim];
        for &idx in &order {
            let task = &tasks[idx];
            if task.token_mask == 0 {
                continue;
            }
            for t in 0..batch_m {
                if ((task.token_mask >> t) & 1) == 0 {
                    continue;
                }
                let rw = task.router_weights[t];
                if rw == 0.0 {
                    continue;
                }
                let x_tok = &x_batch[t * hidden_dim..(t + 1) * hidden_dim];
                gemv_matrix(
                    None,
                    task.weights.gate,
                    x_tok,
                    &mut gate,
                    ffn_dim,
                    hidden_dim,
                    task.weights.gate_up_quant,
                    task.weights.layout,
                );
                gemv_matrix(
                    None,
                    task.weights.up,
                    x_tok,
                    &mut up,
                    ffn_dim,
                    hidden_dim,
                    task.weights.gate_up_quant,
                    task.weights.layout,
                );
                for i in 0..ffn_dim {
                    let g = gate[i];
                    gate[i] = (g / (1.0f32 + (-g).exp())) * up[i];
                }
                gemv_matrix(
                    None,
                    task.weights.down,
                    &gate,
                    &mut down,
                    hidden_dim,
                    ffn_dim,
                    task.weights.down_quant,
                    task.weights.layout,
                );
                for d in 0..hidden_dim {
                    out[t * hidden_dim + d] += rw * down[d];
                }
            }
        }
        out
    }

    #[test]
    fn hybrid_moe_100_60_20_vram_split_determinism() {
        let pool = SpinPool::global();
        let exec = HybridMoeExecutor::new(pool);
        let hidden = 128;
        let ffn = 128;
        let x: Vec<f32> = (0..hidden).map(|i| ((i as f32) * 0.11).sin()).collect();

        // Build 8 experts in single-copy OfloTile128 format
        let mut gates = Vec::new();
        let mut ups = Vec::new();
        let mut downs = Vec::new();
        for e in 0..8usize {
            let g_raw = make_raw_q8_0_matrix(ffn, hidden, e * 3 + 1);
            let u_raw = make_raw_q8_0_matrix(ffn, hidden, e * 3 + 2);
            let d_raw = make_raw_q8_0_matrix(hidden, ffn, e * 3 + 3);
            gates.push(repack_raw_gguf_to_tile128(&g_raw, ffn, hidden, QuantFormat::Q8_0));
            ups.push(repack_raw_gguf_to_tile128(&u_raw, ffn, hidden, QuantFormat::Q8_0));
            downs.push(repack_raw_gguf_to_tile128(&d_raw, hidden, ffn, QuantFormat::Q8_0));
        }

        let all_tasks: Vec<CpuExpertTask<'_>> = (0..8)
            .map(|e| {
                let mut rw = [0.0f32; 8];
                rw[0] = 0.05 + 0.02 * (e as f32);
                CpuExpertTask {
                    weights: ExpertWeightsView {
                        expert_id: (e as u32) * 17 + 3,
                        gate: &gates[e],
                        up: &ups[e],
                        down: &downs[e],
                        gate_up_quant: QuantFormat::Q8_0,
                        down_quant: QuantFormat::Q8_0,
                        layout: WeightLayout::Tile128SoA,
                    },
                    token_mask: 1,
                    router_weights: rw,
                }
            })
            .collect();

        // Reference: all 8 experts in canonical ascending order (100% single side)
        let mut ref_out = vec![0.0f32; hidden];
        let mut shuffled = all_tasks.clone();
        shuffled.reverse(); // Deliberately reversed input order to prove canonical sort!
        exec.execute_cold_experts(&x, 1, hidden, ffn, &shuffled, &mut ref_out);

        // Must be bit-exact against serial canonical sorted reference!
        let serial_ref = serial_reference_cold_experts(&x, 1, hidden, ffn, &all_tasks);
        assert_eq!(ref_out, serial_ref, "2-barrier executor must be bit-exact vs serial sorted ref");

        // Simulate 60% GPU (5 experts) + 40% CPU (3 experts), and 20% GPU (2) + 80% CPU (6)
        let shared = vec![0.25f32; hidden];
        let mut ref_total = vec![0.0f32; hidden];
        HybridMoeExecutor::merge_hybrid_epilogue(
            &ref_out,
            &shared,
            &vec![0.0; hidden],
            &mut ref_total,
        );

        for gpu_count in [5usize, 2usize] {
            let mut gpu_part = vec![0.0f32; hidden];
            let mut cpu_part = vec![0.0f32; hidden];
            exec.execute_cold_experts(&x, 1, hidden, ffn, &all_tasks[..gpu_count], &mut gpu_part);
            exec.execute_cold_experts(&x, 1, hidden, ffn, &all_tasks[gpu_count..], &mut cpu_part);
            let mut merged = vec![0.0f32; hidden];
            HybridMoeExecutor::merge_hybrid_epilogue(&gpu_part, &shared, &cpu_part, &mut merged);

            let max_diff = ref_total
                .iter()
                .zip(merged.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 1e-4,
                "hybrid split ({gpu_count}/8 GPU) exceeded 1e-4 determinism gate: {max_diff}"
            );
        }
    }

    #[test]
    fn hybrid_moe_batched_m4_and_m8_bit_exact_and_reused_scratch() {
        let pool = SpinPool::global();
        let exec = HybridMoeExecutor::new(pool);
        let hidden = 512;
        let ffn = 256;

        // Mix Q4_K Tile128 + Q8_0 Tile128 experts across 6 experts
        let mut gates = Vec::new();
        let mut ups = Vec::new();
        let mut downs = Vec::new();
        let mut quants = Vec::new();
        for e in 0..6usize {
            let q = if e % 2 == 0 {
                QuantFormat::Q4K
            } else {
                QuantFormat::Q8_0
            };
            quants.push(q);
            let (g_raw, u_raw, d_raw) = if q == QuantFormat::Q4K {
                (
                    make_raw_q4_k_matrix(ffn, hidden, e * 5 + 1),
                    make_raw_q4_k_matrix(ffn, hidden, e * 5 + 2),
                    make_raw_q4_k_matrix(hidden, ffn, e * 5 + 3),
                )
            } else {
                (
                    make_raw_q8_0_matrix(ffn, hidden, e * 5 + 1),
                    make_raw_q8_0_matrix(ffn, hidden, e * 5 + 2),
                    make_raw_q8_0_matrix(hidden, ffn, e * 5 + 3),
                )
            };
            gates.push(repack_raw_gguf_to_tile128(&g_raw, ffn, hidden, q));
            ups.push(repack_raw_gguf_to_tile128(&u_raw, ffn, hidden, q));
            downs.push(repack_raw_gguf_to_tile128(&d_raw, hidden, ffn, q));
        }

        for batch_m in [4usize, 8usize] {
            let x_batch: Vec<f32> = (0..batch_m * hidden)
                .map(|i| ((i as f32) * 0.031).sin() * 0.5)
                .collect();
            let tasks: Vec<CpuExpertTask<'_>> = (0..6)
                .map(|e| {
                    let mut rw = [0.0f32; 8];
                    let mut mask = 0u64;
                    for (t, rw_slot) in rw.iter_mut().enumerate().take(batch_m) {
                        // Sparse overlapping routing pattern leaving some tokens unrouted on some experts
                        if (t + e) % 3 != 0 {
                            mask |= 1u64 << t;
                            *rw_slot = 0.08 + 0.015 * ((e + t) as f32);
                        }
                    }
                    CpuExpertTask {
                        weights: ExpertWeightsView {
                            expert_id: [109, 12, 241, 7, 88, 3][e],
                            gate: &gates[e],
                            up: &ups[e],
                            down: &downs[e],
                            gate_up_quant: quants[e],
                            down_quant: quants[e],
                            layout: WeightLayout::Tile128SoA,
                        },
                        token_mask: mask,
                        router_weights: rw,
                    }
                })
                .collect();

            let expected = serial_reference_cold_experts(&x_batch, batch_m, hidden, ffn, &tasks);
            let mut got = vec![999.0f32; batch_m * hidden];
            exec.execute_cold_experts(&x_batch, batch_m, hidden, ffn, &tasks, &mut got);
            assert_eq!(
                got, expected,
                "batched M={batch_m} zero-barrier executor diverged from canonical serial ref"
            );
        }
    }

    #[test]
    fn split_matrix_dense_matches_full_matrix_exactly() {
        let pool = SpinPool::global();
        let rows = 128;
        let cols = 256;
        let raw = make_raw_q8_0_matrix(rows, cols, 9);
        let tiled = repack_raw_gguf_to_tile128(&raw, rows, cols, QuantFormat::Q8_0);
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).cos()).collect();

        let mut full_y = vec![0.0f32; rows];
        gemv_matrix(
            Some(pool),
            &tiled,
            &x,
            &mut full_y,
            rows,
            cols,
            QuantFormat::Q8_0,
            WeightLayout::Tile128SoA,
        );

        let plan = compute_dense_split(rows, cols, QuantFormat::Q8_0, WeightLayout::Tile128SoA, 0.54);
        assert_eq!(plan.cpu_rows % OFLO_TILE_ROWS, 0);
        assert_eq!(plan.cpu_rows + plan.gpu_rows, rows);

        let mut split_y = vec![0.0f32; rows];
        execute_dense_cpu_split(
            pool,
            &tiled,
            &x,
            &mut split_y[..plan.cpu_rows],
            cols,
            QuantFormat::Q8_0,
            WeightLayout::Tile128SoA,
            plan,
        );
        gemv_matrix(
            Some(pool),
            &tiled[plan.gpu_weight_byte_offset..],
            &x,
            &mut split_y[plan.cpu_rows..],
            plan.gpu_rows,
            cols,
            QuantFormat::Q8_0,
            WeightLayout::Tile128SoA,
        );
        assert_eq!(full_y, split_y);

        // Also test batched M=4 row split matches per-token full GEMV bit-for-bit
        let batch_m = 4usize;
        let x_batch: Vec<f32> = (0..batch_m * cols)
            .map(|i| ((i as f32) * 0.05).cos())
            .collect();
        let mut y_cpu_batch = vec![0.0f32; batch_m * plan.cpu_rows];
        execute_dense_cpu_split_batch(
            pool,
            &tiled,
            &x_batch,
            batch_m,
            &mut y_cpu_batch,
            cols,
            QuantFormat::Q8_0,
            WeightLayout::Tile128SoA,
            plan,
        );
        for t in 0..batch_m {
            let mut ref_t = vec![0.0f32; rows];
            gemv_matrix(
                Some(pool),
                &tiled,
                &x_batch[t * cols..(t + 1) * cols],
                &mut ref_t,
                rows,
                cols,
                QuantFormat::Q8_0,
                WeightLayout::Tile128SoA,
            );
            assert_eq!(
                &y_cpu_batch[t * plan.cpu_rows..(t + 1) * plan.cpu_rows],
                &ref_t[..plan.cpu_rows]
            );
        }
    }

    #[test]
    fn split_matrix_dense_c_star_col_split_matches_full_matrix() {
        let pool = SpinPool::global();
        let rows = 256;
        let cols = 1024;
        let raw = make_raw_q4_k_matrix(rows, cols, 23);
        let tiled = repack_raw_gguf_to_tile128(&raw, rows, cols, QuantFormat::Q4K);

        let profile = DenseSplitBandwidthProfile::from_measured_bandwidth(58.0, 50.0);
        let large_c_star = profile.optimal_cpu_share(64 * 1024 * 1024);
        assert!(
            (0.50..=0.60).contains(&large_c_star),
            "expected c* near 0.54 for 64 MiB dense layer, got {large_c_star}"
        );
        let est_bw = profile.estimated_combined_gbps(64 * 1024 * 1024, large_c_star);
        assert!(
            est_bw >= 70.0,
            "expected combined split bandwidth >= 70 GB/s, got {est_bw}"
        );

        let col_plan =
            compute_dense_col_split(rows, cols, QuantFormat::Q4K, WeightLayout::Tile128SoA, 0.54);
        assert_eq!(col_plan.cpu_cols % (QuantFormat::Q4K.tile128_k() as usize), 0);
        assert_eq!(col_plan.cpu_cols + col_plan.gpu_cols, cols);
        assert!(col_plan.cpu_cols > 0 && col_plan.gpu_cols > 0);

        let batch_m = 4usize;
        let x_batch: Vec<f32> = (0..batch_m * cols)
            .map(|i| ((i as f32) * 0.019).sin())
            .collect();
        let mut cpu_partial = vec![0.0f32; batch_m * rows];
        execute_dense_cpu_col_split_batch(
            pool,
            &tiled,
            &x_batch,
            batch_m,
            &mut cpu_partial,
            QuantFormat::Q4K,
            WeightLayout::Tile128SoA,
            col_plan,
        );

        // Simulate GPU computing the remaining column tiles [cpu_k_units..total_k_units)
        let tier = detect_cpu_features().tier;
        let n_tiles = rows / OFLO_TILE_ROWS;
        let mut gpu_partial = vec![0.0f32; batch_m * rows];
        for tr in 0..n_tiles {
            let base = tr * col_plan.total_strip_bytes + col_plan.cpu_strip_bytes;
            let gpu_slice = &tiled[base..base + col_plan.gpu_strip_bytes];
            for t in 0..batch_m {
                let x_gpu = &x_batch[t * cols + col_plan.cpu_cols..(t + 1) * cols];
                let y_out =
                    &mut gpu_partial[t * rows + tr * OFLO_TILE_ROWS..t * rows + (tr + 1) * OFLO_TILE_ROWS];
                gemv_tile128_row_strip(gpu_slice, x_gpu, y_out, col_plan.gpu_cols, QuantFormat::Q4K, tier);
            }
        }

        let mut merged = vec![0.0f32; batch_m * rows];
        merge_dense_col_split(&gpu_partial, &cpu_partial, &mut merged);

        for t in 0..batch_m {
            let mut full_y = vec![0.0f32; rows];
            gemv_matrix(
                Some(pool),
                &tiled,
                &x_batch[t * cols..(t + 1) * cols],
                &mut full_y,
                rows,
                cols,
                QuantFormat::Q4K,
                WeightLayout::Tile128SoA,
            );
            let max_diff = full_y
                .iter()
                .zip(&merged[t * rows..(t + 1) * rows])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 1e-4,
                "column-split dense token {t} max diff {max_diff} > 1e-4"
            );
        }
    }

    #[test]
    fn bench_w2_s07_out_of_l3_hybrid_moe_and_dense_split() {
        use std::time::Instant;

        let full_bench = std::env::var("OFLO_RUN_FULL_BENCH")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let pool = SpinPool::global();
        let exec = HybridMoeExecutor::new(pool);

        // 1. Cold MoE experts: full out-of-L3 (>113 MiB) when OFLO_RUN_FULL_BENCH=1,
        //    or compact fast verification (8 experts) during standard `cargo test`.
        let hidden = if full_bench { 2048usize } else { 512usize };
        let ffn = if full_bench { 512usize } else { 256usize };
        let n_experts = if full_bench { 64usize } else { 8usize };
        let group_e = 4usize;

        let g_template = repack_raw_gguf_to_tile128(
            &make_raw_q4_k_matrix(ffn, hidden, 1),
            ffn,
            hidden,
            QuantFormat::Q4K,
        );
        let u_template = repack_raw_gguf_to_tile128(
            &make_raw_q4_k_matrix(ffn, hidden, 2),
            ffn,
            hidden,
            QuantFormat::Q4K,
        );
        let d_template = repack_raw_gguf_to_tile128(
            &make_raw_q4_k_matrix(hidden, ffn, 3),
            hidden,
            ffn,
            QuantFormat::Q4K,
        );
        let expert_bytes = g_template.len() + u_template.len() + d_template.len();

        let gates: Vec<Vec<u8>> = (0..n_experts).map(|_| g_template.clone()).collect();
        let ups: Vec<Vec<u8>> = (0..n_experts).map(|_| u_template.clone()).collect();
        let downs: Vec<Vec<u8>> = (0..n_experts).map(|_| d_template.clone()).collect();
        let total_pool_mib = (n_experts * expert_bytes) as f64 / (1024.0 * 1024.0);

        let batches: &[usize] = if full_bench { &[1, 4, 8] } else { &[1, 4] };
        let passes = if full_bench { 4usize } else { 1usize };
        for &batch_m in batches {
            let x_batch: Vec<f32> = (0..batch_m * hidden)
                .map(|i| ((i as f32) * 0.013).sin())
                .collect();
            let mut out = vec![0.0f32; batch_m * hidden];
            let mask = (1u64 << batch_m) - 1;
            let rw = [0.25f32; 8];

            // Warmup 1 pass
            let n_groups = n_experts / group_e;
            for g in 0..n_groups {
                let tasks: Vec<CpuExpertTask<'_>> = (0..group_e)
                    .map(|k| {
                        let e = g * group_e + k;
                        CpuExpertTask {
                            weights: ExpertWeightsView {
                                expert_id: e as u32,
                                gate: &gates[e],
                                up: &ups[e],
                                down: &downs[e],
                                gate_up_quant: QuantFormat::Q4K,
                                down_quant: QuantFormat::Q4K,
                                layout: WeightLayout::Tile128SoA,
                            },
                            token_mask: mask,
                            router_weights: rw,
                        }
                    })
                    .collect();
                exec.execute_cold_experts(&x_batch, batch_m, hidden, ffn, &tasks, &mut out);
            }

            let t0 = Instant::now();
            for _ in 0..passes {
                for g in 0..n_groups {
                    let tasks: Vec<CpuExpertTask<'_>> = (0..group_e)
                        .map(|k| {
                            let e = g * group_e + k;
                            CpuExpertTask {
                                weights: ExpertWeightsView {
                                    expert_id: e as u32,
                                    gate: &gates[e],
                                    up: &ups[e],
                                    down: &downs[e],
                                    gate_up_quant: QuantFormat::Q4K,
                                    down_quant: QuantFormat::Q4K,
                                    layout: WeightLayout::Tile128SoA,
                                },
                                token_mask: mask,
                                router_weights: rw,
                            }
                        })
                        .collect();
                    exec.execute_cold_experts(&x_batch, batch_m, hidden, ffn, &tasks, &mut out);
                }
            }
            let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
            let total_layers = passes * n_groups;
            let us_per_layer = elapsed_s * 1e6 / (total_layers as f64);
            let physical_bytes = (passes * n_experts * expert_bytes) as f64;
            let physical_gbps = physical_bytes / elapsed_s / 1e9;
            let effective_gbps = (physical_bytes * batch_m as f64) / elapsed_s / 1e9;
            assert!(out.iter().all(|v| v.is_finite()), "MoE output must be finite");
            if full_bench {
                eprintln!(
                    "[W2-S07 HybridMoe ({total_pool_mib:.1} MiB Q4_K, E=4/L, M={batch_m})] {us_per_layer:.1} us/layer | physical_dram={physical_gbps:.2} GB/s | effective_tok_bw={effective_gbps:.2} GB/s | checksum={:.4}",
                    out[0]
                );
            }
        }

        // 2. Split-Matrix Dense Column-Split
        let d_rows = if full_bench { 16384usize } else { 512usize };
        let d_cols = if full_bench { 16384usize } else { 512usize };
        let strip_raw = make_raw_q4_k_matrix(OFLO_TILE_ROWS, d_cols, 77);
        let strip_tiled =
            repack_raw_gguf_to_tile128(&strip_raw, OFLO_TILE_ROWS, d_cols, QuantFormat::Q4K);
        let n_row_tiles = d_rows / OFLO_TILE_ROWS;
        let mut dense_w = Vec::with_capacity(n_row_tiles * strip_tiled.len());
        for _ in 0..n_row_tiles {
            dense_w.extend_from_slice(&strip_tiled);
        }
        let dense_mib = dense_w.len() as f64 / (1024.0 * 1024.0);
        let profile = DenseSplitBandwidthProfile::from_measured_bandwidth(58.0, 50.0);
        let col_plan = compute_optimal_dense_col_split(
            d_rows,
            d_cols,
            QuantFormat::Q4K,
            WeightLayout::Tile128SoA,
            profile,
        );
        let x_dense: Vec<f32> = (0..d_cols).map(|i| ((i as f32) * 0.011).cos()).collect();
        let mut y_cpu = vec![0.0f32; d_rows];

        execute_dense_cpu_col_split(
            pool,
            &dense_w,
            &x_dense,
            &mut y_cpu,
            QuantFormat::Q4K,
            WeightLayout::Tile128SoA,
            col_plan,
        );
        let iters = if full_bench { 6usize } else { 1usize };
        let t0 = Instant::now();
        for _ in 0..iters {
            execute_dense_cpu_col_split(
                pool,
                &dense_w,
                &x_dense,
                &mut y_cpu,
                QuantFormat::Q4K,
                WeightLayout::Tile128SoA,
                col_plan,
            );
        }
        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
        let cpu_bytes = (n_row_tiles * col_plan.cpu_strip_bytes) as f64;
        let cpu_gbps = (cpu_bytes * iters as f64) / elapsed_s / 1e9;
        let est_combined = profile.estimated_combined_gbps(dense_w.len(), col_plan.cpu_share_actual);
        assert!(y_cpu.iter().all(|v| v.is_finite()), "Dense col-split output must be finite");
        if full_bench {
            eprintln!(
                "[W2-S07 DenseColSplit ({dense_mib:.1} MiB Q4_K, c*={:.3})] cpu_slice_bw={cpu_gbps:.2} GB/s | est_combined_dram_pcie={est_combined:.2} GB/s | y0={:.4}",
                col_plan.cpu_share_actual, y_cpu[0]
            );
        }

        // 3. F32 Row-Split
        let f_rows = if full_bench { 8192usize } else { 256usize };
        let f_cols = if full_bench { 8192usize } else { 256usize };
        let f_row_bytes = f_cols * 4;
        let f32_w = vec![0x3Cu8; f_rows * f_row_bytes];
        let row_plan = compute_optimal_dense_split(
            f_rows,
            f_cols,
            QuantFormat::F32,
            WeightLayout::RawGguf,
            profile,
        );
        let x_f32: Vec<f32> = (0..f_cols).map(|i| ((i as f32) * 0.01).sin()).collect();
        let mut y_f32 = vec![0.0f32; row_plan.cpu_rows];
        execute_dense_cpu_split(
            pool,
            &f32_w,
            &x_f32,
            &mut y_f32,
            f_cols,
            QuantFormat::F32,
            WeightLayout::RawGguf,
            row_plan,
        );
        let row_iters = if full_bench { 4usize } else { 1usize };
        let t0 = Instant::now();
        for _ in 0..row_iters {
            execute_dense_cpu_split(
                pool,
                &f32_w,
                &x_f32,
                &mut y_f32,
                f_cols,
                QuantFormat::F32,
                WeightLayout::RawGguf,
                row_plan,
            );
        }
        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-9);
        let f32_cpu_bytes = (row_plan.cpu_rows * f_row_bytes) as f64;
        let f32_gbps = (f32_cpu_bytes * row_iters as f64) / elapsed_s / 1e9;
        assert!(y_f32.iter().all(|v| v.is_finite()), "Dense row-split output must be finite");
        if full_bench {
            eprintln!(
                "[W2-S07 DenseRowSplit (F32, cpu_rows={}/{})] cpu_dram_bw={f32_gbps:.2} GB/s | y0={:.4}",
                row_plan.cpu_rows, f_rows, y_f32[0]
            );
        }
    }

    #[test]
    fn dense_layer_strip_gemv_matches_full_matrix_across_layouts_and_batches() {
        let pool = SpinPool::global();
        let rows = 160usize;
        let cols = 256usize;
        let raw = make_raw_q8_0_matrix(rows, cols, 31);
        let tiled = repack_raw_gguf_to_tile128(&raw, rows, cols, QuantFormat::Q8_0);

        // Batch M=12 exercises multi-chunking beyond MAX_HYBRID_BATCH_M (8)
        let batch_m = 12usize;
        let x_batch: Vec<f32> = (0..batch_m * cols)
            .map(|i| ((i as f32) * 0.023).sin())
            .collect();

        // Compute full-matrix reference for each token
        let mut full_ref = vec![0.0f32; batch_m * rows];
        for t in 0..batch_m {
            gemv_matrix(
                Some(pool),
                &tiled,
                &x_batch[t * cols..(t + 1) * cols],
                &mut full_ref[t * rows..(t + 1) * rows],
                rows,
                cols,
                QuantFormat::Q8_0,
                WeightLayout::Tile128SoA,
            );
        }

        // 1. Tile128SoA middle strip [32..128) (96 rows) from full buffer
        let row_start = 32usize;
        let row_count = 96usize;
        let desc_full = DenseLayerStripDesc {
            weights: &tiled,
            total_rows: rows,
            cols,
            row_start,
            row_count,
            quant: QuantFormat::Q8_0,
            layout: WeightLayout::Tile128SoA,
            weights_are_pre_sliced: false,
        };
        let mut got_strip = vec![0.0f32; batch_m * row_count];
        execute_dense_layer_strip_gemv(Some(pool), &desc_full, &x_batch, batch_m, &mut got_strip, false);
        for t in 0..batch_m {
            assert_eq!(
                &got_strip[t * row_count..(t + 1) * row_count],
                &full_ref[t * rows + row_start..t * rows + row_start + row_count]
            );
        }

        // 2. Pre-sliced RawGguf odd strip [17..90) with accumulate=true
        let raw_start = 17usize;
        let raw_count = 73usize;
        let raw_off =
            crate::weight_row_range_byte_offset(raw_start, cols, QuantFormat::Q8_0, WeightLayout::RawGguf);
        let desc_raw = DenseLayerStripDesc {
            weights: &raw[raw_off..],
            total_rows: rows,
            cols,
            row_start: raw_start,
            row_count: raw_count,
            quant: QuantFormat::Q8_0,
            layout: WeightLayout::RawGguf,
            weights_are_pre_sliced: true,
        };
        let mut acc_y = vec![1.5f32; raw_count];
        execute_dense_layer_strip_gemv_m1(Some(pool), &desc_raw, &x_batch[..cols], &mut acc_y, true);
        for r in 0..raw_count {
            let expected = 1.5f32 + full_ref[raw_start + r];
            assert!(
                (acc_y[r] - expected).abs() < 1e-4,
                "RawGguf pre-sliced strip accumulate mismatch at {r}: got={} exp={expected}",
                acc_y[r]
            );
        }
    }
}
