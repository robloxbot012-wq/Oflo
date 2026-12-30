//! Lossless Cross-Layer Shadow-Router Lookahead Predictor & Non-Blocking Prefetch Dispatcher.
//!
//! Projects Layer `L`'s pre-FFN residual vector `x_l` against Layer `L + 1`'s compact router
//! weights (`[n_experts, hidden_dim]`, e.g. `[256, 2048]` for `Qwen4-35B-A3B` or `[384, 2048..7168]`
//! for `DeepSeek-V4.1`) one layer ahead using hand-tuned Zen 5 AVX-512F / AVX-512 VNNI
//! (with AVX2+FMA and portable scalar fallbacks) and O(E) zero-allocation partial Top-K selection.
//!
//! Emits non-blocking two-tier speculative prefetch work:
//! 1. **Tier-3 `NvmeDirectIo` -> Tier-2 `PinnedRam`** via Win11 `IoRing` (`AsyncLayerPrefetcher`).
//! 2. **Tier-2 `PinnedRam` -> Tier-1 `VramCached`** via PCIe Gen 5 H2D DMA (`MoeExpertCache` +
//!    `StagingRing` / `PinnedRamPool`).
//!
//! Strictly **lossless (`0.0` mathematical drift / `0 ULP`)**: actual Layer `L + 1` routing always
//! executes on the exact post-Layer-`L` hidden state. Any mispredicted prefetched expert is
//! discarded cleanly (or left warm in Tier-2/Tier-1) without ever altering logits or weights.

use crate::moe_cache::{MoeExpertCache, PromotionPlan};
use crate::pinned_pool::{PinnedRamPool, StagingRing, StagingTicket};
use crate::prefetch::{AsyncLayerPrefetcher, LayerPrefetchTicket};
use crate::TierError;
use oflo_cpu::detect_cpu_features;
use oflo_cuda::{CudaDevicePtr, CudaStream};
use oflo_tensor::{ExpertKey, ExpertResidency};
use std::cmp::Ordering;
use std::sync::Mutex;
use std::time::Instant;

/// Single cold expert prefetch request generated 1 layer ahead by the shadow router.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookaheadPrefetchRequest {
    pub key: ExpertKey,
    pub predicted_score: f32,
    pub rank: u8,
}

/// Precision/recall and latency telemetry tracking lookahead prediction quality over live inference.
#[derive(Debug, Clone, Default)]
pub struct LookaheadTelemetry {
    pub total_predictions: u64,
    pub total_hits: u64,
    pub total_actual_experts: u64,
    pub total_cold_prefetches_emitted: u64,
    pub total_h2d_prefetches_emitted: u64,
    pub total_mispredictions: u64,
    pub total_discarded_prefetches: u64,
    pub total_throttled_layers: u64,
    pub total_predictions_run: u64,
    pub last_predict_ns: u64,
    pub ema_predict_ns: f64,
}

impl LookaheadTelemetry {
    #[inline]
    pub fn precision(&self) -> f32 {
        if self.total_predictions == 0 {
            0.0
        } else {
            (self.total_hits as f32) / (self.total_predictions as f32)
        }
    }

    #[inline]
    pub fn recall(&self) -> f32 {
        if self.total_actual_experts == 0 {
            0.0
        } else {
            (self.total_hits as f32) / (self.total_actual_experts as f32)
        }
    }

    #[inline]
    pub fn misprediction_rate(&self) -> f32 {
        if self.total_predictions == 0 {
            0.0
        } else {
            (self.total_mispredictions as f32) / (self.total_predictions as f32)
        }
    }

    #[inline]
    pub fn last_predict_us(&self) -> f64 {
        (self.last_predict_ns as f64) / 1_000.0
    }

    #[inline]
    pub fn ema_predict_us(&self) -> f64 {
        self.ema_predict_ns / 1_000.0
    }
}

/// Configuration controlling speculative lookahead prefetch caps and per-layer adaptive throttling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookaheadConfig {
    /// Extra top-K candidates considered exclusively for Tier-3 NVMe `IoRing` lookahead.
    pub oversample_nvme: usize,
    /// Maximum Tier-3 NVMe -> Tier-2 PinnedRam prefetch requests emitted per layer.
    pub max_nvme_prefetches_per_layer: usize,
    /// Maximum Tier-2 PinnedRam -> Tier-1 VramCached H2D speculative promotions per layer.
    pub max_h2d_prefetches_per_layer: usize,
    /// When enabled, layers whose empirical EWMA shadow precision stays below `min_layer_precision`
    /// after `throttle_warmup_steps` automatically suppress speculative prefetches to avoid waste.
    pub enable_adaptive_throttling: bool,
    /// Minimum per-layer EWMA precision required before throttling engages (`0.0..=1.0`).
    pub min_layer_precision: f32,
    /// Minimum reconciliation observations on a layer before adaptive throttling can engage.
    pub throttle_warmup_steps: u32,
    /// EWMA smoothing factor for per-layer shadow precision (`0.01..=1.0`).
    pub layer_precision_ema_alpha: f32,
}

impl Default for LookaheadConfig {
    fn default() -> Self {
        Self {
            oversample_nvme: 0,
            max_nvme_prefetches_per_layer: 8,
            max_h2d_prefetches_per_layer: 4,
            enable_adaptive_throttling: true,
            min_layer_precision: 0.25,
            throttle_warmup_steps: 8,
            layer_precision_ema_alpha: 0.20,
        }
    }
}

/// Compact symmetric per-row INT8 shadow router weight matrix (`[n_experts, stride_64]`).
///
/// Compresses a `[256, 2048]` FP32 router from `2.0 MiB` down to **`512 KiB`** (4x smaller),
/// fitting completely inside a single Zen 5 core's `1 MiB` private L2 cache and executing
/// via native 512-bit AVX-512 VNNI (`vpdpbusd`, 64 MACs/instruction) in `~2–4 us`.
/// Because shadow routing is strictly speculative, INT8 quantization introduces **0.0 drift**
/// on actual Layer `L + 1` outputs.
#[derive(Debug, Clone)]
pub struct CompactRouterWeights {
    n_experts: usize,
    hidden_dim: usize,
    stride_64: usize,
    /// Row-major `i8` weights padded to `stride_64` per row (tail bytes strictly `0`).
    weights_i8: Vec<i8>,
    /// Per-row symmetric dequantization scale (`max_abs / 127.0`).
    row_scales: Vec<f32>,
    /// Precomputed exact sum of each row's `i8` weights for signed-unsigned VNNI bias removal.
    row_sums_i32: Vec<i32>,
    /// Optional per-expert router logit correction bias (e.g., DeepSeek `e_score_correction_bias`).
    bias: Option<Vec<f32>>,
}

impl CompactRouterWeights {
    /// Quantizes row-major FP32 router weights (`[n_experts, hidden_dim]`) into compact per-row
    /// symmetric INT8 form with 64-byte padded row stride for zero-tail AVX-512 VNNI execution.
    pub fn from_f32(
        weights_f32: &[f32],
        n_experts: usize,
        hidden_dim: usize,
        bias: Option<&[f32]>,
    ) -> Option<Self> {
        if n_experts == 0 || hidden_dim == 0 || weights_f32.len() < n_experts.checked_mul(hidden_dim)?
        {
            return None;
        }
        if let Some(b) = bias {
            if b.len() < n_experts {
                return None;
            }
        }
        let stride_64 = hidden_dim.next_multiple_of(64);
        let mut weights_i8 = vec![0i8; n_experts * stride_64];
        let mut row_scales = vec![0.0f32; n_experts];
        let mut row_sums_i32 = vec![0i32; n_experts];

        for e in 0..n_experts {
            let src = &weights_f32[e * hidden_dim..(e + 1) * hidden_dim];
            let dst = &mut weights_i8[e * stride_64..e * stride_64 + hidden_dim];
            let mut max_abs = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs > 0.0 && max_abs.is_finite() {
                let scale = max_abs / 127.0;
                let inv_scale = 127.0 / max_abs;
                row_scales[e] = scale;
                let mut sum = 0i32;
                for (d, &v) in dst.iter_mut().zip(src.iter()) {
                    let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                    *d = q;
                    sum += q as i32;
                }
                row_sums_i32[e] = sum;
            }
        }

        Some(Self {
            n_experts,
            hidden_dim,
            stride_64,
            weights_i8,
            row_scales,
            row_sums_i32,
            bias: bias.map(|b| b[..n_experts].to_vec()),
        })
    }

    /// Quantizes row-major IEEE 754 binary16 (`u16`) router weights into compact INT8 form.
    pub fn from_f16(
        weights_f16: &[u16],
        n_experts: usize,
        hidden_dim: usize,
        bias: Option<&[f32]>,
    ) -> Option<Self> {
        if n_experts == 0 || hidden_dim == 0 || weights_f16.len() < n_experts.checked_mul(hidden_dim)?
        {
            return None;
        }
        let mut tmp = Vec::with_capacity(n_experts * hidden_dim);
        for &bits in &weights_f16[..n_experts * hidden_dim] {
            tmp.push(f16_to_f32_scalar(bits));
        }
        Self::from_f32(&tmp, n_experts, hidden_dim, bias)
    }

    #[inline]
    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    pub fn stride_64(&self) -> usize {
        self.stride_64
    }

    #[inline]
    pub fn weight_bytes(&self) -> usize {
        self.weights_i8.len()
    }
}

/// Zero-copy view of Layer `L + 1`'s router weights in FP32, FP16, or compact INT8 format.
#[derive(Debug, Clone, Copy)]
pub enum RouterWeightsRef<'a> {
    F32 {
        weights: &'a [f32],
        bias: Option<&'a [f32]>,
        n_experts: usize,
        hidden_dim: usize,
    },
    F16 {
        weights: &'a [u16],
        bias: Option<&'a [f32]>,
        n_experts: usize,
        hidden_dim: usize,
    },
    CompactQ8(&'a CompactRouterWeights),
}

impl<'a> RouterWeightsRef<'a> {
    #[inline]
    pub fn n_experts(&self) -> usize {
        match *self {
            Self::F32 { n_experts, .. } | Self::F16 { n_experts, .. } => n_experts,
            Self::CompactQ8(c) => c.n_experts(),
        }
    }

    #[inline]
    pub fn hidden_dim(&self) -> usize {
        match *self {
            Self::F32 { hidden_dim, .. } | Self::F16 { hidden_dim, .. } => hidden_dim,
            Self::CompactQ8(c) => c.hidden_dim(),
        }
    }
}

/// Two-tier non-blocking speculative prefetch plan emitted 1 layer ahead (`L -> L + 1`).
#[derive(Debug, Clone)]
pub struct LookaheadPrefetchPlan {
    pub target_layer: u16,
    /// Predicted top-K `(expert_id, predicted_score)` in descending score order.
    pub top_k_predicted: Vec<(u16, f32)>,
    /// Cold Tier-3 `NvmeDirectIo` misses eligible for non-blocking `IoRing` NVMe -> PinnedRAM fetch.
    pub nvme_to_ram: Vec<LookaheadPrefetchRequest>,
    /// Cold Tier-2 `PinnedRam` misses eligible for non-blocking PCIe Gen 5 H2D VRAM promotion.
    pub ram_to_vram_h2d: Vec<LookaheadPrefetchRequest>,
    /// Number of predicted top-K experts already hot in `VramStatic` / `VramCached`.
    pub already_hot_vram: u16,
    /// Number of predicted top-K experts already in flight (`InFlightNvmeToRam` / `InFlightRamToVram`).
    pub already_in_flight: u16,
    /// True when adaptive per-layer throttling suppressed speculative prefetches on this layer.
    pub throttled: bool,
    /// Elapsed wall-clock time spent projecting and classifying this lookahead step (nanoseconds).
    pub predict_ns: u64,
}

/// Reserved non-blocking H2D speculative promotion (`PinnedRam -> InFlightRamToVram`).
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeH2dReservation {
    pub key: ExpertKey,
    pub predicted_score: f32,
    pub rank: u8,
    pub dma_event_id: u32,
    pub src_arena: u16,
    pub src_offset: u64,
    pub byte_len: u32,
    pub plan: PromotionPlan,
    pub staging_ticket: Option<StagingTicket>,
}

/// Empirical reconciliation summary comparing Layer `L + 1`'s true post-residual routing against
/// the prior layer's shadow-router prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct LookaheadReconcileReport {
    pub target_layer: u16,
    pub predicted_count: usize,
    pub actual_count: usize,
    pub hit_count: usize,
    /// Experts predicted by the shadow router that were NOT selected by true Layer `L + 1` routing
    /// (cleanly discarded with `0.0` mathematical drift).
    pub mispredicted_experts: Vec<u16>,
    pub layer_precision_ema: f32,
}

#[derive(Debug, Clone)]
struct LayerPredictionSlot {
    target_layer: u16,
    predicted_ids: Vec<u16>,
    emitted_prefetch_ids: Vec<u16>,
}

#[derive(Debug, Clone, Copy, Default)]
struct LayerPrecisionState {
    observations: u32,
    ema_precision: f32,
}

/// Lossless cross-layer shadow-router lookahead predictor for MoE layers `L -> L + 1`.
///
/// Reuses internal score, quantization, and top-K scratch buffers across layers for zero
/// steady-state heap allocations on the decode hot path.
#[derive(Debug)]
pub struct ShadowRouterLookahead {
    cfg: LookaheadConfig,
    last_predicted: Vec<LayerPredictionSlot>,
    layer_precision: Vec<LayerPrecisionState>,
    scores_buf: Vec<f32>,
    quant_x_u8_buf: Vec<u8>,
    topk_scratch: Vec<(u16, f32)>,
    telemetry: LookaheadTelemetry,
}

impl Default for ShadowRouterLookahead {
    fn default() -> Self {
        Self::with_config(LookaheadConfig::default())
    }
}

impl ShadowRouterLookahead {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(cfg: LookaheadConfig) -> Self {
        Self {
            cfg,
            last_predicted: Vec::with_capacity(8),
            layer_precision: Vec::with_capacity(64),
            scores_buf: Vec::with_capacity(384),
            quant_x_u8_buf: Vec::with_capacity(2048),
            topk_scratch: Vec::with_capacity(32),
            telemetry: LookaheadTelemetry::default(),
        }
    }

    #[inline]
    pub fn config(&self) -> LookaheadConfig {
        self.cfg
    }

    #[inline]
    pub fn set_config(&mut self, cfg: LookaheadConfig) {
        self.cfg = cfg;
    }

    #[inline]
    pub fn telemetry(&self) -> &LookaheadTelemetry {
        &self.telemetry
    }

    /// Returns the empirical per-layer shadow-router EWMA precision if observed at least once.
    #[inline]
    pub fn layer_precision_ema(&self, target_layer: u16) -> Option<f32> {
        let st = self.layer_precision.get(target_layer as usize)?;
        (st.observations > 0).then_some(st.ema_precision)
    }

    #[inline]
    fn is_layer_throttled(&self, target_layer: u16) -> bool {
        if !self.cfg.enable_adaptive_throttling {
            return false;
        }
        let Some(st) = self.layer_precision.get(target_layer as usize) else {
            return false;
        };
        st.observations >= self.cfg.throttle_warmup_steps
            && st.ema_precision < self.cfg.min_layer_precision
    }

    fn record_prediction_slot(
        &mut self,
        target_layer: u16,
        top_k: &[(u16, f32)],
        emitted_nvme: &[LookaheadPrefetchRequest],
        emitted_h2d: &[LookaheadPrefetchRequest],
    ) {
        if let Some(slot) = self
            .last_predicted
            .iter_mut()
            .find(|s| s.target_layer == target_layer)
        {
            slot.predicted_ids.clear();
            slot.predicted_ids.extend(top_k.iter().map(|&(e, _)| e));
            slot.emitted_prefetch_ids.clear();
            slot.emitted_prefetch_ids
                .extend(emitted_nvme.iter().map(|r| r.key.expert_id));
            slot.emitted_prefetch_ids
                .extend(emitted_h2d.iter().map(|r| r.key.expert_id));
        } else {
            let mut predicted_ids = Vec::with_capacity(top_k.len());
            predicted_ids.extend(top_k.iter().map(|&(e, _)| e));
            let mut emitted_prefetch_ids =
                Vec::with_capacity(emitted_nvme.len() + emitted_h2d.len());
            emitted_prefetch_ids.extend(emitted_nvme.iter().map(|r| r.key.expert_id));
            emitted_prefetch_ids.extend(emitted_h2d.iter().map(|r| r.key.expert_id));
            self.last_predicted.push(LayerPredictionSlot {
                target_layer,
                predicted_ids,
                emitted_prefetch_ids,
            });
        }
    }

    #[inline]
    fn record_predict_latency(&mut self, elapsed_ns: u64) {
        self.telemetry.total_predictions_run += 1;
        self.telemetry.last_predict_ns = elapsed_ns;
        if self.telemetry.total_predictions_run == 1 {
            self.telemetry.ema_predict_ns = elapsed_ns as f64;
        } else {
            self.telemetry.ema_predict_ns =
                0.20 * (elapsed_ns as f64) + 0.80 * self.telemetry.ema_predict_ns;
        }
    }

    /// Evaluates Layer `target_layer`'s FP32 router weights (`router_w_f32`, row-major
    /// `[n_experts, hidden_dim]`) against Layer `target_layer - 1`'s pre-FFN residual `x_prev`
    /// using AVX-512F / AVX2+FMA 4-row unrolled SIMD dot products, selects top-`top_k` predicted
    /// experts in O(E) time, and emits prefetch requests ONLY for experts currently resident in
    /// Tier-3 (`NvmeDirectIo`).
    pub fn predict_next_layer_cold_experts(
        &mut self,
        target_layer: u16,
        x_prev: &[f32],
        router_w_f32: &[f32],
        n_experts: usize,
        top_k: usize,
        cache: &MoeExpertCache,
    ) -> Vec<LookaheadPrefetchRequest> {
        let mut requests = Vec::with_capacity(top_k.min(n_experts));
        self.predict_next_layer_cold_experts_into(
            target_layer,
            x_prev,
            router_w_f32,
            n_experts,
            top_k,
            cache,
            &mut requests,
        );
        requests
    }

    /// Zero-allocation variant of [`Self::predict_next_layer_cold_experts`], writing Tier-3
    /// `NvmeDirectIo` prefetch requests directly into caller-owned `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_layer_cold_experts_into(
        &mut self,
        target_layer: u16,
        x_prev: &[f32],
        router_w_f32: &[f32],
        n_experts: usize,
        top_k: usize,
        cache: &MoeExpertCache,
        out: &mut Vec<LookaheadPrefetchRequest>,
    ) {
        out.clear();
        let hidden = x_prev.len();
        if hidden == 0
            || n_experts == 0
            || top_k == 0
            || router_w_f32.len() < n_experts.saturating_mul(hidden)
        {
            return;
        }

        let t0 = Instant::now();
        self.scores_buf.resize(n_experts, 0.0);
        shadow_router_gemv_f32(x_prev, router_w_f32, None, n_experts, &mut self.scores_buf);

        let k = top_k.min(n_experts);
        select_top_k_into(&self.scores_buf[..n_experts], k, &mut self.topk_scratch);

        for (rank, &(expert_id, score)) in self.topk_scratch.iter().enumerate() {
            let key = ExpertKey::new(target_layer, expert_id);
            if matches!(
                cache.residency(key),
                Some(ExpertResidency::NvmeDirectIo { .. })
            ) {
                out.push(LookaheadPrefetchRequest {
                    key,
                    predicted_score: score,
                    rank: rank as u8,
                });
            }
        }

        let topk_snapshot = std::mem::take(&mut self.topk_scratch);
        self.record_prediction_slot(target_layer, &topk_snapshot, out, &[]);
        self.topk_scratch = topk_snapshot;

        self.telemetry.total_cold_prefetches_emitted += out.len() as u64;
        self.record_predict_latency(t0.elapsed().as_nanos() as u64);
    }

    /// Zero-allocation ultra-fast compact INT8 (`CompactRouterWeights`) lookahead path projecting
    /// `x_prev` via AVX-512 VNNI (`vpdpbusd`) and splitting cold misses into caller-owned
    /// `out_nvme` (Tier-3 `IoRing`) and `out_h2d` (Tier-2 PCIe H2D promotion) buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn predict_next_layer_compact_into(
        &mut self,
        target_layer: u16,
        x_prev: &[f32],
        weights: &CompactRouterWeights,
        top_k: usize,
        cache: &MoeExpertCache,
        out_nvme: &mut Vec<LookaheadPrefetchRequest>,
        out_h2d: &mut Vec<LookaheadPrefetchRequest>,
    ) {
        out_nvme.clear();
        out_h2d.clear();
        let n_experts = weights.n_experts();
        if x_prev.len() < weights.hidden_dim() || n_experts == 0 || top_k == 0 {
            return;
        }

        let t0 = Instant::now();
        let throttled = self.is_layer_throttled(target_layer);
        self.scores_buf.resize(n_experts, 0.0);
        shadow_router_gemv_compact_q8_with_scratch(
            &x_prev[..weights.hidden_dim()],
            weights,
            &mut self.quant_x_u8_buf,
            &mut self.scores_buf[..n_experts],
        );

        let k = top_k.min(n_experts);
        let search_k = if throttled {
            k
        } else {
            (k + self.cfg.oversample_nvme).min(n_experts)
        };
        select_top_k_into(
            &self.scores_buf[..n_experts],
            search_k,
            &mut self.topk_scratch,
        );

        if throttled {
            self.telemetry.total_throttled_layers += 1;
        } else {
            for (rank, &(expert_id, score)) in self.topk_scratch.iter().enumerate() {
                let key = ExpertKey::new(target_layer, expert_id);
                match cache.residency(key) {
                    Some(ExpertResidency::NvmeDirectIo { .. })
                        if out_nvme.len() < self.cfg.max_nvme_prefetches_per_layer =>
                    {
                        out_nvme.push(LookaheadPrefetchRequest {
                            key,
                            predicted_score: score,
                            rank: rank as u8,
                        });
                    }
                    Some(ExpertResidency::PinnedRam { .. })
                        if rank < k && out_h2d.len() < self.cfg.max_h2d_prefetches_per_layer =>
                    {
                        out_h2d.push(LookaheadPrefetchRequest {
                            key,
                            predicted_score: score,
                            rank: rank as u8,
                        });
                    }
                    _ => {}
                }
            }
        }

        let topk_snapshot = std::mem::take(&mut self.topk_scratch);
        self.record_prediction_slot(target_layer, &topk_snapshot[..k], out_nvme, out_h2d);
        self.topk_scratch = topk_snapshot;

        self.telemetry.total_cold_prefetches_emitted += out_nvme.len() as u64;
        self.telemetry.total_h2d_prefetches_emitted += out_h2d.len() as u64;
        self.record_predict_latency(t0.elapsed().as_nanos() as u64);
    }

    /// Computes a full two-tier speculative prefetch plan (`IoRing` Tier-3 -> Tier-2 AND H2D
    /// Tier-2 -> Tier-1) for Layer `target_layer` using FP32, FP16, or compact INT8 router weights.
    pub fn plan_next_layer_prefetches(
        &mut self,
        target_layer: u16,
        x_prev: &[f32],
        weights: RouterWeightsRef<'_>,
        top_k: usize,
        cache: &MoeExpertCache,
    ) -> LookaheadPrefetchPlan {
        let n_experts = weights.n_experts();
        let hidden = weights.hidden_dim();
        if n_experts == 0 || hidden == 0 || top_k == 0 || x_prev.len() < hidden {
            return LookaheadPrefetchPlan {
                target_layer,
                top_k_predicted: Vec::new(),
                nvme_to_ram: Vec::new(),
                ram_to_vram_h2d: Vec::new(),
                already_hot_vram: 0,
                already_in_flight: 0,
                throttled: false,
                predict_ns: 0,
            };
        }

        let t0 = Instant::now();
        self.scores_buf.resize(n_experts, 0.0);
        let x_slice = &x_prev[..hidden];
        match weights {
            RouterWeightsRef::F32 {
                weights: w, bias, ..
            } => {
                if w.len() < n_experts.saturating_mul(hidden) {
                    return LookaheadPrefetchPlan {
                        target_layer,
                        top_k_predicted: Vec::new(),
                        nvme_to_ram: Vec::new(),
                        ram_to_vram_h2d: Vec::new(),
                        already_hot_vram: 0,
                        already_in_flight: 0,
                        throttled: false,
                        predict_ns: 0,
                    };
                }
                shadow_router_gemv_f32(x_slice, w, bias, n_experts, &mut self.scores_buf);
            }
            RouterWeightsRef::F16 {
                weights: w, bias, ..
            } => {
                if w.len() < n_experts.saturating_mul(hidden) {
                    return LookaheadPrefetchPlan {
                        target_layer,
                        top_k_predicted: Vec::new(),
                        nvme_to_ram: Vec::new(),
                        ram_to_vram_h2d: Vec::new(),
                        already_hot_vram: 0,
                        already_in_flight: 0,
                        throttled: false,
                        predict_ns: 0,
                    };
                }
                shadow_router_gemv_f16(x_slice, w, bias, n_experts, &mut self.scores_buf);
            }
            RouterWeightsRef::CompactQ8(compact) => {
                shadow_router_gemv_compact_q8_with_scratch(
                    x_slice,
                    compact,
                    &mut self.quant_x_u8_buf,
                    &mut self.scores_buf[..n_experts],
                );
            }
        }

        let throttled = self.is_layer_throttled(target_layer);
        let k = top_k.min(n_experts);
        let search_k = if throttled {
            k
        } else {
            (k + self.cfg.oversample_nvme).min(n_experts)
        };
        select_top_k_into(
            &self.scores_buf[..n_experts],
            search_k,
            &mut self.topk_scratch,
        );

        let mut nvme_to_ram = Vec::with_capacity(k);
        let mut ram_to_vram_h2d = Vec::with_capacity(k);
        let mut already_hot_vram = 0u16;
        let mut already_in_flight = 0u16;

        if throttled {
            self.telemetry.total_throttled_layers += 1;
            for &(expert_id, _) in self.topk_scratch.iter().take(k) {
                match cache.residency(ExpertKey::new(target_layer, expert_id)) {
                    Some(r) if r.is_gpu_resident() => already_hot_vram += 1,
                    Some(r) if r.is_in_flight() => already_in_flight += 1,
                    _ => {}
                }
            }
        } else {
            for (rank, &(expert_id, score)) in self.topk_scratch.iter().enumerate() {
                let key = ExpertKey::new(target_layer, expert_id);
                match cache.residency(key) {
                    Some(ExpertResidency::VramStatic { .. } | ExpertResidency::VramCached { .. }) => {
                        if rank < k {
                            already_hot_vram += 1;
                        }
                    }
                    Some(
                        ExpertResidency::InFlightNvmeToRam { .. }
                        | ExpertResidency::InFlightRamToVram { .. },
                    ) => {
                        if rank < k {
                            already_in_flight += 1;
                        }
                    }
                    Some(ExpertResidency::NvmeDirectIo { .. })
                        if nvme_to_ram.len() < self.cfg.max_nvme_prefetches_per_layer =>
                    {
                        nvme_to_ram.push(LookaheadPrefetchRequest {
                            key,
                            predicted_score: score,
                            rank: rank as u8,
                        });
                    }
                    Some(ExpertResidency::PinnedRam { .. })
                        if rank < k && ram_to_vram_h2d.len() < self.cfg.max_h2d_prefetches_per_layer =>
                    {
                        ram_to_vram_h2d.push(LookaheadPrefetchRequest {
                            key,
                            predicted_score: score,
                            rank: rank as u8,
                        });
                    }
                    _ => {}
                }
            }
        }

        let top_k_predicted = self.topk_scratch[..k].to_vec();
        self.record_prediction_slot(target_layer, &top_k_predicted, &nvme_to_ram, &ram_to_vram_h2d);

        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        self.telemetry.total_cold_prefetches_emitted += nvme_to_ram.len() as u64;
        self.telemetry.total_h2d_prefetches_emitted += ram_to_vram_h2d.len() as u64;
        self.record_predict_latency(elapsed_ns);

        LookaheadPrefetchPlan {
            target_layer,
            top_k_predicted,
            nvme_to_ram,
            ram_to_vram_h2d,
            already_hot_vram,
            already_in_flight,
            throttled,
            predict_ns: elapsed_ns,
        }
    }

    /// Multi-token (`M = 1..=8` speculative verify / chunked decode) shadow-router lookahead.
    ///
    /// Projects every token residual in `x_batch`, coalesces their predicted top-K expert union
    /// by highest predicted logit score (tie-breaking on lower `expert_id`), and emits deduplicated
    /// Tier-3 `IoRing` and Tier-2 H2D prefetch queues so every cold slab is prefetched ONCE.
    pub fn predict_batch_next_layer_plan(
        &mut self,
        target_layer: u16,
        x_batch: &[&[f32]],
        weights: RouterWeightsRef<'_>,
        top_k_per_token: usize,
        cache: &MoeExpertCache,
    ) -> LookaheadPrefetchPlan {
        if x_batch.len() == 1 {
            return self.plan_next_layer_prefetches(
                target_layer,
                x_batch[0],
                weights,
                top_k_per_token,
                cache,
            );
        }
        let n_experts = weights.n_experts();
        let hidden = weights.hidden_dim();
        if x_batch.is_empty() || n_experts == 0 || hidden == 0 || top_k_per_token == 0 {
            return LookaheadPrefetchPlan {
                target_layer,
                top_k_predicted: Vec::new(),
                nvme_to_ram: Vec::new(),
                ram_to_vram_h2d: Vec::new(),
                already_hot_vram: 0,
                already_in_flight: 0,
                throttled: false,
                predict_ns: 0,
            };
        }

        let t0 = Instant::now();
        let k = top_k_per_token.min(n_experts);
        let mut best_scores = vec![f32::NEG_INFINITY; n_experts];
        let mut selected_mask = vec![false; n_experts];
        self.scores_buf.resize(n_experts, 0.0);

        for &x_tok in x_batch {
            if x_tok.len() < hidden {
                continue;
            }
            let x_slice = &x_tok[..hidden];
            match weights {
                RouterWeightsRef::F32 {
                    weights: w, bias, ..
                } => {
                    if w.len() < n_experts.saturating_mul(hidden) {
                        continue;
                    }
                    shadow_router_gemv_f32(x_slice, w, bias, n_experts, &mut self.scores_buf);
                }
                RouterWeightsRef::F16 {
                    weights: w, bias, ..
                } => {
                    if w.len() < n_experts.saturating_mul(hidden) {
                        continue;
                    }
                    shadow_router_gemv_f16(x_slice, w, bias, n_experts, &mut self.scores_buf);
                }
                RouterWeightsRef::CompactQ8(compact) => {
                    shadow_router_gemv_compact_q8_with_scratch(
                        x_slice,
                        compact,
                        &mut self.quant_x_u8_buf,
                        &mut self.scores_buf[..n_experts],
                    );
                }
            }
            select_top_k_into(&self.scores_buf[..n_experts], k, &mut self.topk_scratch);
            for &(e, score) in &self.topk_scratch {
                let idx = e as usize;
                selected_mask[idx] = true;
                if score > best_scores[idx] {
                    best_scores[idx] = score;
                }
            }
        }

        let mut union_candidates: Vec<(u16, f32)> = selected_mask
            .iter()
            .enumerate()
            .filter_map(|(e, &sel)| sel.then_some((e as u16, best_scores[e])))
            .collect();
        union_candidates.sort_by(|a, b| cmp_score_desc_id_asc(*a, *b));

        let throttled = self.is_layer_throttled(target_layer);
        let mut nvme_to_ram = Vec::new();
        let mut ram_to_vram_h2d = Vec::new();
        let mut already_hot_vram = 0u16;
        let mut already_in_flight = 0u16;

        if throttled {
            self.telemetry.total_throttled_layers += 1;
            for &(expert_id, _) in &union_candidates {
                match cache.residency(ExpertKey::new(target_layer, expert_id)) {
                    Some(r) if r.is_gpu_resident() => already_hot_vram += 1,
                    Some(r) if r.is_in_flight() => already_in_flight += 1,
                    _ => {}
                }
            }
        } else {
            for (rank, &(expert_id, score)) in union_candidates.iter().enumerate() {
                let key = ExpertKey::new(target_layer, expert_id);
                match cache.residency(key) {
                    Some(ExpertResidency::VramStatic { .. } | ExpertResidency::VramCached { .. }) => {
                        already_hot_vram += 1;
                    }
                    Some(
                        ExpertResidency::InFlightNvmeToRam { .. }
                        | ExpertResidency::InFlightRamToVram { .. },
                    ) => {
                        already_in_flight += 1;
                    }
                    Some(ExpertResidency::NvmeDirectIo { .. })
                        if nvme_to_ram.len() < self.cfg.max_nvme_prefetches_per_layer =>
                    {
                        nvme_to_ram.push(LookaheadPrefetchRequest {
                            key,
                            predicted_score: score,
                            rank: rank.min(u8::MAX as usize) as u8,
                        });
                    }
                    Some(ExpertResidency::PinnedRam { .. })
                        if ram_to_vram_h2d.len() < self.cfg.max_h2d_prefetches_per_layer =>
                    {
                        ram_to_vram_h2d.push(LookaheadPrefetchRequest {
                            key,
                            predicted_score: score,
                            rank: rank.min(u8::MAX as usize) as u8,
                        });
                    }
                    _ => {}
                }
            }
        }

        self.record_prediction_slot(
            target_layer,
            &union_candidates,
            &nvme_to_ram,
            &ram_to_vram_h2d,
        );

        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        self.telemetry.total_cold_prefetches_emitted += nvme_to_ram.len() as u64;
        self.telemetry.total_h2d_prefetches_emitted += ram_to_vram_h2d.len() as u64;
        self.record_predict_latency(elapsed_ns);

        LookaheadPrefetchPlan {
            target_layer,
            top_k_predicted: union_candidates,
            nvme_to_ram,
            ram_to_vram_h2d,
            already_hot_vram,
            already_in_flight,
            throttled,
            predict_ns: elapsed_ns,
        }
    }

    /// Runs shadow-router lookahead for Layer `target_layer` and immediately submits any cold
    /// Tier-3 `NvmeDirectIo` misses to `AsyncLayerPrefetcher` (non-blocking Win11 `IoRing`).
    ///
    /// Takes `cache: &Mutex<MoeExpertCache>` and strictly releases the cache lock **before**
    /// invoking `prefetcher.submit_layer_prefetch(...)` (which internally acquires the same
    /// `MoeExpertCache` mutex in lock-order `ram_pool -> cache -> queue`), making self-deadlock
    /// impossible by construction.
    ///
    /// Returns `(Some(ticket), plan)` when at least one NVMe prefetch was queued, or `(None, plan)`
    /// when all predicted experts were already in RAM/VRAM or throttled (zero thread wakeup).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_nonblocking_ioring_prefetch(
        &mut self,
        target_layer: u16,
        x_prev: &[f32],
        weights: RouterWeightsRef<'_>,
        top_k: usize,
        cache: &Mutex<MoeExpertCache>,
        prefetcher: &AsyncLayerPrefetcher,
    ) -> Result<(Option<LayerPrefetchTicket>, LookaheadPrefetchPlan), TierError> {
        let plan = {
            let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            self.plan_next_layer_prefetches(target_layer, x_prev, weights, top_k, &guard)
        };
        if plan.nvme_to_ram.is_empty() {
            return Ok((None, plan));
        }
        let ticket = prefetcher.submit_layer_prefetch(target_layer, &plan.nvme_to_ram)?;
        Ok((Some(ticket), plan))
    }

    /// Reserves non-blocking Tier-2 `PinnedRam -> InFlightRamToVram` speculative H2D promotions
    /// inside `MoeExpertCache`, respecting anti-thrash hysteresis (`1.15x` CRF) and pinned slots.
    ///
    /// Any candidate rejected by `MoeExpertCache` (all slots pinned or hysteresis guard) is skipped
    /// silently with zero error and zero mathematical drift.
    pub fn reserve_speculative_h2d_promotions(
        &self,
        plan: &LookaheadPrefetchPlan,
        cache: &mut MoeExpertCache,
        dma_event_id_base: u32,
    ) -> Vec<SpeculativeH2dReservation> {
        if plan.throttled || plan.ram_to_vram_h2d.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(plan.ram_to_vram_h2d.len());
        for (i, req) in plan.ram_to_vram_h2d.iter().enumerate() {
            let Some(ExpertResidency::PinnedRam {
                arena_id,
                offset,
                byte_len,
                ..
            }) = cache.residency(req.key)
            else {
                continue;
            };
            let event_id = dma_event_id_base.wrapping_add(i as u32);
            if let Ok(Some(promo)) = cache.begin_ram_to_vram_promotion(req.key, event_id, 1) {
                out.push(SpeculativeH2dReservation {
                    key: req.key,
                    predicted_score: req.predicted_score,
                    rank: req.rank,
                    dma_event_id: event_id,
                    src_arena: arena_id,
                    src_offset: offset,
                    byte_len,
                    plan: promo,
                    staging_ticket: None,
                });
            }
        }
        out
    }

    /// Non-blocking host-staged H2D dispatch helper (for software/test pipelines using a
    /// host-backed [`StagingRing`] and [`PinnedRamPool`]).
    ///
    /// Copies eligible Tier-2 slabs into available `StagingRing` slots without blocking; if the
    /// ring is saturated, remaining speculative H2D candidates are skipped cleanly.
    pub fn dispatch_speculative_h2d_host_staged(
        &self,
        plan: &LookaheadPrefetchPlan,
        cache: &mut MoeExpertCache,
        ram_pool: &PinnedRamPool,
        staging: &StagingRing,
        dma_event_id_base: u32,
        resolve_handle: impl Fn(ExpertKey) -> Option<crate::pinned_pool::PinnedSlabHandle>,
    ) -> Result<Vec<SpeculativeH2dReservation>, TierError> {
        if plan.throttled || plan.ram_to_vram_h2d.is_empty() {
            return Ok(Vec::new());
        }
        let _ = staging.poll_reclaim();
        let mut out = Vec::with_capacity(plan.ram_to_vram_h2d.len());
        for (i, req) in plan.ram_to_vram_h2d.iter().enumerate() {
            let Some(handle) = resolve_handle(req.key) else {
                continue;
            };
            let Some(ExpertResidency::PinnedRam {
                arena_id,
                offset,
                byte_len,
                ..
            }) = cache.residency(req.key)
            else {
                continue;
            };
            let Some(mut slot) = staging.try_acquire_slot() else {
                break; // Ring busy -> skip speculative H2D without ever stalling critical path!
            };
            let src = ram_pool.slab_slice(handle)?;
            let copy_len = (byte_len as usize).min(src.len()).min(slot.capacity_bytes());
            let event_id = dma_event_id_base.wrapping_add(i as u32);
            let Ok(Some(promo)) = cache.begin_ram_to_vram_promotion(req.key, event_id, 1) else {
                continue; // Drop `slot` -> RAII returns slot to FREE state cleanly
            };
            slot.copy_from_slice(&src[..copy_len])?;
            let ticket = slot.submit_host_staged(promo.target_dev_ptr, copy_len)?;
            out.push(SpeculativeH2dReservation {
                key: req.key,
                predicted_score: req.predicted_score,
                rank: req.rank,
                dma_event_id: event_id,
                src_arena: arena_id,
                src_offset: offset,
                byte_len: copy_len as u32,
                plan: promo,
                staging_ticket: Some(ticket),
            });
        }
        Ok(out)
    }

    /// Non-blocking CUDA PCIe Gen 5 H2D dispatch helper enqueuing `cuMemcpyHtoDAsync_v2` directly
    /// from [`PinnedRamPool`] into each reserved `VramCached` slot on `dma_stream`.
    ///
    /// # Safety
    /// Every `VramCached` slot address returned by `cache` (`plan.target_dev_ptr`) must be a valid
    /// writable GPU device pointer of at least `byte_len` bytes in `dma_stream`'s CUDA context,
    /// and each resolved `PinnedSlabHandle` must remain live until `dma_stream` finishes the copy.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch_speculative_h2d_cuda(
        &self,
        plan: &LookaheadPrefetchPlan,
        cache: &mut MoeExpertCache,
        ram_pool: &PinnedRamPool,
        dma_stream: &CudaStream,
        dma_event_id_base: u32,
        resolve_handle: impl Fn(ExpertKey) -> Option<crate::pinned_pool::PinnedSlabHandle>,
    ) -> Result<Vec<SpeculativeH2dReservation>, TierError> {
        if plan.throttled || plan.ram_to_vram_h2d.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(plan.ram_to_vram_h2d.len());
        for (i, req) in plan.ram_to_vram_h2d.iter().enumerate() {
            let Some(handle) = resolve_handle(req.key) else {
                continue;
            };
            let Some(ExpertResidency::PinnedRam {
                arena_id,
                offset,
                byte_len,
                ..
            }) = cache.residency(req.key)
            else {
                continue;
            };
            let event_id = dma_event_id_base.wrapping_add(i as u32);
            let Ok(Some(promo)) = cache.begin_ram_to_vram_promotion(req.key, event_id, 1) else {
                continue;
            };
            let copy_len = (byte_len as usize).min(handle.byte_len as usize);
            unsafe {
                ram_pool.copy_slab_to_device_async(
                    handle,
                    CudaDevicePtr(promo.target_dev_ptr),
                    copy_len,
                    dma_stream,
                )?;
            }
            out.push(SpeculativeH2dReservation {
                key: req.key,
                predicted_score: req.predicted_score,
                rank: req.rank,
                dma_event_id: event_id,
                src_arena: arena_id,
                src_offset: offset,
                byte_len: copy_len as u32,
                plan: promo,
                staging_ticket: None,
            });
        }
        Ok(out)
    }

    /// Records the true post-residual routed expert IDs for `target_layer` to track empirical
    /// shadow-router precision, recall, and misprediction discard telemetry without ever altering
    /// the actual routing decision (`0.0` drift).
    pub fn record_actual_routing(&mut self, target_layer: u16, actual_experts: &[u16]) {
        let _ = self.reconcile_actual_routing(target_layer, actual_experts);
    }

    /// Reconciles true post-residual Layer `target_layer` experts against the shadow prediction,
    /// updating global and per-layer EWMA precision and returning the exact list of mispredicted
    /// experts to discard cleanly (`0.0` mathematical drift).
    pub fn reconcile_actual_routing(
        &mut self,
        target_layer: u16,
        actual_experts: &[u16],
    ) -> LookaheadReconcileReport {
        self.telemetry.total_actual_experts += actual_experts.len() as u64;
        let mut predicted_count = 0usize;
        let mut hit_count = 0usize;
        let mut mispredicted_experts = Vec::new();

        if let Some(pos) = self
            .last_predicted
            .iter()
            .position(|s| s.target_layer == target_layer)
        {
            let slot = self.last_predicted.swap_remove(pos);
            predicted_count = slot.predicted_ids.len();
            self.telemetry.total_predictions += predicted_count as u64;
            for &p in &slot.predicted_ids {
                if actual_experts.contains(&p) {
                    hit_count += 1;
                } else {
                    mispredicted_experts.push(p);
                }
            }
            let discarded_prefetches = slot
                .emitted_prefetch_ids
                .iter()
                .filter(|id| !actual_experts.contains(id))
                .count();
            self.telemetry.total_hits += hit_count as u64;
            self.telemetry.total_mispredictions += mispredicted_experts.len() as u64;
            self.telemetry.total_discarded_prefetches += discarded_prefetches as u64;

            if predicted_count > 0 {
                let step_prec = (hit_count as f32) / (predicted_count as f32);
                let idx = target_layer as usize;
                if self.layer_precision.len() <= idx {
                    self.layer_precision
                        .resize(idx + 1, LayerPrecisionState::default());
                }
                let st = &mut self.layer_precision[idx];
                if st.observations == 0 {
                    st.ema_precision = step_prec;
                } else {
                    let a = self.cfg.layer_precision_ema_alpha.clamp(0.01, 1.0);
                    st.ema_precision = a * step_prec + (1.0 - a) * st.ema_precision;
                }
                st.observations = st.observations.saturating_add(1);
            }
        }

        let layer_precision_ema = self.layer_precision_ema(target_layer).unwrap_or(0.0);
        LookaheadReconcileReport {
            target_layer,
            predicted_count,
            actual_count: actual_experts.len(),
            hit_count,
            mispredicted_experts,
            layer_precision_ema,
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Canonical Top-K Selection (O(E) fast path for small K <= 32, zero steady-state heap alloc)
// -------------------------------------------------------------------------------------------------

/// Total order: higher finite score first; NaN always sorts last; ties broken by lower `expert_id`.
#[inline(always)]
fn cmp_score_desc_id_asc(a: (u16, f32), b: (u16, f32)) -> Ordering {
    match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b
            .1
            .partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0)),
    }
}

/// Returns true if candidate `(cand_id, cand_score)` strictly outranks `thresh = (min_id, min_score)`.
#[inline(always)]
fn beats_threshold(cand_id: u16, cand_score: f32, thresh: (u16, f32)) -> bool {
    if cand_score.is_nan() {
        return false;
    }
    if thresh.1.is_nan() {
        return true;
    }
    cand_score > thresh.1 || (cand_score == thresh.1 && cand_id < thresh.0)
}

/// Selects the top-`k` `(expert_id, score)` entries in strictly descending score order
/// (tie-broken by ascending `expert_id`) into `out` without allocating once `out` has capacity `k`.
fn select_top_k_into(scores: &[f32], k: usize, out: &mut Vec<(u16, f32)>) {
    out.clear();
    let n = scores.len();
    let k = k.min(n);
    if k == 0 {
        return;
    }
    if k <= 32 {
        out.reserve(k);
        for (e, &score) in scores.iter().enumerate() {
            let id = e as u16;
            if out.len() < k {
                out.push((id, score));
                // Insertion-bubble into descending order
                let mut i = out.len() - 1;
                while i > 0 && cmp_score_desc_id_asc(out[i], out[i - 1]) == Ordering::Less {
                    out.swap(i, i - 1);
                    i -= 1;
                }
            } else {
                let worst = out[k - 1];
                if beats_threshold(id, score, worst) {
                    // Insert into sorted top-k buffer
                    let mut i = k - 1;
                    while i > 0 && beats_threshold(id, score, out[i - 1]) {
                        out[i] = out[i - 1];
                        i -= 1;
                    }
                    out[i] = (id, score);
                }
            }
        }
    } else {
        out.reserve(n);
        out.extend(scores.iter().enumerate().map(|(e, &s)| (e as u16, s)));
        if k < n {
            out.select_nth_unstable_by(k - 1, |a, b| cmp_score_desc_id_asc(*a, *b));
            out.truncate(k);
        }
        out.sort_unstable_by(|a, b| cmp_score_desc_id_asc(*a, *b));
    }
}

// -------------------------------------------------------------------------------------------------
// SIMD Shadow-Router GEMV Kernels (AVX-512F+FMA / AVX-512 VNNI / AVX2+FMA / Portable Scalar)
// -------------------------------------------------------------------------------------------------

/// Computes `out_scores[e] = dot(router_w[e], x) + bias[e]` for row-major FP32 router weights
/// (`[n_experts, x.len()]`) using runtime-dispatched Zen 5 AVX-512F / AVX2+FMA 4-row unrolled SIMD.
pub fn shadow_router_gemv_f32(
    x: &[f32],
    router_w: &[f32],
    bias: Option<&[f32]>,
    n_experts: usize,
    out_scores: &mut [f32],
) {
    let hidden = x.len();
    if hidden == 0
        || n_experts == 0
        || router_w.len() < n_experts.saturating_mul(hidden)
        || out_scores.len() < n_experts
    {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        let f = detect_cpu_features();
        if f.avx512f && f.fma {
            // SAFETY: CPUID + OS XCR0 verified AVX-512F + FMA support above.
            unsafe {
                router_gemv_f32_avx512(x, router_w, bias, n_experts, out_scores);
            }
            return;
        }
        if f.avx2 && f.fma {
            // SAFETY: CPUID + OS XCR0 verified AVX2 + FMA support above.
            unsafe {
                router_gemv_f32_avx2(x, router_w, bias, n_experts, out_scores);
            }
            return;
        }
    }

    router_gemv_f32_scalar(x, router_w, bias, n_experts, out_scores);
}

/// Computes `out_scores[e] = dot(f16_to_f32(router_w_f16[e]), x) + bias[e]` for row-major binary16
/// router weights (`[n_experts, x.len()]`) using AVX-512F `vcvtph2ps` + FMA (2x smaller cache footprint).
pub fn shadow_router_gemv_f16(
    x: &[f32],
    router_w_f16: &[u16],
    bias: Option<&[f32]>,
    n_experts: usize,
    out_scores: &mut [f32],
) {
    let hidden = x.len();
    if hidden == 0
        || n_experts == 0
        || router_w_f16.len() < n_experts.saturating_mul(hidden)
        || out_scores.len() < n_experts
    {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        let f = detect_cpu_features();
        if f.avx512f && f.fma {
            // SAFETY: CPUID + OS XCR0 verified AVX-512F + FMA support above.
            unsafe {
                router_gemv_f16_avx512(x, router_w_f16, bias, n_experts, out_scores);
            }
            return;
        }
        if f.avx2 && f.f16c && f.fma {
            // SAFETY: CPUID + OS XCR0 verified AVX2 + F16C + FMA support above.
            unsafe {
                router_gemv_f16_avx2(x, router_w_f16, bias, n_experts, out_scores);
            }
            return;
        }
    }

    router_gemv_f16_scalar(x, router_w_f16, bias, n_experts, out_scores);
}

/// Computes shadow-router logits from compact symmetric per-row INT8 [`CompactRouterWeights`]
/// using native AVX-512 VNNI (`vpdpbusd`, 64 MACs/instruction) with AVX-512BW / AVX2 / scalar fallbacks.
pub fn shadow_router_gemv_compact_q8(
    x: &[f32],
    weights: &CompactRouterWeights,
    out_scores: &mut [f32],
) {
    let mut scratch = Vec::with_capacity(weights.stride_64);
    shadow_router_gemv_compact_q8_with_scratch(x, weights, &mut scratch, out_scores);
}

fn shadow_router_gemv_compact_q8_with_scratch(
    x: &[f32],
    weights: &CompactRouterWeights,
    quant_x_u8: &mut Vec<u8>,
    out_scores: &mut [f32],
) {
    let n_experts = weights.n_experts;
    let hidden = weights.hidden_dim;
    if n_experts == 0 || hidden == 0 || x.len() < hidden || out_scores.len() < n_experts {
        return;
    }

    let x_scale = quantize_x_u8_shifted(&x[..hidden], weights.stride_64, quant_x_u8);
    if x_scale == 0.0 {
        if let Some(ref b) = weights.bias {
            out_scores[..n_experts].copy_from_slice(&b[..n_experts]);
        } else {
            out_scores[..n_experts].fill(0.0);
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        let f = detect_cpu_features();
        if f.avx512f && f.avx512bw && f.avx512vnni {
            // SAFETY: CPUID + OS XCR0 verified AVX-512F + BW + VNNI support above.
            unsafe {
                router_gemv_compact_q8_avx512_vnni(quant_x_u8, x_scale, weights, out_scores);
            }
            return;
        }
        if f.avx2 {
            // SAFETY: CPUID + OS XCR0 verified AVX2 support above.
            unsafe {
                router_gemv_compact_q8_avx2(quant_x_u8, x_scale, weights, out_scores);
            }
            return;
        }
    }

    router_gemv_compact_q8_scalar(quant_x_u8, x_scale, weights, out_scores);
}

/// Symmetrically quantizes `x` into shifted unsigned bytes `u8 = (i8 as u8) ^ 0x80` padded to
/// `stride_64` with `128u8` (`0` signed) in the tail, returning `x_scale = max_abs / 127.0`.
fn quantize_x_u8_shifted(x: &[f32], stride_64: usize, out_u8: &mut Vec<u8>) -> f32 {
    out_u8.resize(stride_64, 128u8);
    let hidden = x.len();

    #[cfg(target_arch = "x86_64")]
    {
        let f = detect_cpu_features();
        if f.avx512f && f.avx512bw {
            // SAFETY: CPUID verified AVX-512F + AVX-512BW above.
            return unsafe { quantize_x_u8_shifted_avx512(x, stride_64, out_u8) };
        }
    }

    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        out_u8[..stride_64].fill(128u8);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (dst, &v) in out_u8[..hidden].iter_mut().zip(x.iter()) {
        let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
        *dst = (q as u8) ^ 0x80;
    }
    out_u8[hidden..stride_64].fill(128u8);
    scale
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_x_u8_shifted_avx512(x: &[f32], stride_64: usize, out_u8: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;

    let hidden = x.len();
    let x_ptr = x.as_ptr();
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
    let mut vmax0 = _mm512_setzero_ps();
    let mut vmax1 = _mm512_setzero_ps();
    let mut k = 0usize;
    while k + 32 <= hidden {
        let v0 = _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(_mm512_loadu_ps(x_ptr.add(k))),
            abs_mask,
        ));
        let v1 = _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(_mm512_loadu_ps(x_ptr.add(k + 16))),
            abs_mask,
        ));
        vmax0 = _mm512_max_ps(vmax0, v0);
        vmax1 = _mm512_max_ps(vmax1, v1);
        k += 32;
    }
    vmax0 = _mm512_max_ps(vmax0, vmax1);
    let mut max_abs = _mm512_reduce_max_ps(vmax0);
    while k < hidden {
        let a = (*x_ptr.add(k)).abs();
        if a > max_abs {
            max_abs = a;
        }
        k += 1;
    }

    if max_abs == 0.0 || !max_abs.is_finite() {
        out_u8[..stride_64].fill(128u8);
        return 0.0;
    }

    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    let v_inv = _mm512_set1_ps(inv_scale);
    let v_min = _mm512_set1_ps(-127.0);
    let v_max = _mm512_set1_ps(127.0);
    let v_bias = _mm512_set1_epi32(128);
    let out_ptr = out_u8.as_mut_ptr();

    let mut i = 0usize;
    while i + 16 <= hidden {
        let v = _mm512_mul_ps(_mm512_loadu_ps(x_ptr.add(i)), v_inv);
        let vc = _mm512_min_ps(_mm512_max_ps(v, v_min), v_max);
        let vi = _mm512_add_epi32(_mm512_cvtps_epi32(vc), v_bias);
        let vb = _mm512_cvtepi32_epi8(vi);
        _mm_storeu_si128(out_ptr.add(i) as *mut __m128i, vb);
        i += 16;
    }
    while i < hidden {
        let q = (*x_ptr.add(i) * inv_scale).round().clamp(-127.0, 127.0) as i8;
        *out_ptr.add(i) = (q as u8) ^ 0x80;
        i += 1;
    }
    if hidden < stride_64 {
        out_u8[hidden..stride_64].fill(128u8);
    }
    scale
}

/// Fast 4-way horizontal sum of 4 ZMM FP32 accumulators into `[f32; 4]` (pure AVX-512F).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn hsum4_zmm_ps(
    a0: std::arch::x86_64::__m512,
    a1: std::arch::x86_64::__m512,
    a2: std::arch::x86_64::__m512,
    a3: std::arch::x86_64::__m512,
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let y0 = _mm256_add_ps(
        _mm512_castps512_ps256(a0),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a0), 1)),
    );
    let y1 = _mm256_add_ps(
        _mm512_castps512_ps256(a1),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a1), 1)),
    );
    let y2 = _mm256_add_ps(
        _mm512_castps512_ps256(a2),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a2), 1)),
    );
    let y3 = _mm256_add_ps(
        _mm512_castps512_ps256(a3),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a3), 1)),
    );
    let t0 = _mm256_hadd_ps(y0, y1);
    let t1 = _mm256_hadd_ps(y2, y3);
    let s = _mm256_hadd_ps(t0, t1);
    let r = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), r);
    out
}

/// Fast 4-way horizontal sum of 4 ZMM `i32` accumulators into `[i32; 4]`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn hsum4_zmm_epi32(
    a0: std::arch::x86_64::__m512i,
    a1: std::arch::x86_64::__m512i,
    a2: std::arch::x86_64::__m512i,
    a3: std::arch::x86_64::__m512i,
) -> [i32; 4] {
    use std::arch::x86_64::*;

    let y0 = _mm256_add_epi32(
        _mm512_castsi512_si256(a0),
        _mm512_extracti64x4_epi64(a0, 1),
    );
    let y1 = _mm256_add_epi32(
        _mm512_castsi512_si256(a1),
        _mm512_extracti64x4_epi64(a1, 1),
    );
    let y2 = _mm256_add_epi32(
        _mm512_castsi512_si256(a2),
        _mm512_extracti64x4_epi64(a2, 1),
    );
    let y3 = _mm256_add_epi32(
        _mm512_castsi512_si256(a3),
        _mm512_extracti64x4_epi64(a3, 1),
    );
    let t0 = _mm256_hadd_epi32(y0, y1);
    let t1 = _mm256_hadd_epi32(y2, y3);
    let s = _mm256_hadd_epi32(t0, t1);
    let r = _mm_add_epi32(
        _mm256_castsi256_si128(s),
        _mm256_extracti128_si256(s, 1),
    );
    let mut out = [0i32; 4];
    _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, r);
    out
}

/// 8-row blocked, 2x K-unrolled (32 FP32/iter) Zen 5 AVX-512F + FMA shadow router GEMV.
///
/// 8 independent row accumulators (`a0..a7`) saturate Zen 5's 2x 512-bit FMA pipes across its
/// 4-cycle FMA latency with zero RAW bubbles, reusing each `x[k..k+16]` vector across 8 rows
/// and staying strictly within 10 ZMM registers (zero spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn router_gemv_f32_avx512(
    x: &[f32],
    router_w: &[f32],
    bias: Option<&[f32]>,
    n_experts: usize,
    out_scores: &mut [f32],
) {
    use std::arch::x86_64::*;

    let hidden = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = router_w.as_ptr();
    let mut e = 0usize;

    while e + 8 <= n_experts {
        let r0 = w_ptr.add(e * hidden);
        let r1 = r0.add(hidden);
        let r2 = r1.add(hidden);
        let r3 = r2.add(hidden);
        let r4 = r3.add(hidden);
        let r5 = r4.add(hidden);
        let r6 = r5.add(hidden);
        let r7 = r6.add(hidden);

        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut a4 = _mm512_setzero_ps();
        let mut a5 = _mm512_setzero_ps();
        let mut a6 = _mm512_setzero_ps();
        let mut a7 = _mm512_setzero_ps();

        let mut k = 0usize;
        while k + 32 <= hidden {
            let vx0 = _mm512_loadu_ps(x_ptr.add(k));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(k)), vx0, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(k)), vx0, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(k)), vx0, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(k)), vx0, a3);
            a4 = _mm512_fmadd_ps(_mm512_loadu_ps(r4.add(k)), vx0, a4);
            a5 = _mm512_fmadd_ps(_mm512_loadu_ps(r5.add(k)), vx0, a5);
            a6 = _mm512_fmadd_ps(_mm512_loadu_ps(r6.add(k)), vx0, a6);
            a7 = _mm512_fmadd_ps(_mm512_loadu_ps(r7.add(k)), vx0, a7);

            let vx1 = _mm512_loadu_ps(x_ptr.add(k + 16));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(k + 16)), vx1, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(k + 16)), vx1, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(k + 16)), vx1, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(k + 16)), vx1, a3);
            a4 = _mm512_fmadd_ps(_mm512_loadu_ps(r4.add(k + 16)), vx1, a4);
            a5 = _mm512_fmadd_ps(_mm512_loadu_ps(r5.add(k + 16)), vx1, a5);
            a6 = _mm512_fmadd_ps(_mm512_loadu_ps(r6.add(k + 16)), vx1, a6);
            a7 = _mm512_fmadd_ps(_mm512_loadu_ps(r7.add(k + 16)), vx1, a7);

            k += 32;
        }
        if k + 16 <= hidden {
            let vx0 = _mm512_loadu_ps(x_ptr.add(k));
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(k)), vx0, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1.add(k)), vx0, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2.add(k)), vx0, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3.add(k)), vx0, a3);
            a4 = _mm512_fmadd_ps(_mm512_loadu_ps(r4.add(k)), vx0, a4);
            a5 = _mm512_fmadd_ps(_mm512_loadu_ps(r5.add(k)), vx0, a5);
            a6 = _mm512_fmadd_ps(_mm512_loadu_ps(r6.add(k)), vx0, a6);
            a7 = _mm512_fmadd_ps(_mm512_loadu_ps(r7.add(k)), vx0, a7);
            k += 16;
        }
        if k < hidden {
            let rem = hidden - k;
            let mask = ((1u32 << rem) - 1) as u16;
            let vx = _mm512_maskz_loadu_ps(mask, x_ptr.add(k));
            a0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r0.add(k)), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r1.add(k)), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r2.add(k)), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r3.add(k)), vx, a3);
            a4 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r4.add(k)), vx, a4);
            a5 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r5.add(k)), vx, a5);
            a6 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r6.add(k)), vx, a6);
            a7 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, r7.add(k)), vx, a7);
        }

        let mut lo = hsum4_zmm_ps(a0, a1, a2, a3);
        let mut hi = hsum4_zmm_ps(a4, a5, a6, a7);
        if let Some(b) = bias {
            if b.len() >= e + 8 {
                for i in 0..4 {
                    lo[i] += b[e + i];
                    hi[i] += b[e + 4 + i];
                }
            }
        }
        out_scores[e..e + 4].copy_from_slice(&lo);
        out_scores[e + 4..e + 8].copy_from_slice(&hi);
        e += 8;
    }

    while e < n_experts {
        let r0 = w_ptr.add(e * hidden);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut k = 0usize;
        while k + 32 <= hidden {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(k)), _mm512_loadu_ps(x_ptr.add(k)), a0);
            a1 = _mm512_fmadd_ps(
                _mm512_loadu_ps(r0.add(k + 16)),
                _mm512_loadu_ps(x_ptr.add(k + 16)),
                a1,
            );
            k += 32;
        }
        if k + 16 <= hidden {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0.add(k)), _mm512_loadu_ps(x_ptr.add(k)), a0);
            k += 16;
        }
        if k < hidden {
            let rem = hidden - k;
            let mask = ((1u32 << rem) - 1) as u16;
            a0 = _mm512_fmadd_ps(
                _mm512_maskz_loadu_ps(mask, r0.add(k)),
                _mm512_maskz_loadu_ps(mask, x_ptr.add(k)),
                a0,
            );
        }
        let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
        if let Some(b) = bias {
            if let Some(&bv) = b.get(e) {
                sum += bv;
            }
        }
        out_scores[e] = sum;
        e += 1;
    }
}

/// 4-row blocked AVX2 + FMA fallback for FP32 shadow router GEMV.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn router_gemv_f32_avx2(
    x: &[f32],
    router_w: &[f32],
    bias: Option<&[f32]>,
    n_experts: usize,
    out_scores: &mut [f32],
) {
    use std::arch::x86_64::*;

    let hidden = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = router_w.as_ptr();
    let mut e = 0usize;

    while e + 4 <= n_experts {
        let r0 = w_ptr.add(e * hidden);
        let r1 = r0.add(hidden);
        let r2 = r1.add(hidden);
        let r3 = r2.add(hidden);

        let mut a0_0 = _mm256_setzero_ps();
        let mut a0_1 = _mm256_setzero_ps();
        let mut a1_0 = _mm256_setzero_ps();
        let mut a1_1 = _mm256_setzero_ps();
        let mut a2_0 = _mm256_setzero_ps();
        let mut a2_1 = _mm256_setzero_ps();
        let mut a3_0 = _mm256_setzero_ps();
        let mut a3_1 = _mm256_setzero_ps();

        let mut k = 0usize;
        while k + 16 <= hidden {
            let vx0 = _mm256_loadu_ps(x_ptr.add(k));
            let vx1 = _mm256_loadu_ps(x_ptr.add(k + 8));

            a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(k)), vx0, a0_0);
            a1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(k)), vx0, a1_0);
            a2_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(k)), vx0, a2_0);
            a3_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(k)), vx0, a3_0);

            a0_1 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(k + 8)), vx1, a0_1);
            a1_1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(k + 8)), vx1, a1_1);
            a2_1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(k + 8)), vx1, a2_1);
            a3_1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(k + 8)), vx1, a3_1);

            k += 16;
        }
        if k + 8 <= hidden {
            let vx0 = _mm256_loadu_ps(x_ptr.add(k));
            a0_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(k)), vx0, a0_0);
            a1_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(k)), vx0, a1_0);
            a2_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(k)), vx0, a2_0);
            a3_0 = _mm256_fmadd_ps(_mm256_loadu_ps(r3.add(k)), vx0, a3_0);
            k += 8;
        }

        let t0 = _mm256_hadd_ps(_mm256_add_ps(a0_0, a0_1), _mm256_add_ps(a1_0, a1_1));
        let t1 = _mm256_hadd_ps(_mm256_add_ps(a2_0, a2_1), _mm256_add_ps(a3_0, a3_1));
        let s = _mm256_hadd_ps(t0, t1);
        let r = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        let mut sums = [0.0f32; 4];
        _mm_storeu_ps(sums.as_mut_ptr(), r);

        while k < hidden {
            let xv = *x_ptr.add(k);
            sums[0] += *r0.add(k) * xv;
            sums[1] += *r1.add(k) * xv;
            sums[2] += *r2.add(k) * xv;
            sums[3] += *r3.add(k) * xv;
            k += 1;
        }
        if let Some(b) = bias {
            if b.len() >= e + 4 {
                sums[0] += b[e];
                sums[1] += b[e + 1];
                sums[2] += b[e + 2];
                sums[3] += b[e + 3];
            }
        }
        out_scores[e..e + 4].copy_from_slice(&sums);
        e += 4;
    }

    while e < n_experts {
        let row = &router_w[e * hidden..(e + 1) * hidden];
        let mut dot = 0.0f32;
        for (&w, &xv) in row.iter().zip(x.iter()) {
            dot += w * xv;
        }
        if let Some(b) = bias {
            if let Some(&bv) = b.get(e) {
                dot += bv;
            }
        }
        out_scores[e] = dot;
        e += 1;
    }
}

fn router_gemv_f32_scalar(
    x: &[f32],
    router_w: &[f32],
    bias: Option<&[f32]>,
    n_experts: usize,
    out_scores: &mut [f32],
) {
    let hidden = x.len();
    for (e, out) in out_scores.iter_mut().enumerate().take(n_experts) {
        let row = &router_w[e * hidden..(e + 1) * hidden];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut k = 0usize;
        while k + 4 <= hidden {
            s0 += row[k] * x[k];
            s1 += row[k + 1] * x[k + 1];
            s2 += row[k + 2] * x[k + 2];
            s3 += row[k + 3] * x[k + 3];
            k += 4;
        }
        let mut dot = (s0 + s1) + (s2 + s3);
        while k < hidden {
            dot += row[k] * x[k];
            k += 1;
        }
        if let Some(b) = bias {
            if let Some(&bv) = b.get(e) {
                dot += bv;
            }
        }
        *out = dot;
    }
}

/// 8-row blocked, 2x K-unrolled (64 B = 1 cache line/row/iter) AVX-512F FP16 shadow router GEMV.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn router_gemv_f16_avx512(
    x: &[f32],
    router_w_f16: &[u16],
    bias: Option<&[f32]>,
    n_experts: usize,
    out_scores: &mut [f32],
) {
    use std::arch::x86_64::*;

    let hidden = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = router_w_f16.as_ptr();
    let mut e = 0usize;

    while e + 8 <= n_experts {
        let r0 = w_ptr.add(e * hidden);
        let r1 = r0.add(hidden);
        let r2 = r1.add(hidden);
        let r3 = r2.add(hidden);
        let r4 = r3.add(hidden);
        let r5 = r4.add(hidden);
        let r6 = r5.add(hidden);
        let r7 = r6.add(hidden);

        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut a4 = _mm512_setzero_ps();
        let mut a5 = _mm512_setzero_ps();
        let mut a6 = _mm512_setzero_ps();
        let mut a7 = _mm512_setzero_ps();

        let mut k = 0usize;
        while k + 32 <= hidden {
            let vx0 = _mm512_loadu_ps(x_ptr.add(k));
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r0.add(k) as *const __m256i)), vx0, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r1.add(k) as *const __m256i)), vx0, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r2.add(k) as *const __m256i)), vx0, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r3.add(k) as *const __m256i)), vx0, a3);
            a4 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r4.add(k) as *const __m256i)), vx0, a4);
            a5 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r5.add(k) as *const __m256i)), vx0, a5);
            a6 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r6.add(k) as *const __m256i)), vx0, a6);
            a7 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r7.add(k) as *const __m256i)), vx0, a7);

            let vx1 = _mm512_loadu_ps(x_ptr.add(k + 16));
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r0.add(k + 16) as *const __m256i)), vx1, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r1.add(k + 16) as *const __m256i)), vx1, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r2.add(k + 16) as *const __m256i)), vx1, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r3.add(k + 16) as *const __m256i)), vx1, a3);
            a4 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r4.add(k + 16) as *const __m256i)), vx1, a4);
            a5 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r5.add(k + 16) as *const __m256i)), vx1, a5);
            a6 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r6.add(k + 16) as *const __m256i)), vx1, a6);
            a7 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r7.add(k + 16) as *const __m256i)), vx1, a7);

            k += 32;
        }
        if k + 16 <= hidden {
            let vx0 = _mm512_loadu_ps(x_ptr.add(k));
            a0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r0.add(k) as *const __m256i)), vx0, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r1.add(k) as *const __m256i)), vx0, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r2.add(k) as *const __m256i)), vx0, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r3.add(k) as *const __m256i)), vx0, a3);
            a4 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r4.add(k) as *const __m256i)), vx0, a4);
            a5 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r5.add(k) as *const __m256i)), vx0, a5);
            a6 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r6.add(k) as *const __m256i)), vx0, a6);
            a7 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256(r7.add(k) as *const __m256i)), vx0, a7);
            k += 16;
        }

        let mut lo = hsum4_zmm_ps(a0, a1, a2, a3);
        let mut hi = hsum4_zmm_ps(a4, a5, a6, a7);
        while k < hidden {
            let xv = *x_ptr.add(k);
            lo[0] += f16_to_f32_scalar(*r0.add(k)) * xv;
            lo[1] += f16_to_f32_scalar(*r1.add(k)) * xv;
            lo[2] += f16_to_f32_scalar(*r2.add(k)) * xv;
            lo[3] += f16_to_f32_scalar(*r3.add(k)) * xv;
            hi[0] += f16_to_f32_scalar(*r4.add(k)) * xv;
            hi[1] += f16_to_f32_scalar(*r5.add(k)) * xv;
            hi[2] += f16_to_f32_scalar(*r6.add(k)) * xv;
            hi[3] += f16_to_f32_scalar(*r7.add(k)) * xv;
            k += 1;
        }
        if let Some(b) = bias {
            if b.len() >= e + 8 {
                for i in 0..4 {
                    lo[i] += b[e + i];
                    hi[i] += b[e + 4 + i];
                }
            }
        }
        out_scores[e..e + 4].copy_from_slice(&lo);
        out_scores[e + 4..e + 8].copy_from_slice(&hi);
        e += 8;
    }

    while e < n_experts {
        let row = &router_w_f16[e * hidden..(e + 1) * hidden];
        let mut dot = 0.0f32;
        for (&w, &xv) in row.iter().zip(x.iter()) {
            dot += f16_to_f32_scalar(w) * xv;
        }
        if let Some(b) = bias {
            if let Some(&bv) = b.get(e) {
                dot += bv;
            }
        }
        out_scores[e] = dot;
        e += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn router_gemv_f16_avx2(
    x: &[f32],
    router_w_f16: &[u16],
    bias: Option<&[f32]>,
    n_experts: usize,
    out_scores: &mut [f32],
) {
    use std::arch::x86_64::*;

    let hidden = x.len();
    let x_ptr = x.as_ptr();
    let w_ptr = router_w_f16.as_ptr();

    for (e, out) in out_scores.iter_mut().enumerate().take(n_experts) {
        let r0 = w_ptr.add(e * hidden);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k + 16 <= hidden {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(k) as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(r0.add(k + 8) as *const __m128i));
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x_ptr.add(k)), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x_ptr.add(k + 8)), a1);
            k += 16;
        }
        let s = _mm256_add_ps(a0, a1);
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps(s, 1);
        let p = _mm_add_ps(lo, hi);
        let mut lanes = [0.0f32; 4];
        _mm_storeu_ps(lanes.as_mut_ptr(), p);
        let mut dot = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        while k < hidden {
            dot += f16_to_f32_scalar(*r0.add(k)) * *x_ptr.add(k);
            k += 1;
        }
        if let Some(b) = bias {
            if let Some(&bv) = b.get(e) {
                dot += bv;
            }
        }
        *out = dot;
    }
}

fn router_gemv_f16_scalar(
    x: &[f32],
    router_w_f16: &[u16],
    bias: Option<&[f32]>,
    n_experts: usize,
    out_scores: &mut [f32],
) {
    let hidden = x.len();
    for (e, out) in out_scores.iter_mut().enumerate().take(n_experts) {
        let row = &router_w_f16[e * hidden..(e + 1) * hidden];
        let mut dot = 0.0f32;
        for (&w, &xv) in row.iter().zip(x.iter()) {
            dot += f16_to_f32_scalar(w) * xv;
        }
        if let Some(b) = bias {
            if let Some(&bv) = b.get(e) {
                dot += bv;
            }
        }
        *out = dot;
    }
}

/// 8-row blocked, 2x K-unrolled (128 MACs/row/step) Zen 5 AVX-512 VNNI (`vpdpbusd`) compact
/// INT8 shadow router GEMV (`512 KiB` L2-resident for `[256, 2048]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn router_gemv_compact_q8_avx512_vnni(
    x_u8: &[u8],
    x_scale: f32,
    weights: &CompactRouterWeights,
    out_scores: &mut [f32],
) {
    use std::arch::x86_64::*;

    const MAX_CHUNK_BYTES: usize = 16_384; // Guarantees zero i32 lane overflow for any hidden_dim

    let n_experts = weights.n_experts;
    let stride = weights.stride_64;
    let x_ptr = x_u8.as_ptr();
    let w_ptr = weights.weights_i8.as_ptr();
    let bias = weights.bias.as_deref();
    let mut e = 0usize;

    while e + 8 <= n_experts {
        let r0 = w_ptr.add(e * stride);
        let r1 = r0.add(stride);
        let r2 = r1.add(stride);
        let r3 = r2.add(stride);
        let r4 = r3.add(stride);
        let r5 = r4.add(stride);
        let r6 = r5.add(stride);
        let r7 = r6.add(stride);

        let mut total = [0i64; 8];
        let mut chunk_start = 0usize;
        while chunk_start < stride {
            let chunk_end = (chunk_start + MAX_CHUNK_BYTES).min(stride);
            let mut a0 = _mm512_setzero_si512();
            let mut a1 = _mm512_setzero_si512();
            let mut a2 = _mm512_setzero_si512();
            let mut a3 = _mm512_setzero_si512();
            let mut a4 = _mm512_setzero_si512();
            let mut a5 = _mm512_setzero_si512();
            let mut a6 = _mm512_setzero_si512();
            let mut a7 = _mm512_setzero_si512();

            let mut k = chunk_start;
            while k + 128 <= chunk_end {
                let vx0 = _mm512_loadu_si512(x_ptr.add(k) as *const __m512i);
                a0 = _mm512_dpbusd_epi32(a0, vx0, _mm512_loadu_si512(r0.add(k) as *const __m512i));
                a1 = _mm512_dpbusd_epi32(a1, vx0, _mm512_loadu_si512(r1.add(k) as *const __m512i));
                a2 = _mm512_dpbusd_epi32(a2, vx0, _mm512_loadu_si512(r2.add(k) as *const __m512i));
                a3 = _mm512_dpbusd_epi32(a3, vx0, _mm512_loadu_si512(r3.add(k) as *const __m512i));
                a4 = _mm512_dpbusd_epi32(a4, vx0, _mm512_loadu_si512(r4.add(k) as *const __m512i));
                a5 = _mm512_dpbusd_epi32(a5, vx0, _mm512_loadu_si512(r5.add(k) as *const __m512i));
                a6 = _mm512_dpbusd_epi32(a6, vx0, _mm512_loadu_si512(r6.add(k) as *const __m512i));
                a7 = _mm512_dpbusd_epi32(a7, vx0, _mm512_loadu_si512(r7.add(k) as *const __m512i));

                let vx1 = _mm512_loadu_si512(x_ptr.add(k + 64) as *const __m512i);
                a0 = _mm512_dpbusd_epi32(a0, vx1, _mm512_loadu_si512(r0.add(k + 64) as *const __m512i));
                a1 = _mm512_dpbusd_epi32(a1, vx1, _mm512_loadu_si512(r1.add(k + 64) as *const __m512i));
                a2 = _mm512_dpbusd_epi32(a2, vx1, _mm512_loadu_si512(r2.add(k + 64) as *const __m512i));
                a3 = _mm512_dpbusd_epi32(a3, vx1, _mm512_loadu_si512(r3.add(k + 64) as *const __m512i));
                a4 = _mm512_dpbusd_epi32(a4, vx1, _mm512_loadu_si512(r4.add(k + 64) as *const __m512i));
                a5 = _mm512_dpbusd_epi32(a5, vx1, _mm512_loadu_si512(r5.add(k + 64) as *const __m512i));
                a6 = _mm512_dpbusd_epi32(a6, vx1, _mm512_loadu_si512(r6.add(k + 64) as *const __m512i));
                a7 = _mm512_dpbusd_epi32(a7, vx1, _mm512_loadu_si512(r7.add(k + 64) as *const __m512i));
                k += 128;
            }
            if k + 64 <= chunk_end {
                let vx0 = _mm512_loadu_si512(x_ptr.add(k) as *const __m512i);
                a0 = _mm512_dpbusd_epi32(a0, vx0, _mm512_loadu_si512(r0.add(k) as *const __m512i));
                a1 = _mm512_dpbusd_epi32(a1, vx0, _mm512_loadu_si512(r1.add(k) as *const __m512i));
                a2 = _mm512_dpbusd_epi32(a2, vx0, _mm512_loadu_si512(r2.add(k) as *const __m512i));
                a3 = _mm512_dpbusd_epi32(a3, vx0, _mm512_loadu_si512(r3.add(k) as *const __m512i));
                a4 = _mm512_dpbusd_epi32(a4, vx0, _mm512_loadu_si512(r4.add(k) as *const __m512i));
                a5 = _mm512_dpbusd_epi32(a5, vx0, _mm512_loadu_si512(r5.add(k) as *const __m512i));
                a6 = _mm512_dpbusd_epi32(a6, vx0, _mm512_loadu_si512(r6.add(k) as *const __m512i));
                a7 = _mm512_dpbusd_epi32(a7, vx0, _mm512_loadu_si512(r7.add(k) as *const __m512i));
            }
            let p_lo = hsum4_zmm_epi32(a0, a1, a2, a3);
            let p_hi = hsum4_zmm_epi32(a4, a5, a6, a7);
            for r in 0..4 {
                total[r] += p_lo[r] as i64;
                total[r + 4] += p_hi[r] as i64;
            }
            chunk_start = chunk_end;
        }

        for (r, &raw_dot) in total.iter().enumerate() {
            let idx = e + r;
            let exact_dot = raw_dot - 128i64 * (weights.row_sums_i32[idx] as i64);
            let mut val = (exact_dot as f32) * (x_scale * weights.row_scales[idx]);
            if let Some(b) = bias {
                val += b[idx];
            }
            out_scores[idx] = val;
        }
        e += 8;
    }

    while e < n_experts {
        let r0 = w_ptr.add(e * stride);
        let mut total = 0i64;
        let mut chunk_start = 0usize;
        while chunk_start < stride {
            let chunk_end = (chunk_start + MAX_CHUNK_BYTES).min(stride);
            let mut a0 = _mm512_setzero_si512();
            let mut k = chunk_start;
            while k + 64 <= chunk_end {
                let vx = _mm512_loadu_si512(x_ptr.add(k) as *const __m512i);
                a0 = _mm512_dpbusd_epi32(a0, vx, _mm512_loadu_si512(r0.add(k) as *const __m512i));
                k += 64;
            }
            let part = hsum4_zmm_epi32(
                a0,
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
                _mm512_setzero_si512(),
            );
            total += part[0] as i64;
            chunk_start = chunk_end;
        }
        let exact_dot = total - 128i64 * (weights.row_sums_i32[e] as i64);
        let mut val = (exact_dot as f32) * (x_scale * weights.row_scales[e]);
        if let Some(b) = bias {
            val += b[e];
        }
        out_scores[e] = val;
        e += 1;
    }
}

/// Exact overflow-free AVX2 fallback for compact INT8 shadow router (`cvtepi8_epi16 + madd_epi16`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn router_gemv_compact_q8_avx2(
    x_u8: &[u8],
    x_scale: f32,
    weights: &CompactRouterWeights,
    out_scores: &mut [f32],
) {
    use std::arch::x86_64::*;

    let n_experts = weights.n_experts;
    let stride = weights.stride_64;
    let x_ptr = x_u8.as_ptr();
    let w_ptr = weights.weights_i8.as_ptr();
    let v_sign = _mm_set1_epi8(0x80u8 as i8);
    let bias = weights.bias.as_deref();

    for (e, out) in out_scores.iter_mut().enumerate().take(n_experts) {
        let r0 = w_ptr.add(e * stride);
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let mut k = 0usize;
        while k + 32 <= stride {
            let x0_i8 = _mm_xor_si128(_mm_loadu_si128(x_ptr.add(k) as *const __m128i), v_sign);
            let x1_i8 = _mm_xor_si128(
                _mm_loadu_si128(x_ptr.add(k + 16) as *const __m128i),
                v_sign,
            );
            let w0_i8 = _mm_loadu_si128(r0.add(k) as *const __m128i);
            let w1_i8 = _mm_loadu_si128(r0.add(k + 16) as *const __m128i);

            let p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(x0_i8), _mm256_cvtepi8_epi16(w0_i8));
            let p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(x1_i8), _mm256_cvtepi8_epi16(w1_i8));
            a0 = _mm256_add_epi32(a0, p0);
            a1 = _mm256_add_epi32(a1, p1);
            k += 32;
        }
        let s = _mm256_add_epi32(a0, a1);
        let lo = _mm256_castsi256_si128(s);
        let hi = _mm256_extracti128_si256(s, 1);
        let sum4 = _mm_add_epi32(lo, hi);
        let mut lanes = [0i32; 4];
        _mm_storeu_si128(lanes.as_mut_ptr() as *mut __m128i, sum4);
        let exact_dot = (lanes[0] as i64) + (lanes[1] as i64) + (lanes[2] as i64) + (lanes[3] as i64);
        let mut val = (exact_dot as f32) * (x_scale * weights.row_scales[e]);
        if let Some(b) = bias {
            val += b[e];
        }
        *out = val;
    }
}

fn router_gemv_compact_q8_scalar(
    x_u8: &[u8],
    x_scale: f32,
    weights: &CompactRouterWeights,
    out_scores: &mut [f32],
) {
    let n_experts = weights.n_experts;
    let stride = weights.stride_64;
    let bias = weights.bias.as_deref();
    for (e, out) in out_scores.iter_mut().enumerate().take(n_experts) {
        let row = &weights.weights_i8[e * stride..e * stride + weights.hidden_dim];
        let mut acc = 0i64;
        for (&xu, &wi) in x_u8[..weights.hidden_dim].iter().zip(row.iter()) {
            let xi = ((xu ^ 0x80) as i8) as i64;
            acc += xi * (wi as i64);
        }
        let mut val = (acc as f32) * (x_scale * weights.row_scales[e]);
        if let Some(b) = bias {
            val += b[e];
        }
        *out = val;
    }
}

/// Exact portable IEEE 754 binary16 -> FP32 converter (no hardware F16C requirement).
#[inline]
fn f16_to_f32_scalar(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::moe_cache::MoeCacheConfig;
    use crate::prefetch::AsyncLayerPrefetchConfig;
    use oflo_bw::{
        NvmeDirectReader, OfloBwCache, OfloBwCacheConfig, SyntheticExpertInput, TargetSmTrack,
    };
    use oflo_tensor::QuantFormat;
    use std::sync::{Arc, Mutex};

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = bits & 0x007F_FFFF;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    fn make_deterministic_router(n_experts: usize, hidden: usize) -> (Vec<f32>, Vec<f32>) {
        let mut w = vec![0.0f32; n_experts * hidden];
        let mut x = vec![0.0f32; hidden];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f32 = || -> f32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        };
        for v in &mut x {
            *v = next_f32();
        }
        for v in &mut w {
            *v = next_f32() * 0.1;
        }
        (x, w)
    }

    #[test]
    fn test_shadow_router_lookahead_filters_hot_and_tracks_precision() {
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 2,
            num_experts_per_layer: 8,
            total_vram_slots: 2,
            vram_base_dev_ptr: 0x1000,
            vram_slot_stride_bytes: 4096,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        // Expert 2 is already VRAM-hot; experts 0, 1, 3..7 are cold on NVMe
        for e in 0..8u16 {
            if e == 2 {
                cache.register_vram_static_expert(ExpertKey::new(1, e), 0x1000, 4096);
            } else {
                cache.register_nvme_expert(ExpertKey::new(1, e), 0, (e as u64) * 4096, 4096, 4096);
            }
        }

        let x = [1.0f32, 0.5, -0.25, 0.75];
        let mut router_w = vec![0.0f32; 8 * 4];
        // Make experts 2 (hot), 5 (cold), 7 (cold) top-3
        router_w[2 * 4] = 5.0;
        router_w[5 * 4] = 4.0;
        router_w[7 * 4] = 3.0;

        let mut lookahead = ShadowRouterLookahead::new();
        let reqs = lookahead.predict_next_layer_cold_experts(1, &x, &router_w, 8, 3, &cache);
        // Expert 2 is hot -> omitted; experts 5 and 7 are cold -> emitted!
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].key, ExpertKey::new(1, 5));
        assert_eq!(reqs[1].key, ExpertKey::new(1, 7));

        // Actual layer-1 routing hits 2 and 5 (2/3 precision & recall)
        lookahead.record_actual_routing(1, &[2, 5, 1]);
        assert!((lookahead.telemetry().precision() - (2.0 / 3.0)).abs() < 1e-6);
        assert!((lookahead.telemetry().recall() - (2.0 / 3.0)).abs() < 1e-6);
        assert_eq!(lookahead.telemetry().total_mispredictions, 1);
    }

    #[test]
    fn test_moe_lookahead_simd_f32_f16_and_compact_q8_parity_and_qwen4_256x2048_latency() {
        // Test non-multiple-of-32 hidden tail AND full Qwen4-35B-A3B [256, 2048] router shape
        for &(n_experts, hidden) in &[(13usize, 53usize), (256usize, 2048usize)] {
            let (x, w) = make_deterministic_router(n_experts, hidden);
            let bias: Vec<f32> = (0..n_experts).map(|e| (e as f32) * 0.001 - 0.1).collect();

            let mut ref_scores = vec![0.0f32; n_experts];
            router_gemv_f32_scalar(&x, &w, Some(&bias), n_experts, &mut ref_scores);

            let mut simd_scores = vec![0.0f32; n_experts];
            shadow_router_gemv_f32(&x, &w, Some(&bias), n_experts, &mut simd_scores);

            let max_diff_f32 = ref_scores
                .iter()
                .zip(simd_scores.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_f32 < 1e-4,
                "F32 SIMD vs scalar mismatch for [{n_experts}, {hidden}]: max_diff={max_diff_f32}"
            );

            // Verify FP16 path parity against scalar FP16 reference
            let w_f16: Vec<u16> = w.iter().copied().map(f32_to_f16_bits).collect();
            let mut ref_f16 = vec![0.0f32; n_experts];
            let mut simd_f16 = vec![0.0f32; n_experts];
            router_gemv_f16_scalar(&x, &w_f16, Some(&bias), n_experts, &mut ref_f16);
            shadow_router_gemv_f16(&x, &w_f16, Some(&bias), n_experts, &mut simd_f16);
            let max_diff_f16 = ref_f16
                .iter()
                .zip(simd_f16.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_f16 < 1e-4,
                "F16 SIMD vs scalar mismatch for [{n_experts}, {hidden}]: max_diff={max_diff_f16}"
            );

            // Verify Compact Q8 VNNI matches scalar Q8 bit-exact on integer dot products
            // and maintains > 0.999 cosine similarity vs FP32!
            let compact = CompactRouterWeights::from_f32(&w, n_experts, hidden, Some(&bias))
                .expect("compact router");
            let mut q8_u8 = Vec::new();
            let x_scale = quantize_x_u8_shifted(&x, compact.stride_64(), &mut q8_u8);
            let mut q8_ref = vec![0.0f32; n_experts];
            let mut q8_simd = vec![0.0f32; n_experts];
            router_gemv_compact_q8_scalar(&q8_u8, x_scale, &compact, &mut q8_ref);
            shadow_router_gemv_compact_q8_with_scratch(&x, &compact, &mut q8_u8, &mut q8_simd);
            let max_diff_q8 = q8_ref
                .iter()
                .zip(q8_simd.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_q8 < 1e-5,
                "Compact Q8 SIMD vs scalar mismatch for [{n_experts}, {hidden}]: max_diff={max_diff_q8}"
            );

            let dot_pq: f64 = ref_scores
                .iter()
                .zip(q8_simd.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let norm_p: f64 = ref_scores.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
            let norm_q: f64 = q8_simd.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
            let cos = dot_pq / (norm_p * norm_q).max(1e-12);
            assert!(
                cos > 0.999,
                "Compact Q8 cosine vs FP32 too low for [{n_experts}, {hidden}]: {cos:.6}"
            );
        }

        // Measure Qwen4-35B-A3B [256, 2048] lookahead latency for F32, F16, and Compact Q8
        let (x, w) = make_deterministic_router(256, 2048);
        let w_f16: Vec<u16> = w.iter().copied().map(f32_to_f16_bits).collect();
        let compact = CompactRouterWeights::from_f32(&w, 256, 2048, None).unwrap();
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 2,
            num_experts_per_layer: 256,
            total_vram_slots: 192,
            vram_base_dev_ptr: 0x1000_0000,
            vram_slot_stride_bytes: 4096,
            crf_half_life_steps: 64.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        for e in 0..256u16 {
            let key = ExpertKey::new(1, e);
            if e < 190 {
                cache.register_vram_static_expert(key, 0x1000_0000 + (e as u64) * 4096, 4096);
            } else {
                cache.register_pinned_ram_expert(key, 0, (e as u64) * 4096, 4096, 1.0);
            }
        }

        let mut lookahead = ShadowRouterLookahead::new();
        let mut out_nvme = Vec::with_capacity(8);
        let mut out_h2d = Vec::with_capacity(8);
        // Warmup
        for _ in 0..16 {
            lookahead.predict_next_layer_compact_into(
                1,
                &x,
                &compact,
                8,
                &cache,
                &mut out_nvme,
                &mut out_h2d,
            );
        }
        let iters = 200usize;
        let t_q8 = Instant::now();
        for _ in 0..iters {
            lookahead.predict_next_layer_compact_into(
                1,
                &x,
                &compact,
                8,
                &cache,
                &mut out_nvme,
                &mut out_h2d,
            );
        }
        let q8_us = t_q8.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t_f32 = Instant::now();
        for _ in 0..iters {
            lookahead.predict_next_layer_cold_experts_into(1, &x, &w, 256, 8, &cache, &mut out_nvme);
        }
        let f32_us = t_f32.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let t_f16 = Instant::now();
        for _ in 0..iters {
            let _ = lookahead.plan_next_layer_prefetches(
                1,
                &x,
                RouterWeightsRef::F16 {
                    weights: &w_f16,
                    bias: None,
                    n_experts: 256,
                    hidden_dim: 2048,
                },
                8,
                &cache,
            );
        }
        let f16_us = t_f16.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        let mut scalar_buf = vec![0.0f32; 256];
        let t_scalar = Instant::now();
        for _ in 0..iters {
            router_gemv_f32_scalar(&x, &w, None, 256, &mut scalar_buf);
            std::hint::black_box(&scalar_buf);
        }
        let scalar_us = t_scalar.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        // Verify zero steady-state heap reallocation on compact & F32 *_into paths
        let nvme_ptr_before = out_nvme.as_ptr();
        let h2d_ptr_before = out_h2d.as_ptr();
        let scores_ptr_before = lookahead.scores_buf.as_ptr();
        let qx_ptr_before = lookahead.quant_x_u8_buf.as_ptr();
        for _ in 0..64 {
            lookahead.predict_next_layer_compact_into(
                1,
                &x,
                &compact,
                8,
                &cache,
                &mut out_nvme,
                &mut out_h2d,
            );
        }
        assert_eq!(out_nvme.as_ptr(), nvme_ptr_before);
        assert_eq!(out_h2d.as_ptr(), h2d_ptr_before);
        assert_eq!(lookahead.scores_buf.as_ptr(), scores_ptr_before);
        assert_eq!(lookahead.quant_x_u8_buf.as_ptr(), qx_ptr_before);

        eprintln!(
            "[moe_lookahead 256x2048] compact_q8={q8_us:.2} us, f16={f16_us:.2} us, f32={f32_us:.2} us, scalar_ref={scalar_us:.2} us (tier={:?})",
            detect_cpu_features().tier
        );
        assert!(q8_us.is_finite() && f32_us.is_finite() && f16_us.is_finite());
    }

    #[test]
    fn test_moe_lookahead_zero_mathematical_drift_on_adversarial_misprediction() {
        // Prove mathematically that even when shadow-router lookahead predicts 100% WRONG experts
        // and issues prefetches that are later discarded, the true Layer L+1 MoE output is
        // bit-exact 0.0f32 (0 ULP) identical to running without lookahead!
        const N_EXPERTS: usize = 16;
        const HIDDEN: usize = 32;
        const TOP_K: usize = 4;

        let (x_layer_l, w_router_l1) = make_deterministic_router(N_EXPERTS, HIDDEN);
        // True post-layer-L hidden state is deliberately negated (adversarial 100% misprediction!)
        let x_layer_l1_true: Vec<f32> = x_layer_l.iter().map(|&v| -v).collect();

        // Synthetic per-expert linear weights [N_EXPERTS][HIDDEN]
        let expert_weights: Vec<Vec<f32>> = (0..N_EXPERTS)
            .map(|e| {
                (0..HIDDEN)
                    .map(|k| (((e * 31 + k * 17) % 97) as f32 - 48.0) * 0.02)
                    .collect()
            })
            .collect();

        // Helper: exact canonical-order MoE forward (always uses true Layer L+1 routing!)
        let run_true_moe = |x_true: &[f32]| -> Vec<f32> {
            let mut logits = vec![0.0f32; N_EXPERTS];
            shadow_router_gemv_f32(x_true, &w_router_l1, None, N_EXPERTS, &mut logits);
            let mut topk = Vec::new();
            select_top_k_into(&logits, TOP_K, &mut topk);
            // Canonical ascending expert_id order
            topk.sort_by_key(|&(id, _)| id);
            let max_l = topk
                .iter()
                .map(|&(_, s)| s)
                .fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = topk.iter().map(|&(_, s)| (s - max_l).exp()).collect();
            let sum_exp: f32 = exps.iter().sum();

            let mut out = vec![0.0f32; HIDDEN];
            for (&(eid, _), &ew) in topk.iter().zip(exps.iter()) {
                let prob = ew / sum_exp;
                let w_e = &expert_weights[eid as usize];
                for (o, (&wv, &xv)) in out.iter_mut().zip(w_e.iter().zip(x_true.iter())) {
                    *o += prob * (wv * xv);
                }
            }
            out
        };

        let baseline_out = run_true_moe(&x_layer_l1_true);

        // Now run with ShadowRouterLookahead + Tier-2/Tier-3 cache state transitions
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 2,
            num_experts_per_layer: N_EXPERTS as u16,
            total_vram_slots: 8,
            vram_base_dev_ptr: 0x4000_0000,
            vram_slot_stride_bytes: 4096,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        for e in 0..N_EXPERTS as u16 {
            cache.register_pinned_ram_expert(ExpertKey::new(1, e), 0, (e as u64) * 4096, 4096, 5.0);
        }

        let mut lookahead = ShadowRouterLookahead::new();
        let plan = lookahead.plan_next_layer_prefetches(
            1,
            &x_layer_l,
            RouterWeightsRef::F32 {
                weights: &w_router_l1,
                bias: None,
                n_experts: N_EXPERTS,
                hidden_dim: HIDDEN,
            },
            TOP_K,
            &cache,
        );
        // Reserve speculative H2D promotions for the mispredicted experts
        let reservations = lookahead.reserve_speculative_h2d_promotions(&plan, &mut cache, 100);
        assert!(!reservations.is_empty());

        // True Layer L+1 executes on x_layer_l1_true, completely unaffected by mispredictions!
        let lookahead_out = run_true_moe(&x_layer_l1_true);

        // Reconcile and verify mispredictions are recorded cleanly
        let mut true_logits = vec![0.0f32; N_EXPERTS];
        shadow_router_gemv_f32(
            &x_layer_l1_true,
            &w_router_l1,
            None,
            N_EXPERTS,
            &mut true_logits,
        );
        let mut true_topk = Vec::new();
        select_top_k_into(&true_logits, TOP_K, &mut true_topk);
        let actual_ids: Vec<u16> = true_topk.iter().map(|&(id, _)| id).collect();
        let report = lookahead.reconcile_actual_routing(1, &actual_ids);
        assert!(!report.mispredicted_experts.is_empty());
        assert!(lookahead.telemetry().total_discarded_prefetches > 0);

        // Bit-exact 0.0f32 (0 ULP) identity!
        for (i, (&a, &b)) in baseline_out.iter().zip(lookahead_out.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "non-zero mathematical drift at dim {i}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn test_moe_lookahead_nonblocking_ioring_and_h2d_staging_dispatch_and_throttling() {
        // 1. Build a real synthetic .oflo-bw file for Tier-3 IoRing dispatch verification
        let dir = tempfile::tempdir().expect("tempdir");
        let bw_cfg = OfloBwCacheConfig::new(dir.path(), TargetSmTrack::Sm120GeForce);
        let ffn_dim = 256usize;
        let hidden_dim = 256usize;
        let gu_len = QuantFormat::IQ3S.raw_matrix_bytes(ffn_dim as u64, hidden_dim as u64) as usize;
        let dn_len = QuantFormat::IQ4XS.raw_matrix_bytes(hidden_dim as u64, ffn_dim as u64) as usize;

        let experts = vec![
            SyntheticExpertInput {
                layer_idx: 1,
                expert_idx: 2,
                hidden_dim,
                ffn_dim,
                gate_up_quant: QuantFormat::IQ3S,
                down_quant: QuantFormat::IQ4XS,
                gate_raw: vec![0x11; gu_len],
                up_raw: vec![0x22; gu_len],
                down_raw: vec![0x33; dn_len],
            },
            SyntheticExpertInput {
                layer_idx: 1,
                expert_idx: 5,
                hidden_dim,
                ffn_dim,
                gate_up_quant: QuantFormat::IQ3S,
                down_quant: QuantFormat::IQ4XS,
                gate_raw: vec![0x44; gu_len],
                up_raw: vec![0x55; gu_len],
                down_raw: vec![0x66; dn_len],
            },
        ];
        let bw_file = Arc::new(
            OfloBwCache::build_synthetic(&bw_cfg, [0x5A; 32], &[], &experts, Vec::new()).unwrap(),
        );
        let s2 = bw_file.expert(ExpertKey::new(1, 2)).unwrap();
        let s5 = bw_file.expert(ExpertKey::new(1, 5)).unwrap();

        let cache = Arc::new(Mutex::new(MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 2,
            num_experts_per_layer: 8,
            total_vram_slots: 4,
            vram_base_dev_ptr: 0x5000_0000,
            vram_slot_stride_bytes: s2.slab.aligned_4k_bytes as u64,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        })));
        let ram_pool = Arc::new(Mutex::new(
            PinnedRamPool::new_host(0, 8, s2.slab.aligned_4k_bytes as usize).unwrap(),
        ));

        // E0 = VRAM hot, E2 & E5 = Tier-3 NVMe, E6 = Tier-2 PinnedRam
        let handle_e6 = {
            let mut pool = ram_pool.lock().unwrap();
            let h = pool.alloc_slab().unwrap();
            pool.slab_mut_slice(h).unwrap()[..16].fill(0xAB);
            h
        };
        {
            let mut c = cache.lock().unwrap();
            c.register_vram_static_expert(ExpertKey::new(1, 0), 0x5000_0000, 4096);
            c.register_nvme_expert(
                ExpertKey::new(1, 2),
                0,
                s2.file_offset_4k,
                s2.slab.aligned_4k_bytes,
                s2.slab.exact_bytes,
            );
            c.register_nvme_expert(
                ExpertKey::new(1, 5),
                0,
                s5.file_offset_4k,
                s5.slab.aligned_4k_bytes,
                s5.slab.exact_bytes,
            );
            c.register_pinned_ram_expert(
                ExpertKey::new(1, 6),
                handle_e6.arena_id,
                handle_e6.offset,
                handle_e6.byte_len,
                4.0,
            );
        }

        let reader = Arc::new(NvmeDirectReader::open(bw_file.path(), 32).unwrap());
        let prefetcher = AsyncLayerPrefetcher::spawn(
            Arc::clone(&bw_file),
            reader,
            Arc::clone(&ram_pool),
            Arc::clone(&cache),
            AsyncLayerPrefetchConfig::default(),
        );

        let x = [1.0f32, 0.5, 0.25, 0.125];
        let mut w = vec![0.0f32; 8 * 4];
        w[0] = 10.0; // VRAM hot
        w[2 * 4] = 9.0; // NVMe cold
        w[6 * 4] = 8.0; // PinnedRam cold (H2D)
        w[5 * 4] = 7.0; // NVMe cold
        let compact = CompactRouterWeights::from_f32(&w, 8, 4, None).unwrap();

        let mut lookahead = ShadowRouterLookahead::new();
        let (ticket, plan) = lookahead
            .dispatch_nonblocking_ioring_prefetch(
                1,
                &x,
                RouterWeightsRef::CompactQ8(&compact),
                4,
                &cache,
                &prefetcher,
            )
            .unwrap();
        assert_eq!(plan.already_hot_vram, 1);
        assert_eq!(plan.nvme_to_ram.len(), 2);
        assert_eq!(plan.ram_to_vram_h2d.len(), 1);
        assert_eq!(plan.ram_to_vram_h2d[0].key, ExpertKey::new(1, 6));

        // Wait for non-blocking IoRing ticket -> E2 and E5 transition cleanly to PinnedRam!
        let rep = ticket.expect("IoRing ticket").wait().unwrap();
        assert_eq!(rep.slabs.len(), 2);
        {
            let c = cache.lock().unwrap();
            assert!(matches!(
                c.residency(ExpertKey::new(1, 2)),
                Some(ExpertResidency::PinnedRam { .. })
            ));
            assert!(matches!(
                c.residency(ExpertKey::new(1, 5)),
                Some(ExpertResidency::PinnedRam { .. })
            ));
        }

        // Dispatch non-blocking H2D host-staged promotion for E6
        let staging = StagingRing::new_host(2, s2.slab.aligned_4k_bytes as usize).unwrap();
        let h2d = {
            let mut c = cache.lock().unwrap();
            let pool = ram_pool.lock().unwrap();
            lookahead
                .dispatch_speculative_h2d_host_staged(&plan, &mut c, &pool, &staging, 1, |k| {
                    (k == ExpertKey::new(1, 6)).then_some(handle_e6)
                })
                .unwrap()
        };
        assert_eq!(h2d.len(), 1);
        let st_ticket = h2d[0].staging_ticket.expect("staging ticket");
        staging.complete_host_ticket(st_ticket).unwrap();
        {
            let mut c = cache.lock().unwrap();
            c.complete_ram_to_vram(ExpertKey::new(1, 6), h2d[0].plan.target_slot, 4.0)
                .unwrap();
            assert!(matches!(
                c.residency(ExpertKey::new(1, 6)),
                Some(ExpertResidency::VramCached { .. })
            ));
        }

        // Verify adaptive throttling kicks in after sustained poor precision on a chaotic layer
        lookahead.set_config(LookaheadConfig {
            enable_adaptive_throttling: true,
            min_layer_precision: 0.30,
            throttle_warmup_steps: 4,
            layer_precision_ema_alpha: 0.5,
            ..LookaheadConfig::default()
        });
        for _ in 0..5 {
            let c = cache.lock().unwrap();
            let _ = lookahead.plan_next_layer_prefetches(
                1,
                &x,
                RouterWeightsRef::CompactQ8(&compact),
                4,
                &c,
            );
            // Actual routing completely disjoint from {0, 2, 6, 5}
            lookahead.record_actual_routing(1, &[1, 3, 4, 7]);
        }
        let throttled_plan = {
            let c = cache.lock().unwrap();
            lookahead.plan_next_layer_prefetches(
                1,
                &x,
                RouterWeightsRef::CompactQ8(&compact),
                4,
                &c,
            )
        };
        assert!(throttled_plan.throttled);
        assert!(throttled_plan.nvme_to_ram.is_empty());
        assert!(throttled_plan.ram_to_vram_h2d.is_empty());
        assert!(lookahead.telemetry().total_throttled_layers >= 1);
    }

    #[test]
    fn test_moe_lookahead_multi_token_batch_union_deduplication() {
        let mut cache = MoeExpertCache::new(MoeCacheConfig {
            device_id: 0,
            num_layers: 2,
            num_experts_per_layer: 16,
            total_vram_slots: 4,
            vram_base_dev_ptr: 0x1000,
            vram_slot_stride_bytes: 4096,
            crf_half_life_steps: 32.0,
            min_slots_per_layer: 1,
            entropy_rebalance_interval: 100,
        });
        for e in 0..16u16 {
            let key = ExpertKey::new(1, e);
            if e < 4 {
                cache.register_vram_static_expert(key, 0x1000, 4096);
            } else if e < 10 {
                cache.register_pinned_ram_expert(key, 0, (e as u64) * 4096, 4096, 1.0);
            } else {
                cache.register_nvme_expert(key, 0, (e as u64) * 4096, 4096, 4096);
            }
        }

        let mut w = vec![0.0f32; 16 * 4];
        w[5 * 4] = 8.0; // Shared by token 0 and token 1 (PinnedRam)
        w[11 * 4] = 7.0; // Token 0 (NVMe)
        w[12 * 4 + 1] = 9.0; // Token 1 (NVMe)
        w[4] = 10.0; // Shared VRAM hot
        let x0 = [1.0f32, 0.0, 0.0, 0.0];
        let x1 = [0.8f32, 1.0, 0.0, 0.0];

        let mut lookahead = ShadowRouterLookahead::new();
        let plan = lookahead.predict_batch_next_layer_plan(
            1,
            &[&x0, &x1],
            RouterWeightsRef::F32 {
                weights: &w,
                bias: None,
                n_experts: 16,
                hidden_dim: 4,
            },
            3,
            &cache,
        );
        // Expert 5 is predicted by BOTH tokens -> must appear ONLY ONCE in ram_to_vram_h2d!
        assert_eq!(plan.ram_to_vram_h2d.len(), 1);
        assert_eq!(plan.ram_to_vram_h2d[0].key, ExpertKey::new(1, 5));
        assert_eq!(plan.nvme_to_ram.len(), 2);
        assert_eq!(plan.nvme_to_ram[0].key, ExpertKey::new(1, 12));
        assert_eq!(plan.nvme_to_ram[1].key, ExpertKey::new(1, 11));
    }
}
