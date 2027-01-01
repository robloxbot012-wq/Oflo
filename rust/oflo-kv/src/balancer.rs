//! Dynamic Idle-KV-to-MoE-Cache VRAM Rebalancer (`W4-S09`).
//!
//! Tracks live active continuous-batching slot context pages against reserved `PagedKvPool`
//! capacity, safely lending `+512..2048 MiB` of idle KV page slabs into `oflo-tier`'s hot
//! MoE expert cache during short-context turns, and cleanly reclaiming pages with hysteresis
//! and zero-stall release-before-reserve eviction callbacks before long-context prefill bursts
//! or Windows DXGI WDDM desktop VRAM pressure.
//!
//! # Hard Zero-Spill Invariants
//! 1. `kv_budget_bytes + moe_budget_bytes <= effective_pool_bytes` after every transition.
//! 2. When bound to [`WddmVramBudget`], every transfer executes **release before reserve** so
//!    transient peak VRAM never crosses `wddm.hard_ceiling_bytes()` (`0.0 MiB` Windows WDDM
//!    Shared GPU Memory spill!).

use crate::paged_pool::{PagedKvPool, PagedKvStats};
use crate::{KvDeviceBackend, SeqId};
use oflo_tensor::{VramAllocationKind, WddmVramBudget};
use std::collections::HashMap;

const MIB: u64 = 1024 * 1024;

/// Configuration invariants for [`VramBalancer`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramBalanceConfig {
    /// Total dynamic VRAM pool shared exclusively between KV cache and MoE hot-expert cache.
    pub total_shared_pool_bytes: u64,
    /// Hard minimum VRAM floor reserved for active KV decode.
    pub min_kv_bytes: u64,
    /// Hard minimum VRAM floor reserved for MoE hot experts.
    pub min_moe_bytes: u64,
    /// Transfer granularity (e.g. 64 MiB slabs) avoiding VRAM fragmentation.
    pub slab_granularity_bytes: u64,
    /// Desired free KV headroom multiplier above active KV bytes (e.g. 0.25 = 25% headroom).
    pub kv_headroom_ratio: f32,
    /// Minimum MoE VRAM miss rate (`0.0..=1.0`) required to justify donating idle KV slabs.
    pub moe_miss_donate_threshold: f32,
    /// High MoE miss rate threshold above which cold radix prefix pages may also be evicted.
    pub moe_miss_evict_radix_threshold: f32,
    /// Cooldown in decode steps between non-urgent rebalances (anti-thrash hysteresis).
    pub cooldown_steps: u64,
    /// Minimum transfer deadband in bytes (e.g. 64 MiB).
    pub min_transfer_bytes: u64,
}

impl VramBalanceConfig {
    /// Dynamic hardware-agnostic preset scaling `min_kv_bytes`, `min_moe_bytes`, and
    /// transfer granularity proportionally to `total_shared_pool_bytes` (8 GB to 96+ GB GPUs).
    pub const fn dynamic_default(total_shared_pool_bytes: u64) -> Self {
        let min_kv = {
            let pct = total_shared_pool_bytes / 16; // ~6.25%
            if pct < 64 * MIB {
                64 * MIB
            } else if pct > 512 * MIB {
                512 * MIB
            } else {
                pct
            }
        };
        let min_moe = {
            let pct = total_shared_pool_bytes / 10; // ~10%
            if pct < 128 * MIB {
                128 * MIB
            } else if pct > 1024 * MIB {
                1024 * MIB
            } else {
                pct
            }
        };
        let slab = if total_shared_pool_bytes < 4096 * MIB {
            32 * MIB
        } else {
            64 * MIB
        };
        Self {
            total_shared_pool_bytes,
            min_kv_bytes: min_kv,
            min_moe_bytes: min_moe,
            slab_granularity_bytes: slab,
            kv_headroom_ratio: 0.25,
            moe_miss_donate_threshold: 0.03,
            moe_miss_evict_radix_threshold: 0.12,
            cooldown_steps: 32,
            min_transfer_bytes: slab,
        }
    }

    /// Backwards-compatible preset for ~11.5 GiB shared KV+MoE pools (kept for existing callers).
    pub const fn rtx5080_qwen4_default(total_shared_pool_bytes: u64) -> Self {
        Self {
            total_shared_pool_bytes,
            min_kv_bytes: 256 * MIB,
            min_moe_bytes: 512 * MIB,
            slab_granularity_bytes: 64 * MIB,
            kv_headroom_ratio: 0.25,
            moe_miss_donate_threshold: 0.03,
            moe_miss_evict_radix_threshold: 0.12,
            cooldown_steps: 32,
            min_transfer_bytes: 64 * MIB,
        }
    }
}

/// Optional hysteresis & anti-thrash policy governing continuous-batching donations,
/// proactive prefill reclamation, and post-WDDM-shrink recovery.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramHysteresisPolicy {
    /// Consecutive eligible evaluations required before donating idle KV slabs to MoE.
    /// Defaults to `1` (immediate donation after cooldown); increase to `4..8` under bursty
    /// multi-slot traffic to ignore 1-step idle blips.
    pub donate_sustain_steps: u32,
    /// Upper bound on cumulative idle-KV bytes lent above initial MoE budget (`+512..2048 MiB`).
    pub max_moe_bonus_bytes: u64,
    /// Proactive reclamation high watermark (`0.0..=1.0`): once `(kv_active + pending_prefill)`
    /// reaches this fraction of `kv_budget_bytes`, reclaim MoE -> KV ahead of OOM.
    pub proactive_reclaim_watermark: f32,
    /// EWMA smoothing factor (`0.0 < alpha <= 1.0`) for `moe_miss_rate` (`1.0` = raw sample).
    pub miss_rate_ewma_alpha: f32,
    /// Cooldown steps after a DXGI WDDM shrink before re-expanding pool capacity on recovery.
    pub wddm_restore_cooldown_steps: u64,
}

impl Default for VramHysteresisPolicy {
    fn default() -> Self {
        Self {
            donate_sustain_steps: 1,
            max_moe_bonus_bytes: 2048 * MIB,
            proactive_reclaim_watermark: 0.85,
            miss_rate_ewma_alpha: 1.0,
            wddm_restore_cooldown_steps: 16,
        }
    }
}

impl VramHysteresisPolicy {
    /// Continuous-batching production preset tuned to suppress multi-slot churn oscillations
    /// while lending up to `+2048 MiB` idle KV slabs during short-context turns.
    pub const fn continuous_batching_default() -> Self {
        Self {
            donate_sustain_steps: 4,
            max_moe_bonus_bytes: 2048 * MIB,
            proactive_reclaim_watermark: 0.80,
            miss_rate_ewma_alpha: 0.35,
            wddm_restore_cooldown_steps: 32,
        }
    }
}

/// Live per-sequence context page reservation tracked across continuous-batching turns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotContextUsage {
    pub seq_id: SeqId,
    /// Active non-evictable KV pages currently held by this running sequence.
    pub active_pages: usize,
    /// Incoming prompt prefill pages queued before prefill launches.
    pub pending_prefill_pages: usize,
    /// Last decode/scheduler step when this slot's usage was updated.
    pub last_updated_step: u64,
}

/// Real-time telemetry snapshot passed to [`VramBalancer::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramTelemetrySample {
    pub step: u64,
    /// Active non-evictable KV bytes currently owned by running sequences.
    pub kv_active_bytes: u64,
    /// Idle radix-cached KV bytes that can be evicted if MoE needs more VRAM.
    pub kv_radix_cached_bytes: u64,
    /// Immediately free KV bytes in the KV pool.
    pub kv_free_bytes: u64,
    /// Incoming prompt prefill KV bytes queued in the scheduler (protects TTFT!).
    pub pending_prefill_kv_bytes: u64,
    /// Exponentially smoothed MoE VRAM cache miss rate (`0.0..=1.0`).
    pub moe_miss_rate: f32,
    /// Live DXGI WDDM delta (`< 0` means desktop apps claimed VRAM and we must shed immediately).
    pub wddm_available_delta_bytes: i64,
}

/// Concrete rebalancing directive returned by [`VramBalancer::evaluate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RebalanceAction {
    Hold,
    /// Donate idle KV slabs to MoE hot-expert cache (`+512..2048 MiB` on short turns).
    ShiftKvToMoe {
        bytes: u64,
        evict_radix_bytes: u64,
    },
    /// Reclaim VRAM from MoE hot-expert cache back to KV pool (urgent bypasses cooldown).
    ShiftMoeToKv {
        bytes: u64,
        urgent: bool,
    },
    /// Emergency shrink in response to DXGI WDDM VRAM pressure (guarantees 0 MiB shared spill).
    ShrinkForWddm {
        kv_shrink_bytes: u64,
        moe_shrink_bytes: u64,
    },
}

/// Cumulative metrics for observability and tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VramBalancerMetrics {
    pub kv_budget_bytes: u64,
    pub moe_budget_bytes: u64,
    pub effective_pool_bytes: u64,
    pub total_kv_to_moe_bytes: u64,
    pub total_moe_to_kv_bytes: u64,
    pub peak_moe_bonus_bytes: u64,
    pub rebalance_count: u64,
    pub wddm_shrink_count: u64,
}

/// Point-in-time diagnostic view of continuous-batching slot pages, lending state,
/// and hysteresis counters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VramBalancerSnapshot {
    pub kv_budget_bytes: u64,
    pub moe_budget_bytes: u64,
    pub effective_pool_bytes: u64,
    pub lent_kv_bytes: u64,
    pub active_slot_count: usize,
    pub total_active_slot_pages: usize,
    pub total_pending_prefill_pages: usize,
    pub smoothed_moe_miss_rate: f32,
    pub consecutive_donate_eligible: u32,
    pub proactive_reclaim_count: u64,
    pub wddm_restore_count: u64,
}

/// Zero-stall eviction & slab transfer callbacks invoked in strict release-before-reserve
/// order so transient peak VRAM never crosses [`WddmVramBudget::hard_ceiling_bytes`].
pub trait VramRebalanceSink {
    /// Evicts up to `target_bytes` of cold/idle radix prefix KV pages back to the free list.
    /// Returns the actual number of bytes freed.
    fn evict_radix_kv_bytes(&mut self, target_bytes: u64) -> u64;

    /// Detaches up to `target_bytes` of free KV page slabs (e.g. `PagedKvPool::lend_free_pages`)
    /// so their VRAM can be lent to `oflo-tier`'s hot MoE expert cache. Returns actual bytes lent.
    fn lend_kv_slab_bytes(&mut self, target_bytes: u64) -> u64;

    /// Evicts up to `target_bytes` of lowest-priority MoE expert slots (LFU-CRF, zero-stall)
    /// BEFORE KV slabs are reclaimed or WDDM shrinks. Returns actual bytes released from MoE.
    fn evict_moe_cache_bytes(&mut self, target_bytes: u64, urgent: bool) -> u64;

    /// Reclaims up to `target_bytes` of previously lent KV pages back into `PagedKvPool`
    /// (`PagedKvPool::reclaim_lent_pages`). Returns actual bytes restored to KV.
    fn reclaim_kv_slab_bytes(&mut self, target_bytes: u64) -> u64;

    /// Admits newly available `bytes` into `oflo-tier`'s MoE hot-expert cache pool.
    fn grow_moe_cache_bytes(&mut self, bytes: u64);
}

/// Realized transfer summary returned by [`VramBalancer::rebalance_and_apply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppliedRebalanceReport {
    pub action: RebalanceAction,
    pub radix_evicted_bytes: u64,
    pub kv_lent_bytes: u64,
    pub kv_reclaimed_bytes: u64,
    pub moe_evicted_bytes: u64,
    pub moe_grown_bytes: u64,
    pub wddm_committed_after_bytes: u64,
    pub wddm_hard_ceiling_bytes: u64,
}

/// Operation dispatched to `oflo-tier`'s MoE hot-expert cache by [`PagedKvRebalanceSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeCacheOp {
    /// Evict up to `bytes` of lowest-priority MoE slots (returns actual bytes freed).
    Evict { bytes: u64, urgent: bool },
    /// Grow MoE hot-expert cache capacity by `bytes` (returns accepted bytes).
    Grow { bytes: u64 },
}

/// Adapter wiring a live [`PagedKvPool`] directly to [`VramBalancer::rebalance_and_apply`]
/// alongside zero-stall closures for radix KV eviction and `oflo-tier` MoE cache resize.
pub struct PagedKvRebalanceSink<'a, B, FRadix, FMoe>
where
    B: KvDeviceBackend,
    FRadix: FnMut(u64) -> u64,
    FMoe: FnMut(MoeCacheOp) -> u64,
{
    pub pool: &'a mut PagedKvPool<B>,
    pub on_evict_radix: FRadix,
    pub on_moe: FMoe,
}

impl<B, FRadix, FMoe> VramRebalanceSink for PagedKvRebalanceSink<'_, B, FRadix, FMoe>
where
    B: KvDeviceBackend,
    FRadix: FnMut(u64) -> u64,
    FMoe: FnMut(MoeCacheOp) -> u64,
{
    fn evict_radix_kv_bytes(&mut self, target_bytes: u64) -> u64 {
        if target_bytes == 0 {
            return 0;
        }
        (self.on_evict_radix)(target_bytes)
    }

    fn lend_kv_slab_bytes(&mut self, target_bytes: u64) -> u64 {
        let stride = self.pool.stats().page_stride_bytes as u64;
        if stride == 0 || target_bytes < stride {
            return 0;
        }
        let max_pages = (target_bytes / stride) as usize;
        let (_pages, bytes) = self.pool.lend_free_pages(max_pages);
        bytes
    }

    fn evict_moe_cache_bytes(&mut self, target_bytes: u64, urgent: bool) -> u64 {
        if target_bytes == 0 {
            return 0;
        }
        (self.on_moe)(MoeCacheOp::Evict {
            bytes: target_bytes,
            urgent,
        })
    }

    fn reclaim_kv_slab_bytes(&mut self, target_bytes: u64) -> u64 {
        let stride = self.pool.stats().page_stride_bytes as u64;
        if stride == 0 || target_bytes < stride {
            return 0;
        }
        let max_pages = (target_bytes / stride) as usize;
        let (_pages, bytes) = self.pool.reclaim_lent_pages(max_pages);
        bytes
    }

    fn grow_moe_cache_bytes(&mut self, bytes: u64) {
        if bytes > 0 {
            let _ = (self.on_moe)(MoeCacheOp::Grow { bytes });
        }
    }
}

/// Hysteresis-guarded dynamic KV-vs-MoE VRAM rebalancer with live continuous-batching
/// slot context page tracking, zero-stall eviction callbacks, and hard DXGI WDDM clamping.
pub struct VramBalancer {
    config: VramBalanceConfig,
    hysteresis: VramHysteresisPolicy,
    effective_pool_bytes: u64,
    initial_moe_budget_bytes: u64,
    kv_budget_bytes: u64,
    moe_budget_bytes: u64,
    lent_kv_bytes: u64,
    last_rebalance_step: Option<u64>,
    last_wddm_shrink_step: Option<u64>,
    smoothed_moe_miss_rate: Option<f32>,
    consecutive_donate_eligible: u32,
    proactive_reclaim_count: u64,
    wddm_restore_count: u64,
    page_stride_bytes: usize,
    active_slots: HashMap<SeqId, SlotContextUsage>,
    total_active_slot_pages: usize,
    total_pending_prefill_pages: usize,
    metrics: VramBalancerMetrics,
}

impl VramBalancer {
    /// Initializes the balancer with `initial_kv_bytes` and gives the remainder of
    /// `config.total_shared_pool_bytes` to MoE hot-expert cache.
    pub fn new(config: VramBalanceConfig, initial_kv_bytes: u64) -> Self {
        let clamped_kv = initial_kv_bytes
            .max(config.min_kv_bytes)
            .min(config.total_shared_pool_bytes.saturating_sub(config.min_moe_bytes));
        let moe = config.total_shared_pool_bytes.saturating_sub(clamped_kv);
        Self {
            config,
            hysteresis: VramHysteresisPolicy::default(),
            effective_pool_bytes: config.total_shared_pool_bytes,
            initial_moe_budget_bytes: moe,
            kv_budget_bytes: clamped_kv,
            moe_budget_bytes: moe,
            lent_kv_bytes: 0,
            last_rebalance_step: None,
            last_wddm_shrink_step: None,
            smoothed_moe_miss_rate: None,
            consecutive_donate_eligible: 0,
            proactive_reclaim_count: 0,
            wddm_restore_count: 0,
            page_stride_bytes: 0,
            active_slots: HashMap::new(),
            total_active_slot_pages: 0,
            total_pending_prefill_pages: 0,
            metrics: VramBalancerMetrics {
                kv_budget_bytes: clamped_kv,
                moe_budget_bytes: moe,
                effective_pool_bytes: config.total_shared_pool_bytes,
                ..Default::default()
            },
        }
    }

    /// Configures hysteresis / anti-thrash parameters for continuous batching.
    pub fn with_hysteresis(mut self, hysteresis: VramHysteresisPolicy) -> Self {
        self.hysteresis = hysteresis;
        self
    }

    /// Sets the `PagedKvPool` page stride (bytes per 16-token KV page) used to translate
    /// tracked per-slot pages into exact VRAM bytes.
    pub fn with_page_stride_bytes(mut self, page_stride_bytes: usize) -> Self {
        self.page_stride_bytes = page_stride_bytes;
        self
    }

    #[inline]
    pub fn set_hysteresis(&mut self, hysteresis: VramHysteresisPolicy) {
        self.hysteresis = hysteresis;
    }

    #[inline]
    pub fn set_page_stride_bytes(&mut self, page_stride_bytes: usize) {
        self.page_stride_bytes = page_stride_bytes;
    }

    #[inline]
    pub fn config(&self) -> VramBalanceConfig {
        self.config
    }

    #[inline]
    pub fn hysteresis(&self) -> VramHysteresisPolicy {
        self.hysteresis
    }

    #[inline]
    pub fn kv_budget_bytes(&self) -> u64 {
        self.kv_budget_bytes
    }

    #[inline]
    pub fn moe_budget_bytes(&self) -> u64 {
        self.moe_budget_bytes
    }

    #[inline]
    pub fn effective_pool_bytes(&self) -> u64 {
        self.effective_pool_bytes
    }

    #[inline]
    pub fn lent_kv_bytes(&self) -> u64 {
        self.lent_kv_bytes
    }

    #[inline]
    pub fn metrics(&self) -> VramBalancerMetrics {
        self.metrics
    }

    #[inline]
    pub fn active_slot_count(&self) -> usize {
        self.active_slots.len()
    }

    #[inline]
    pub fn total_active_slot_pages(&self) -> usize {
        self.total_active_slot_pages
    }

    #[inline]
    pub fn total_pending_prefill_pages(&self) -> usize {
        self.total_pending_prefill_pages
    }

    /// Returns a diagnostic snapshot of current budgets, slot page counts, and hysteresis state.
    pub fn snapshot(&self) -> VramBalancerSnapshot {
        VramBalancerSnapshot {
            kv_budget_bytes: self.kv_budget_bytes,
            moe_budget_bytes: self.moe_budget_bytes,
            effective_pool_bytes: self.effective_pool_bytes,
            lent_kv_bytes: self.lent_kv_bytes,
            active_slot_count: self.active_slots.len(),
            total_active_slot_pages: self.total_active_slot_pages,
            total_pending_prefill_pages: self.total_pending_prefill_pages,
            smoothed_moe_miss_rate: self.smoothed_moe_miss_rate.unwrap_or(0.0),
            consecutive_donate_eligible: self.consecutive_donate_eligible,
            proactive_reclaim_count: self.proactive_reclaim_count,
            wddm_restore_count: self.wddm_restore_count,
        }
    }

    // -----------------------------------------------------------------------
    // Continuous-Batching Live Slot Context Page Tracking (O(1) Aggregates)
    // -----------------------------------------------------------------------

    /// Records or updates live active & queued-prefill KV page counts for `seq_id`.
    pub fn upsert_slot_pages(
        &mut self,
        seq_id: SeqId,
        active_pages: usize,
        pending_prefill_pages: usize,
        step: u64,
    ) {
        let entry = SlotContextUsage {
            seq_id,
            active_pages,
            pending_prefill_pages,
            last_updated_step: step,
        };
        if let Some(prev) = self.active_slots.insert(seq_id, entry) {
            self.total_active_slot_pages = self
                .total_active_slot_pages
                .saturating_sub(prev.active_pages)
                .saturating_add(active_pages);
            self.total_pending_prefill_pages = self
                .total_pending_prefill_pages
                .saturating_sub(prev.pending_prefill_pages)
                .saturating_add(pending_prefill_pages);
        } else {
            self.total_active_slot_pages = self.total_active_slot_pages.saturating_add(active_pages);
            self.total_pending_prefill_pages = self
                .total_pending_prefill_pages
                .saturating_add(pending_prefill_pages);
        }
    }

    /// Declares an incoming prompt prefill burst for `seq_id` BEFORE KV page allocation starts,
    /// allowing [`VramBalancer::rebalance_and_apply`] to reclaim lent slabs with zero stall.
    pub fn reserve_burst_prefill_pages(&mut self, seq_id: SeqId, incoming_pages: usize, step: u64) {
        let cur_active = self
            .active_slots
            .get(&seq_id)
            .map_or(0, |s| s.active_pages);
        let cur_pending = self
            .active_slots
            .get(&seq_id)
            .map_or(0, |s| s.pending_prefill_pages);
        self.upsert_slot_pages(
            seq_id,
            cur_active,
            cur_pending.saturating_add(incoming_pages),
            step,
        );
    }

    /// Marks `seq_id`'s prefill complete, promoting pending pages into committed `active_pages`.
    pub fn complete_slot_prefill(&mut self, seq_id: SeqId, committed_pages: usize, step: u64) {
        self.upsert_slot_pages(seq_id, committed_pages, 0, step);
    }

    /// Releases a finished or aborted continuous-batching slot and decrements aggregate pages.
    pub fn remove_slot(&mut self, seq_id: SeqId) -> Option<SlotContextUsage> {
        let removed = self.active_slots.remove(&seq_id)?;
        self.total_active_slot_pages = self
            .total_active_slot_pages
            .saturating_sub(removed.active_pages);
        self.total_pending_prefill_pages = self
            .total_pending_prefill_pages
            .saturating_sub(removed.pending_prefill_pages);
        Some(removed)
    }

    /// Synthesizes a [`VramTelemetrySample`] from live [`PagedKvStats`], tracked continuous-batching
    /// slot pages, radix cache occupancy, MoE miss rate, and optional live [`WddmVramBudget`].
    pub fn build_telemetry_from_pool(
        &self,
        step: u64,
        pool_stats: PagedKvStats,
        kv_radix_cached_bytes: u64,
        moe_miss_rate: f32,
        wddm_budget: Option<&WddmVramBudget>,
    ) -> VramTelemetrySample {
        let stride = if pool_stats.page_stride_bytes > 0 {
            pool_stats.page_stride_bytes as u64
        } else {
            self.page_stride_bytes as u64
        };
        let pool_alloc_bytes = (pool_stats.allocated_pages as u64).saturating_mul(stride);
        let tracked_active_bytes = (self.total_active_slot_pages as u64).saturating_mul(stride);
        // Active non-evictable KV bytes = max(tracked live slots, pool allocated minus evictable radix)
        let kv_active_bytes =
            tracked_active_bytes.max(pool_alloc_bytes.saturating_sub(kv_radix_cached_bytes));
        let kv_free_bytes = (pool_stats.free_pages as u64).saturating_mul(stride);
        let pending_prefill_kv_bytes =
            (self.total_pending_prefill_pages as u64).saturating_mul(stride);

        let wddm_available_delta_bytes = match wddm_budget {
            Some(w) => {
                let excess = w.excess_over_ceiling();
                if excess > 0 {
                    -(excess.min(i64::MAX as u64) as i64)
                } else {
                    w.remaining_bytes().min(i64::MAX as u64) as i64
                }
            }
            None => 0,
        };

        VramTelemetrySample {
            step,
            kv_active_bytes,
            kv_radix_cached_bytes,
            kv_free_bytes,
            pending_prefill_kv_bytes,
            moe_miss_rate,
            wddm_available_delta_bytes,
        }
    }

    // -----------------------------------------------------------------------
    // Core Evaluation & Hysteresis State Machine
    // -----------------------------------------------------------------------

    #[inline]
    fn align_down_slab(&self, bytes: u64) -> u64 {
        let g = self.config.slab_granularity_bytes.max(1);
        (bytes / g) * g
    }

    #[inline]
    fn align_up_slab(&self, bytes: u64) -> u64 {
        let g = self.config.slab_granularity_bytes.max(1);
        bytes.div_ceil(g) * g
    }

    #[inline]
    fn update_miss_rate(&mut self, raw_miss: f32) -> f32 {
        let clamped = raw_miss.clamp(0.0, 1.0);
        let alpha = self.hysteresis.miss_rate_ewma_alpha.clamp(0.01, 1.0);
        let next = match self.smoothed_moe_miss_rate {
            Some(prev) if alpha < 1.0 => prev * (1.0 - alpha) + clamped * alpha,
            _ => clamped,
        };
        self.smoothed_moe_miss_rate = Some(next);
        next
    }

    /// Evaluates live KV + MoE + DXGI telemetry and transitions budgets atomically.
    ///
    /// Strict invariant enforced on every return:
    /// `self.kv_budget_bytes + self.moe_budget_bytes <= self.effective_pool_bytes`.
    pub fn evaluate(&mut self, sample: VramTelemetrySample) -> RebalanceAction {
        let eff_miss_rate = self.update_miss_rate(sample.moe_miss_rate);

        // 1. Highest priority: DXGI WDDM pressure shrink (never allow shared GPU memory spill!)
        if sample.wddm_available_delta_bytes < 0 {
            self.consecutive_donate_eligible = 0;
            let deficit = sample.wddm_available_delta_bytes.unsigned_abs();
            let shrink_total = self.align_up_slab(deficit).min(self.effective_pool_bytes);
            // Shed MoE cache first, then free/radix KV pages if needed (protecting active KV)
            let moe_shed = shrink_total.min(self.moe_budget_bytes);
            let rem = shrink_total.saturating_sub(moe_shed);
            let kv_shed = rem.min(self.kv_budget_bytes.saturating_sub(sample.kv_active_bytes));

            self.moe_budget_bytes -= moe_shed;
            self.kv_budget_bytes -= kv_shed;
            self.lent_kv_bytes = self.lent_kv_bytes.saturating_sub(moe_shed);
            self.effective_pool_bytes = self.kv_budget_bytes + self.moe_budget_bytes;
            self.last_rebalance_step = Some(sample.step);
            self.last_wddm_shrink_step = Some(sample.step);
            self.metrics.wddm_shrink_count += 1;
            self.sync_metrics();
            return RebalanceAction::ShrinkForWddm {
                kv_shrink_bytes: kv_shed,
                moe_shrink_bytes: moe_shed,
            };
        } else if sample.wddm_available_delta_bytes > 0
            && self.effective_pool_bytes < self.config.total_shared_pool_bytes
        {
            let restore_ready = self.last_wddm_shrink_step.is_none_or(|last| {
                sample.step.saturating_sub(last) >= self.hysteresis.wddm_restore_cooldown_steps
            });
            if restore_ready {
                let restore = (sample.wddm_available_delta_bytes as u64)
                    .min(self.config.total_shared_pool_bytes - self.effective_pool_bytes);
                let aligned = self.align_down_slab(restore);
                if aligned > 0 {
                    self.effective_pool_bytes += aligned;
                    self.moe_budget_bytes += aligned;
                    self.wddm_restore_count += 1;
                    self.sync_metrics();
                }
            }
        }

        // Compute target KV demand including headroom + incoming prefill burst
        let headroom = ((sample.kv_active_bytes as f64) * (self.config.kv_headroom_ratio as f64))
            .ceil() as u64;
        let urgent_kv_need = sample
            .kv_active_bytes
            .saturating_add(sample.pending_prefill_kv_bytes);
        let desired_kv_min = urgent_kv_need
            .saturating_add(headroom)
            .max(self.config.min_kv_bytes);

        let watermark_threshold = ((self.kv_budget_bytes as f64)
            * (self.hysteresis.proactive_reclaim_watermark.clamp(0.1, 1.0) as f64))
            .floor() as u64;
        let proactive_triggered =
            sample.pending_prefill_kv_bytes > 0 && urgent_kv_need >= watermark_threshold;

        // 2. Urgent / proactive KV protection (urgent bypasses cooldown to prevent KV OOM or prefill stall!)
        if desired_kv_min > self.kv_budget_bytes || proactive_triggered {
            self.consecutive_donate_eligible = 0;
            let target_kv = desired_kv_min.max(
                urgent_kv_need.saturating_add(self.config.slab_granularity_bytes),
            );
            let deficit = target_kv.saturating_sub(self.kv_budget_bytes);
            let need = self.align_up_slab(deficit);
            let max_from_moe = self
                .moe_budget_bytes
                .saturating_sub(self.config.min_moe_bytes);
            let raw_transfer = need.min(max_from_moe);
            let urgent = urgent_kv_need > self.kv_budget_bytes;
            let transfer = if urgent && raw_transfer < self.config.slab_granularity_bytes {
                raw_transfer
            } else {
                self.align_down_slab(raw_transfer)
            };

            if transfer > 0 {
                let in_cooldown = self.last_rebalance_step.is_some_and(|last| {
                    sample.step.saturating_sub(last) < self.config.cooldown_steps
                });
                if urgent
                    || (!in_cooldown
                        && (transfer >= self.config.min_transfer_bytes || proactive_triggered))
                {
                    self.moe_budget_bytes -= transfer;
                    self.kv_budget_bytes += transfer;
                    self.lent_kv_bytes = self.lent_kv_bytes.saturating_sub(transfer);
                    self.last_rebalance_step = Some(sample.step);
                    self.metrics.total_moe_to_kv_bytes += transfer;
                    self.metrics.rebalance_count += 1;
                    if !urgent && proactive_triggered {
                        self.proactive_reclaim_count += 1;
                    }
                    self.sync_metrics();
                    return RebalanceAction::ShiftMoeToKv {
                        bytes: transfer,
                        urgent,
                    };
                }
            }
            return RebalanceAction::Hold;
        }

        // 3. Respect cooldown before opportunistic idle-KV -> MoE donation
        if let Some(last) = self.last_rebalance_step {
            if sample.step.saturating_sub(last) < self.config.cooldown_steps {
                self.consecutive_donate_eligible = 0;
                return RebalanceAction::Hold;
            }
        }

        // 4. Opportunistic idle-KV-to-MoE donation on short turns when MoE misses are active
        if eff_miss_rate >= self.config.moe_miss_donate_threshold {
            // Protect warm radix prefix pages unless MoE miss rate crosses high threshold
            let protected_radix = if eff_miss_rate >= self.config.moe_miss_evict_radix_threshold {
                0
            } else {
                sample.kv_radix_cached_bytes
            };
            let keep_kv = desired_kv_min.saturating_add(protected_radix);
            let current_bonus = self
                .moe_budget_bytes
                .saturating_sub(self.initial_moe_budget_bytes);
            let remaining_bonus_cap = self
                .hysteresis
                .max_moe_bonus_bytes
                .saturating_sub(current_bonus);

            if self.kv_budget_bytes > keep_kv && remaining_bonus_cap >= self.config.min_transfer_bytes
            {
                let surplus = (self.kv_budget_bytes - keep_kv).min(remaining_bonus_cap);
                let transfer = self.align_down_slab(surplus);
                if transfer >= self.config.min_transfer_bytes {
                    self.consecutive_donate_eligible =
                        self.consecutive_donate_eligible.saturating_add(1);
                    if self.consecutive_donate_eligible < self.hysteresis.donate_sustain_steps.max(1)
                    {
                        return RebalanceAction::Hold;
                    }
                    self.consecutive_donate_eligible = 0;
                    let evict_radix = transfer.saturating_sub(sample.kv_free_bytes);
                    self.kv_budget_bytes -= transfer;
                    self.moe_budget_bytes += transfer;
                    self.lent_kv_bytes = self.lent_kv_bytes.saturating_add(transfer);
                    self.last_rebalance_step = Some(sample.step);
                    self.metrics.total_kv_to_moe_bytes += transfer;
                    self.metrics.rebalance_count += 1;
                    let bonus = self
                        .moe_budget_bytes
                        .saturating_sub(self.initial_moe_budget_bytes);
                    if bonus > self.metrics.peak_moe_bonus_bytes {
                        self.metrics.peak_moe_bonus_bytes = bonus;
                    }
                    self.sync_metrics();
                    return RebalanceAction::ShiftKvToMoe {
                        bytes: transfer,
                        evict_radix_bytes: evict_radix.min(sample.kv_radix_cached_bytes),
                    };
                }
            }
        }

        self.consecutive_donate_eligible = 0;
        RebalanceAction::Hold
    }

    /// Evaluates telemetry against a live [`WddmVramBudget`] and executes zero-stall eviction
    /// and lending/reclamation callbacks in strict **release-before-reserve** order so peak VRAM
    /// NEVER exceeds `wddm.hard_ceiling_bytes()` (`0.0 MiB` Windows Shared GPU Memory spill!).
    ///
    /// If a callback can only detach/evict a subset of requested bytes, both balancer budgets
    /// and `wddm` reservations are reconciled strictly to the realized byte counts.
    pub fn rebalance_and_apply<S: VramRebalanceSink>(
        &mut self,
        mut sample: VramTelemetrySample,
        wddm: &mut WddmVramBudget,
        sink: &mut S,
    ) -> AppliedRebalanceReport {
        // 1. Hard WDDM ceiling check: override delta if WDDM live budget fell below committed!
        let excess = wddm.excess_over_ceiling();
        if excess > 0 {
            let neg_excess = -(excess.min(i64::MAX as u64) as i64);
            sample.wddm_available_delta_bytes =
                sample.wddm_available_delta_bytes.min(neg_excess);
        } else if sample.wddm_available_delta_bytes > 0 {
            // Strictly clamp any requested expansion to live WDDM headroom!
            let max_grow = wddm.remaining_bytes().min(i64::MAX as u64) as i64;
            sample.wddm_available_delta_bytes = sample.wddm_available_delta_bytes.min(max_grow);
        }

        let prev_kv = self.kv_budget_bytes;
        let prev_moe = self.moe_budget_bytes;
        let prev_pool = self.effective_pool_bytes;

        let action = self.evaluate(sample);

        // If `evaluate` expanded the effective pool on WDDM recovery, reserve inside WDDM
        // and grow MoE cache cleanly (bounded by live `wddm.remaining_bytes()`).
        let mut moe_grown_bytes = 0u64;
        if self.effective_pool_bytes > prev_pool {
            let desired_restore = self.effective_pool_bytes - prev_pool;
            let safe_restore = desired_restore.min(wddm.remaining_bytes());
            if safe_restore > 0 && wddm.try_reserve(VramAllocationKind::MoeExpertCache, safe_restore).is_ok()
            {
                sink.grow_moe_cache_bytes(safe_restore);
                moe_grown_bytes += safe_restore;
            }
            if safe_restore < desired_restore {
                let shortfall = desired_restore - safe_restore;
                self.moe_budget_bytes = self.moe_budget_bytes.saturating_sub(shortfall);
                self.effective_pool_bytes = self.kv_budget_bytes + self.moe_budget_bytes;
                self.sync_metrics();
            }
        }

        let mut report = AppliedRebalanceReport {
            action,
            radix_evicted_bytes: 0,
            kv_lent_bytes: 0,
            kv_reclaimed_bytes: 0,
            moe_evicted_bytes: 0,
            moe_grown_bytes,
            wddm_committed_after_bytes: wddm.committed_bytes(),
            wddm_hard_ceiling_bytes: wddm.hard_ceiling_bytes(),
        };

        match action {
            RebalanceAction::Hold => {}

            RebalanceAction::ShiftKvToMoe {
                bytes,
                evict_radix_bytes,
            } => {
                // Step A (Release): Evict cold radix pages if requested, then detach idle KV slabs
                if evict_radix_bytes > 0 {
                    report.radix_evicted_bytes = sink.evict_radix_kv_bytes(evict_radix_bytes);
                }
                let actual_lent = sink.lend_kv_slab_bytes(bytes).min(bytes);
                report.kv_lent_bytes = actual_lent;

                // Reconcile if fewer KV bytes were immediately lendable than planned
                if actual_lent < bytes {
                    let unshifted = bytes - actual_lent;
                    self.kv_budget_bytes += unshifted;
                    self.moe_budget_bytes -= unshifted;
                    self.lent_kv_bytes = self.lent_kv_bytes.saturating_sub(unshifted);
                    self.metrics.total_kv_to_moe_bytes =
                        self.metrics.total_kv_to_moe_bytes.saturating_sub(unshifted);
                    self.sync_metrics();
                }

                // Step B (Release KV in WDDM BEFORE reserving MoE -> zero transient spill!)
                if actual_lent > 0 {
                    wddm.release(VramAllocationKind::KvAndSsmState, actual_lent);
                    let admit_moe = actual_lent.min(wddm.remaining_bytes());
                    if admit_moe > 0
                        && wddm
                            .try_reserve(VramAllocationKind::MoeExpertCache, admit_moe)
                            .is_ok()
                    {
                        sink.grow_moe_cache_bytes(admit_moe);
                        report.moe_grown_bytes += admit_moe;
                    }
                    if admit_moe < actual_lent {
                        // Live DXGI tightened concurrently: leave detached bytes unreserved
                        let shed = actual_lent - admit_moe;
                        self.moe_budget_bytes = self.moe_budget_bytes.saturating_sub(shed);
                        self.effective_pool_bytes = self.kv_budget_bytes + self.moe_budget_bytes;
                        self.sync_metrics();
                    }
                }
            }

            RebalanceAction::ShiftMoeToKv { bytes, urgent } => {
                // Step A (Release): Zero-stall MoE cache eviction FIRST!
                let actual_evicted = sink.evict_moe_cache_bytes(bytes, urgent).min(bytes);
                report.moe_evicted_bytes = actual_evicted;

                if actual_evicted > 0 {
                    wddm.release(VramAllocationKind::MoeExpertCache, actual_evicted);
                    let safe_reclaim = actual_evicted.min(wddm.remaining_bytes());
                    let actual_reclaimed = sink.reclaim_kv_slab_bytes(safe_reclaim).min(safe_reclaim);
                    if actual_reclaimed > 0 {
                        let _ = wddm.try_reserve(VramAllocationKind::KvAndSsmState, actual_reclaimed);
                    }
                    report.kv_reclaimed_bytes = actual_reclaimed;

                    // Reconcile realized KV/MoE partition cleanly
                    let desired_kv = prev_kv.saturating_add(actual_reclaimed);
                    let desired_moe = prev_moe.saturating_sub(actual_evicted);
                    self.kv_budget_bytes = desired_kv;
                    self.moe_budget_bytes = desired_moe;
                    self.effective_pool_bytes = self.kv_budget_bytes + self.moe_budget_bytes;
                    let unrealized = bytes.saturating_sub(actual_reclaimed);
                    if unrealized > 0 {
                        self.metrics.total_moe_to_kv_bytes =
                            self.metrics.total_moe_to_kv_bytes.saturating_sub(unrealized);
                    }
                    self.sync_metrics();
                } else {
                    // Nothing evicted -> roll back optimistic transfer so budgets stay exact
                    self.kv_budget_bytes = prev_kv;
                    self.moe_budget_bytes = prev_moe;
                    self.lent_kv_bytes = self.lent_kv_bytes.saturating_add(bytes);
                    self.metrics.total_moe_to_kv_bytes =
                        self.metrics.total_moe_to_kv_bytes.saturating_sub(bytes);
                    self.sync_metrics();
                }
            }

            RebalanceAction::ShrinkForWddm {
                kv_shrink_bytes,
                moe_shrink_bytes,
            } => {
                // Step A: Evict MoE slots urgently first
                if moe_shrink_bytes > 0 {
                    let evicted = sink.evict_moe_cache_bytes(moe_shrink_bytes, true);
                    let released = evicted.min(wddm.moe_cache_pool_bytes);
                    wddm.release(VramAllocationKind::MoeExpertCache, released);
                    report.moe_evicted_bytes = evicted;
                }
                // Step B: Shed idle/radix KV pages if WDDM still exceeds hard ceiling
                if kv_shrink_bytes > 0 {
                    let evicted_radix = sink.evict_radix_kv_bytes(kv_shrink_bytes);
                    report.radix_evicted_bytes = evicted_radix;
                    let detached = sink.lend_kv_slab_bytes(kv_shrink_bytes);
                    let released = detached.min(wddm.kv_and_ssm_state_bytes);
                    wddm.release(VramAllocationKind::KvAndSsmState, released);
                    report.kv_lent_bytes = detached;
                }
                // Final safety clamp if live DXGI excess still remains
                let rem_excess = wddm.excess_over_ceiling();
                if rem_excess > 0 && wddm.moe_cache_pool_bytes > 0 {
                    let extra = rem_excess.min(wddm.moe_cache_pool_bytes);
                    let evicted = sink.evict_moe_cache_bytes(extra, true);
                    let released = evicted.min(wddm.moe_cache_pool_bytes);
                    wddm.release(VramAllocationKind::MoeExpertCache, released);
                    self.moe_budget_bytes = self.moe_budget_bytes.saturating_sub(released);
                    self.effective_pool_bytes = self.kv_budget_bytes + self.moe_budget_bytes;
                    report.moe_evicted_bytes += evicted;
                    self.sync_metrics();
                }
            }
        }

        report.wddm_committed_after_bytes = wddm.committed_bytes();
        report.wddm_hard_ceiling_bytes = wddm.hard_ceiling_bytes();
        report
    }

    fn sync_metrics(&mut self) {
        debug_assert!(self.kv_budget_bytes + self.moe_budget_bytes <= self.effective_pool_bytes);
        self.metrics.kv_budget_bytes = self.kv_budget_bytes;
        self.metrics.moe_budget_bytes = self.moe_budget_bytes;
        self.metrics.effective_pool_bytes = self.effective_pool_bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_pool::{KvDtype, PagedKvConfig, PagedKvPool};
    use crate::{HostMemoryBackend, StreamHandle};
    use std::sync::Arc;

    #[derive(Debug, Default)]
    struct MockZeroStallSink {
        radix_bytes: u64,
        kv_free_bytes: u64,
        kv_lent_bytes: u64,
        moe_live_bytes: u64,
        /// Optional cap simulating partially-pinned MoE/KV pools.
        max_lend_per_call: Option<u64>,
        max_moe_evict_per_call: Option<u64>,
        /// Trace of callback order verifying strict release-before-reserve!
        trace: Vec<&'static str>,
    }

    impl VramRebalanceSink for MockZeroStallSink {
        fn evict_radix_kv_bytes(&mut self, target_bytes: u64) -> u64 {
            self.trace.push("evict_radix");
            let evicted = target_bytes.min(self.radix_bytes);
            self.radix_bytes -= evicted;
            self.kv_free_bytes += evicted;
            evicted
        }

        fn lend_kv_slab_bytes(&mut self, target_bytes: u64) -> u64 {
            self.trace.push("lend_kv");
            let cap = self.max_lend_per_call.unwrap_or(u64::MAX);
            let lent = target_bytes.min(self.kv_free_bytes).min(cap);
            self.kv_free_bytes -= lent;
            self.kv_lent_bytes += lent;
            lent
        }

        fn evict_moe_cache_bytes(&mut self, target_bytes: u64, _urgent: bool) -> u64 {
            self.trace.push("evict_moe");
            let cap = self.max_moe_evict_per_call.unwrap_or(u64::MAX);
            let evicted = target_bytes.min(self.moe_live_bytes).min(cap);
            self.moe_live_bytes -= evicted;
            evicted
        }

        fn reclaim_kv_slab_bytes(&mut self, target_bytes: u64) -> u64 {
            self.trace.push("reclaim_kv");
            let reclaimed = target_bytes.min(self.kv_lent_bytes);
            self.kv_lent_bytes -= reclaimed;
            self.kv_free_bytes += reclaimed;
            reclaimed
        }

        fn grow_moe_cache_bytes(&mut self, bytes: u64) {
            self.trace.push("grow_moe");
            self.moe_live_bytes += bytes;
        }
    }

    #[test]
    fn short_turn_donates_idle_kv_to_moe_and_long_prefill_reclaims_urgently() {
        let cfg = VramBalanceConfig::rtx5080_qwen4_default(12_000 * MIB);
        // Start with 2048 MiB KV budget, 9952 MiB MoE cache
        let mut bal = VramBalancer::new(cfg, 2048 * MIB);
        assert_eq!(bal.kv_budget_bytes(), 2048 * MIB);
        assert_eq!(bal.moe_budget_bytes(), 9952 * MIB);

        // Short turn: only 128 MiB KV active, 0 radix, 1920 MiB free, 11% MoE miss rate -> donates +1792 MiB!
        let act = bal.evaluate(VramTelemetrySample {
            step: 10,
            kv_active_bytes: 128 * MIB,
            kv_radix_cached_bytes: 0,
            kv_free_bytes: 1920 * MIB,
            pending_prefill_kv_bytes: 0,
            moe_miss_rate: 0.11,
            wddm_available_delta_bytes: 0,
        });
        match act {
            RebalanceAction::ShiftKvToMoe {
                bytes,
                evict_radix_bytes,
            } => {
                assert!(bytes >= 1024 * MIB, "expected >= 1024 MiB shift, got {bytes}");
                assert_eq!(evict_radix_bytes, 0);
            }
            other => panic!("expected ShiftKvToMoe, got {other:?}"),
        }
        assert!(bal.metrics().peak_moe_bonus_bytes >= 1024 * MIB);
        assert_eq!(bal.kv_budget_bytes() + bal.moe_budget_bytes(), 12_000 * MIB);

        // Immediate long prefill arrival (step 11, inside cooldown!) must reclaim urgently!
        let act2 = bal.evaluate(VramTelemetrySample {
            step: 11,
            kv_active_bytes: 128 * MIB,
            kv_radix_cached_bytes: 0,
            kv_free_bytes: 128 * MIB,
            pending_prefill_kv_bytes: 1024 * MIB,
            moe_miss_rate: 0.08,
            wddm_available_delta_bytes: 0,
        });
        match act2 {
            RebalanceAction::ShiftMoeToKv { bytes, urgent } => {
                assert!(urgent);
                assert!(bytes >= 896 * MIB);
            }
            other => panic!("expected urgent ShiftMoeToKv, got {other:?}"),
        }
        assert_eq!(bal.kv_budget_bytes() + bal.moe_budget_bytes(), 12_000 * MIB);
    }

    #[test]
    fn wddm_pressure_shrinks_without_exceeding_effective_pool() {
        let cfg = VramBalanceConfig::rtx5080_qwen4_default(10_000 * MIB);
        let mut bal = VramBalancer::new(cfg, 1024 * MIB);
        let act = bal.evaluate(VramTelemetrySample {
            step: 5,
            kv_active_bytes: 256 * MIB,
            kv_radix_cached_bytes: 0,
            kv_free_bytes: 768 * MIB,
            pending_prefill_kv_bytes: 0,
            moe_miss_rate: 0.05,
            wddm_available_delta_bytes: -((512 * MIB) as i64),
        });
        assert_eq!(
            act,
            RebalanceAction::ShrinkForWddm {
                kv_shrink_bytes: 0,
                moe_shrink_bytes: 512 * MIB
            }
        );
        assert_eq!(bal.effective_pool_bytes(), 9_488 * MIB);
        assert_eq!(bal.kv_budget_bytes() + bal.moe_budget_bytes(), 9_488 * MIB);
    }

    #[test]
    fn burst_prefill_reclamation_with_real_paged_kv_pool_and_release_before_reserve() {
        // Real Qwen4-like 10-attn-layer paged KV pool (16-token pages) + WddmVramBudget
        let backend = Arc::new(HostMemoryBackend::new());
        let kv_cfg = PagedKvConfig {
            num_attn_layers: 10,
            n_kv_heads: 2,
            head_dim: 256,
            dtype: KvDtype::Q8_0,
            max_pages: 64, // 64 * 16 = 1,024 tokens capacity
        };
        let mut pool = PagedKvPool::new(backend, kv_cfg).unwrap();
        let page_bytes = pool.stats().page_stride_bytes as u64;
        let total_kv_bytes = page_bytes * 64;
        let initial_moe_bytes = page_bytes * 192;
        let total_shared = total_kv_bytes + initial_moe_bytes;

        let bal_cfg = VramBalanceConfig {
            total_shared_pool_bytes: total_shared,
            min_kv_bytes: page_bytes * 8,
            min_moe_bytes: page_bytes * 32,
            slab_granularity_bytes: page_bytes * 4,
            kv_headroom_ratio: 0.25,
            moe_miss_donate_threshold: 0.03,
            moe_miss_evict_radix_threshold: 0.12,
            cooldown_steps: 16,
            min_transfer_bytes: page_bytes * 4,
        };
        let mut bal = VramBalancer::new(bal_cfg, total_kv_bytes)
            .with_page_stride_bytes(page_bytes as usize);

        // Hard-bounded WDDM budget with ZERO spare room above initial static + shared pool
        let mut wddm = WddmVramBudget::new(0, total_shared + 100 * MIB, 100 * MIB);
        wddm.try_reserve(VramAllocationKind::KvAndSsmState, total_kv_bytes)
            .unwrap();
        wddm.try_reserve(VramAllocationKind::MoeExpertCache, initial_moe_bytes)
            .unwrap();
        assert_eq!(wddm.remaining_bytes(), 0);

        // 1. Short turn: seq 1 uses only 4 pages (64 tokens) -> balancer lends idle KV slabs to MoE!
        let seq1 = SeqId(1);
        pool.create_sequence(seq1).unwrap();
        pool.reserve_for_tokens(seq1, 64, StreamHandle::DEFAULT)
            .unwrap();
        bal.upsert_slot_pages(seq1, 4, 0, 1);

        let mut moe_live = initial_moe_bytes;
        let sample1 = bal.build_telemetry_from_pool(1, pool.stats(), 0, 0.09, Some(&wddm));
        let rep1 = {
            let mut sink = PagedKvRebalanceSink {
                pool: &mut pool,
                on_evict_radix: |_| 0,
                on_moe: |op| match op {
                    MoeCacheOp::Evict { bytes, .. } => {
                        let e = bytes.min(moe_live);
                        moe_live -= e;
                        e
                    }
                    MoeCacheOp::Grow { bytes } => {
                        moe_live += bytes;
                        bytes
                    }
                },
            };
            bal.rebalance_and_apply(sample1, &mut wddm, &mut sink)
        };
        assert!(matches!(rep1.action, RebalanceAction::ShiftKvToMoe { .. }));
        assert!(rep1.kv_lent_bytes >= page_bytes * 48);
        assert_eq!(rep1.kv_lent_bytes, rep1.moe_grown_bytes);
        assert_eq!(wddm.excess_over_ceiling(), 0);
        assert!(pool.stats().free_pages <= 12);

        // 2. Sudden long-context burst prefill arrives on seq 2 (48 pages = 768 tokens) inside cooldown!
        let seq2 = SeqId(2);
        bal.reserve_burst_prefill_pages(seq2, 48, 2);
        let sample2 = bal.build_telemetry_from_pool(2, pool.stats(), 0, 0.07, Some(&wddm));
        let rep2 = {
            let mut sink = PagedKvRebalanceSink {
                pool: &mut pool,
                on_evict_radix: |_| 0,
                on_moe: |op| match op {
                    MoeCacheOp::Evict { bytes, urgent } => {
                        assert!(urgent, "burst prefill reclamation must mark urgent=true");
                        let e = bytes.min(moe_live);
                        moe_live -= e;
                        e
                    }
                    MoeCacheOp::Grow { bytes } => {
                        moe_live += bytes;
                        bytes
                    }
                },
            };
            bal.rebalance_and_apply(sample2, &mut wddm, &mut sink)
        };
        assert!(matches!(
            rep2.action,
            RebalanceAction::ShiftMoeToKv { urgent: true, .. }
        ));
        assert!(rep2.kv_reclaimed_bytes >= page_bytes * 44);
        assert_eq!(wddm.excess_over_ceiling(), 0);

        // Now PagedKvPool has enough reclaimed pages to admit seq2's full 768-token burst with 0 OOM!
        pool.create_sequence(seq2).unwrap();
        pool.reserve_for_tokens(seq2, 768, StreamHandle::DEFAULT)
            .unwrap();
        bal.complete_slot_prefill(seq2, 48, 3);
        assert_eq!(bal.total_active_slot_pages(), 52);
        assert_eq!(bal.total_pending_prefill_pages(), 0);
    }

    #[test]
    fn multi_slot_concurrent_churn_hysteresis_prevents_thrashing() {
        let cfg = VramBalanceConfig::rtx5080_qwen4_default(11_520 * MIB);
        let mut bal = VramBalancer::new(cfg, 2_560 * MIB)
            .with_hysteresis(VramHysteresisPolicy::continuous_batching_default())
            .with_page_stride_bytes((2 * MIB) as usize);

        let mut wddm = WddmVramBudget::new(0, 16_303 * MIB, 1_100 * MIB);
        wddm.try_reserve(VramAllocationKind::StaticWeights, 3_224 * MIB)
            .unwrap();
        wddm.try_reserve(VramAllocationKind::GraphWorkspace, 459 * MIB)
            .unwrap();
        wddm.try_reserve(VramAllocationKind::KvAndSsmState, 2_560 * MIB)
            .unwrap();
        wddm.try_reserve(VramAllocationKind::MoeExpertCache, 8_960 * MIB)
            .unwrap();

        let mut sink = MockZeroStallSink {
            radix_bytes: 256 * MIB,
            kv_free_bytes: 2_304 * MIB,
            kv_lent_bytes: 0,
            moe_live_bytes: 8_960 * MIB,
            ..Default::default()
        };

        // Simulate 200 steps of concurrent multi-slot churn (16 rotating slots)
        for step in 1..=200u64 {
            let slot_id = SeqId((step % 16) + 1);
            match step % 5 {
                0 => {
                    // Burst prefill wave (40..160 pages = 80..320 MiB)
                    let incoming = 40 + ((step as usize * 17) % 120);
                    bal.reserve_burst_prefill_pages(slot_id, incoming, step);
                }
                1 => {
                    // Commit prefill
                    let active = 32 + ((step as usize * 13) % 96);
                    bal.complete_slot_prefill(slot_id, active, step);
                }
                2 | 3 => {
                    // Steady decode growth
                    let cur = bal.active_slots.get(&slot_id).map_or(16, |s| s.active_pages);
                    bal.upsert_slot_pages(slot_id, (cur + 4).min(200), 0, step);
                }
                _ => {
                    // Complete slot
                    bal.remove_slot(slot_id);
                }
            }

            let active_bytes = (bal.total_active_slot_pages() as u64) * 2 * MIB;
            let pending_bytes = (bal.total_pending_prefill_pages() as u64) * 2 * MIB;
            let free_bytes = bal
                .kv_budget_bytes()
                .saturating_sub(active_bytes)
                .saturating_sub(sink.radix_bytes);
            sink.kv_free_bytes = free_bytes;

            // Oscillating MoE miss rate (2%..15%)
            let noisy_miss = if step % 7 == 0 {
                0.15
            } else if step % 3 == 0 {
                0.02
            } else {
                0.08
            };
            let sample = VramTelemetrySample {
                step,
                kv_active_bytes: active_bytes,
                kv_radix_cached_bytes: sink.radix_bytes,
                kv_free_bytes: sink.kv_free_bytes,
                pending_prefill_kv_bytes: pending_bytes,
                moe_miss_rate: noisy_miss,
                wddm_available_delta_bytes: 0,
            };
            let rep = bal.rebalance_and_apply(sample, &mut wddm, &mut sink);

            // Hard invariants hold on EVERY SINGLE STEP!
            assert!(bal.kv_budget_bytes() + bal.moe_budget_bytes() <= bal.effective_pool_bytes());
            assert_eq!(
                wddm.excess_over_ceiling(),
                0,
                "step {step} spilled over WDDM hard ceiling!"
            );
            assert!(
                bal.metrics().peak_moe_bonus_bytes <= 2048 * MIB,
                "bonus exceeded +2048 MiB hysteresis cap"
            );
            assert_eq!(rep.wddm_committed_after_bytes, wddm.committed_bytes());
        }

        // Hysteresis + cooldown must prevent per-step ping-pong thrashing (< 15 rebalances in 200 steps)
        assert!(
            bal.metrics().rebalance_count <= 15,
            "excessive rebalance churn: {}",
            bal.metrics().rebalance_count
        );

        // Drain all slots cleanly -> aggregate page counters must return to exact 0
        for id in 1..=16u64 {
            bal.remove_slot(SeqId(id));
        }
        assert_eq!(bal.active_slot_count(), 0);
        assert_eq!(bal.total_active_slot_pages(), 0);
        assert_eq!(bal.total_pending_prefill_pages(), 0);
    }

    #[test]
    fn hard_wddm_ceiling_clamping_zero_shared_spill_under_desktop_contention() {
        // Real RTX 5080 16,303 MiB layout: static 3,224 MiB + graph 512 MiB + shared 11,000 MiB
        let cfg = VramBalanceConfig::rtx5080_qwen4_default(11_000 * MIB);
        let mut bal = VramBalancer::new(cfg, 2_048 * MIB)
            .with_hysteresis(VramHysteresisPolicy::continuous_batching_default());

        let mut wddm = WddmVramBudget::new(0, 16_303 * MIB, 320 * MIB);
        wddm.update_live_dxgi_budget(15_209 * MIB); // Hard ceiling = 14,889 MiB
        wddm.try_reserve(VramAllocationKind::StaticWeights, 3_224 * MIB)
            .unwrap();
        wddm.try_reserve(VramAllocationKind::GraphWorkspace, 512 * MIB)
            .unwrap();
        wddm.try_reserve(VramAllocationKind::KvAndSsmState, 2_048 * MIB)
            .unwrap();
        wddm.try_reserve(VramAllocationKind::MoeExpertCache, 8_952 * MIB)
            .unwrap();
        assert_eq!(wddm.excess_over_ceiling(), 0);

        let mut sink = MockZeroStallSink {
            radix_bytes: 512 * MIB,
            kv_free_bytes: 1_280 * MIB,
            kv_lent_bytes: 0,
            moe_live_bytes: 8_952 * MIB,
            ..Default::default()
        };

        // Desktop app suddenly claims 2,400 MiB -> DXGI local budget drops 15,209 -> 12,809 MiB!
        wddm.update_live_dxgi_budget(12_809 * MIB);
        assert!(wddm.excess_over_ceiling() > 2_000 * MIB);

        let rep = bal.rebalance_and_apply(
            VramTelemetrySample {
                step: 10,
                kv_active_bytes: 256 * MIB,
                kv_radix_cached_bytes: sink.radix_bytes,
                kv_free_bytes: sink.kv_free_bytes,
                pending_prefill_kv_bytes: 0,
                moe_miss_rate: 0.14,
                wddm_available_delta_bytes: 0, // Auto-detected via WddmVramBudget!
            },
            &mut wddm,
            &mut sink,
        );
        assert!(matches!(rep.action, RebalanceAction::ShrinkForWddm { .. }));
        assert_eq!(
            wddm.excess_over_ceiling(),
            0,
            "WDDM hard ceiling violated! committed={} ceiling={}",
            wddm.committed_bytes(),
            wddm.hard_ceiling_bytes()
        );
        assert!(rep.moe_evicted_bytes >= 2_240 * MIB);
        assert!(bal.kv_budget_bytes() >= 256 * MIB);

        // Desktop app exits at step 15 (still inside 32-step restore cooldown!) -> must NOT oscillate yet
        wddm.update_live_dxgi_budget(15_209 * MIB);
        let pool_before = bal.effective_pool_bytes();
        let rep_cool = bal.rebalance_and_apply(
            VramTelemetrySample {
                step: 15,
                kv_active_bytes: 256 * MIB,
                kv_radix_cached_bytes: sink.radix_bytes,
                kv_free_bytes: sink.kv_free_bytes,
                pending_prefill_kv_bytes: 0,
                moe_miss_rate: 0.05,
                wddm_available_delta_bytes: (2_400 * MIB) as i64,
            },
            &mut wddm,
            &mut sink,
        );
        assert_eq!(bal.effective_pool_bytes(), pool_before);
        assert_eq!(rep_cool.moe_grown_bytes, 0);

        // After restore cooldown (step 50) -> safely reclaims freed WDDM headroom without exceeding ceiling!
        let rep_recover = bal.rebalance_and_apply(
            VramTelemetrySample {
                step: 50,
                kv_active_bytes: 256 * MIB,
                kv_radix_cached_bytes: sink.radix_bytes,
                kv_free_bytes: sink.kv_free_bytes,
                pending_prefill_kv_bytes: 0,
                moe_miss_rate: 0.02,
                wddm_available_delta_bytes: (4_000 * MIB) as i64, // Deliberately oversized -> clamped!
            },
            &mut wddm,
            &mut sink,
        );
        assert!(rep_recover.moe_grown_bytes >= 2_000 * MIB);
        assert_eq!(wddm.excess_over_ceiling(), 0);
        assert!(bal.effective_pool_bytes() <= cfg.total_shared_pool_bytes);
    }

    #[test]
    fn radix_protection_and_partial_callback_reconciliation_maintain_exact_accounting() {
        let cfg = VramBalanceConfig::rtx5080_qwen4_default(8_000 * MIB);
        let mut bal = VramBalancer::new(cfg, 2_048 * MIB);
        let mut wddm = WddmVramBudget::new(0, 8_000 * MIB, 0);
        wddm.try_reserve(VramAllocationKind::KvAndSsmState, 2_048 * MIB)
            .unwrap();
        wddm.try_reserve(VramAllocationKind::MoeExpertCache, 5_952 * MIB)
            .unwrap();

        // 1. Moderate MoE miss rate (0.08 < 0.12 evict threshold) protects 1,024 MiB warm radix prefix!
        let mut sink = MockZeroStallSink {
            radix_bytes: 1_024 * MIB,
            kv_free_bytes: 768 * MIB,
            kv_lent_bytes: 0,
            moe_live_bytes: 5_952 * MIB,
            max_lend_per_call: Some(512 * MIB), // Partial lend: only 512 MiB immediately detachable
            max_moe_evict_per_call: None,
            trace: Vec::new(),
        };
        let rep1 = bal.rebalance_and_apply(
            VramTelemetrySample {
                step: 1,
                kv_active_bytes: 128 * MIB,
                kv_radix_cached_bytes: 1_024 * MIB,
                kv_free_bytes: 768 * MIB,
                pending_prefill_kv_bytes: 0,
                moe_miss_rate: 0.08,
                wddm_available_delta_bytes: 0,
            },
            &mut wddm,
            &mut sink,
        );
        // Must NOT evict radix at 0.08 miss rate, and must reconcile to partial 512 MiB realized lend!
        assert_eq!(rep1.radix_evicted_bytes, 0);
        assert_eq!(rep1.kv_lent_bytes, 512 * MIB);
        assert_eq!(rep1.moe_grown_bytes, 512 * MIB);
        assert_eq!(sink.trace, vec!["lend_kv", "grow_moe"]);
        assert_eq!(bal.kv_budget_bytes(), 1_536 * MIB);
        assert_eq!(bal.moe_budget_bytes(), 6_464 * MIB);
        assert_eq!(wddm.kv_and_ssm_state_bytes, 1_536 * MIB);
        assert_eq!(wddm.moe_cache_pool_bytes, 6_464 * MIB);

        // 2. High MoE miss rate (0.18 >= 0.12) after cooldown -> evicts cold radix first, then lends!
        sink.max_lend_per_call = None;
        sink.trace.clear();
        let rep2 = bal.rebalance_and_apply(
            VramTelemetrySample {
                step: 40,
                kv_active_bytes: 128 * MIB,
                kv_radix_cached_bytes: 1_024 * MIB,
                kv_free_bytes: 256 * MIB,
                pending_prefill_kv_bytes: 0,
                moe_miss_rate: 0.18,
                wddm_available_delta_bytes: 0,
            },
            &mut wddm,
            &mut sink,
        );
        assert!(rep2.radix_evicted_bytes >= 1_024 * MIB);
        assert!(rep2.kv_lent_bytes >= 1_280 * MIB);
        assert_eq!(sink.trace, vec!["evict_radix", "lend_kv", "grow_moe"]);
        assert_eq!(wddm.excess_over_ceiling(), 0);

        // 3. Urgent reclaim executes `evict_moe` strictly BEFORE `reclaim_kv`!
        sink.trace.clear();
        let rep3 = bal.rebalance_and_apply(
            VramTelemetrySample {
                step: 41,
                kv_active_bytes: 128 * MIB,
                kv_radix_cached_bytes: 0,
                kv_free_bytes: 128 * MIB,
                pending_prefill_kv_bytes: 1_024 * MIB,
                moe_miss_rate: 0.10,
                wddm_available_delta_bytes: 0,
            },
            &mut wddm,
            &mut sink,
        );
        assert!(rep3.kv_reclaimed_bytes >= 896 * MIB);
        assert_eq!(sink.trace, vec!["evict_moe", "reclaim_kv"]);
        assert_eq!(wddm.excess_over_ceiling(), 0);
        assert_eq!(bal.kv_budget_bytes(), wddm.kv_and_ssm_state_bytes);
        assert_eq!(bal.moe_budget_bytes(), wddm.moe_cache_pool_bytes);
    }
}
